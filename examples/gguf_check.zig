//! Dequant parity gate: dump f32 prefixes of one tensor per ggml type from
//! the real Qwen4-35B-A3B UD-Q4_K_M shards; bench/gguf_parity.py compares
//! against gguf-py's independent dequantization. Gate: max|delta| < 1e-6.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const gguf = wick.gguf;

const log = std.log.scoped(.gguf_check);

const SHARDS = [_][]const u8{
    "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
};

const Case = struct { name: []const u8, n: usize };
const cases = [_]Case{
    .{ .name = "blk.0.ssm_norm.weight", .n = 128 }, // f32
    .{ .name = "blk.1.ple_conv1d.weight", .n = 32768 }, // f16
    .{ .name = "blk.11.indexer.k_proj.weight", .n = 65536 }, // bf16
    .{ .name = "blk.0.attn_qkv_gate.weight", .n = 65536 }, // q8_0
    .{ .name = "blk.10.ffn_gate_exps.weight", .n = 1048576 }, // q4_K
    .{ .name = "token_embd.weight", .n = 65536 }, // q5_K
    .{ .name = "blk.32.ffn_down_exps.weight", .n = 1048576 }, // q6_K
    .{ .name = "blk.0.ffn_gate_exps.weight", .n = 1048576 }, // iq4_xs
};

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    // Force-link the bazel runfiles object (its C constructor needs the Zig
    // export); this host-only tool never calls Platform, which normally pulls it.
    _ = &zml.bazel.runfiles;

    var files: [SHARDS.len]gguf.File = undefined;
    for (SHARDS, 0..) |path, i| {
        files[i] = try gguf.File.open(alloc, io, path);
        log.info("shard {d}: {d} tensors, arch={s}, data_offset={d}", .{ i, files[i].infos.len, files[i].architecture, files[i].data_offset });
    }
    defer for (&files) |*f| f.close(io);

    try std.Io.Dir.cwd().createDirPath(io, "/tmp/gguf_deq");
    var manifest: std.ArrayList(u8) = .empty;
    defer manifest.deinit(alloc);

    for (cases, 0..) |case, ci| {
        var found: ?gguf.Info = null;
        var shard: usize = 0;
        for (files, 0..) |f, fi| {
            if (f.get(case.name)) |info| {
                found = info;
                shard = fi;
                break;
            }
        }
        const info = found orelse std.debug.panic("missing {s}", .{case.name});
        const n = @min(case.n, info.count());
        const rawlen = gguf.rawPrefixSize(info, n);
        const raw = try alloc.alloc(u8, rawlen);
        defer alloc.free(raw);
        try files[shard].readRaw(io, info, raw);
        const out = try alloc.alloc(f32, n);
        defer alloc.free(out);
        gguf.dequantN(info, raw, out);

        var pathbuf: [64]u8 = undefined;
        const path = try std.fmt.bufPrint(&pathbuf, "/tmp/gguf_deq/{d}.f32", .{ci});
        const file = try std.Io.Dir.createFile(.cwd(), io, path, .{});
        try file.writePositionalAll(io, std.mem.sliceAsBytes(out), 0);
        file.close(io);
        try manifest.appendSlice(alloc, try std.fmt.allocPrint(alloc, "{d}|{s}|{d}|{d}|{d}|{s}\n", .{ ci, case.name, n, rawlen, @intFromEnum(info.dtype), SHARDS[shard] }));
        log.info("{s}: type={} n={d} first={d:.6}", .{ case.name, info.dtype, n, out[0] });
    }
    const mf = try std.Io.Dir.createFile(.cwd(), io, "/tmp/gguf_deq/manifest.txt", .{});
    try mf.writePositionalAll(io, manifest.items, 0);
    mf.close(io);
    log.info("OK: dumped {d} tensors to /tmp/gguf_deq", .{cases.len});
}
