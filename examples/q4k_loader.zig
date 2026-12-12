//! 11.3: GGUF Q4_K -> affine-int4 packed loader verification on real weights.
//! Loads every Q4_K tensor from the UD-Q4_K_M shards, converts via gguf.q4kAffine,
//! reconstructs w = q*f16(scale) - f16(min) and checks rel RMS vs the f32 Q4_K
//! dequant (< 0.1%, the 11.2 criterion). Reports resident bytes: Q4_K raw vs
//! affine-int4 packed vs f16-equivalent.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const gguf = wick.gguf;

pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.q4k_loader);

const SHARD = "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
const SHARD2 = "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf";

pub fn main(init: std.process.Init) !void {
    _ = &zml.bazel.runfiles;
    const alloc = init.gpa;
    const io = init.io;
    var total_raw: usize = 0;
    var total_aff: usize = 0;
    var total_n: usize = 0;
    var worst_rms: f64 = 0;
    var nten: usize = 0;
    for ([_][]const u8{ SHARD, SHARD2 }) |path| {
        var file = try gguf.File.open(alloc, io, path);
        defer file.close(io);
        for (file.infos) |info| {
            if (info.dtype != .q4_K) continue;
            const n = info.count();
            if (n % 256 != 0) continue;
            const raw = try alloc.alloc(u8, info.byteSize());
            defer alloc.free(raw);
            try file.readRaw(io, info, raw);
            const ref = try alloc.alloc(f32, n);
            defer alloc.free(ref);
            gguf.dequant(info, raw, ref);
            const q = try alloc.alloc(u8, n / 2);
            defer alloc.free(q);
            const sc = try alloc.alloc(f16, n / 32);
            defer alloc.free(sc);
            const mn = try alloc.alloc(f16, n / 32);
            defer alloc.free(mn);
            gguf.q4kAffine(raw, q, sc, mn);
            var se: f64 = 0;
            var sr: f64 = 0;
            for (0..n) |e| {
                const qv: u8 = (q[e / 2] >> @as(u3, @intCast(4 * (e % 2)))) & 0xF;
                const w = @as(f32, @floatFromInt(qv)) * @as(f32, @floatCast(sc[e / 32])) - @as(f32, @floatCast(mn[e / 32]));
                const df: f64 = w - ref[e];
                se += df * df;
                const rf: f64 = ref[e];
                sr += rf * rf;
            }
            const rms = @sqrt(se / sr);
            worst_rms = @max(worst_rms, rms);
            total_raw += raw.len;
            total_aff += q.len + sc.len * 2 + mn.len * 2;
            total_n += n;
            nten += 1;
            if (rms >= 0.001) {
                log.err("{s}: rel RMS {d:.6} >= 0.001", .{ info.name, rms });
                return error.Q4kAffineMismatch;
            }
        }
    }
    const f16_bytes = total_n * 2;
    log.info("Q4_K tensors: {d}  elements: {d}", .{ nten, total_n });
    log.info("worst rel RMS vs f32 Q4_K: {d:.6} (criterion < 0.001)", .{worst_rms});
    log.info("resident GB: Q4_K raw {d:.2} | affine-int4 {d:.2} | f16 {d:.2}", .{ @as(f64, @floatFromInt(total_raw)) / 1e9, @as(f64, @floatFromInt(total_aff)) / 1e9, @as(f64, @floatFromInt(f16_bytes)) / 1e9 });
    log.info("affine vs f16 compression: {d:.2}x", .{@as(f64, @floatFromInt(f16_bytes)) / @as(f64, @floatFromInt(total_aff))});
    log.info("Q4_K -> AFFINE-INT4 LOADER: PASS", .{});
}
