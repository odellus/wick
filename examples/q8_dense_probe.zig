//! Sprint 12.3: native Q8_0 packed loading + integer dense GEMM on REAL weights.
//! (1) q80Pack lossless check on every Q8_0 2D dense weight (rel RMS ~0 vs f32
//! dequant — exact codes/scale, no requant). (2) gemmSym vs f16-dequant XLA on a
//! real dense weight (parity + speed), proving the integer dense path end-to-end.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const gguf = wick.gguf;
const Tensor = zml.Tensor;
const WT = wick.Tensor;

pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.q8_dense_probe);

const SHARD = "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
const SHARD2 = "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf";
const M: i64 = 16;

// Real Q8_0 dense shapes (N=out, K=in) from the UD-Q4_K_M shards.
const SHAPES = [_][2]i64{
    .{ 2048, 4096 }, // ssm_out, attn_output
    .{ 12288, 2048 }, // attn_qkv_gate
    .{ 8192, 2048 }, // attn_q
    .{ 512, 2048 }, // attn_k/v, ffn_gate/up_shexp
    .{ 2048, 512 }, // ffn_down_shexp
    .{ 64, 2048 }, // ssm_beta_alpha
    .{ 8192, 256 }, // hc_attn/ffn_up, output_hc_up
};

fn runGemm(alloc: std.mem.Allocator, io: std.Io, comptime N: i64, comptime K: i64, name: []const u8, q: []u8, sc: []f16) !void {
    const Fns = struct {
        fn sym(x: Tensor, qq: Tensor, scc: Tensor) Tensor {
            const q8 = wick.i8wmma.quantize(1, M, K, WT.fromZml(x));
            return wick.i8wmma.gemmSym(M, N, K, q8.xq, q8.xd, WT.fromZml(qq), WT.fromZml(scc)).z;
        }
        fn f16ref(x: Tensor, qq: Tensor, scc: Tensor) Tensor {
            const qw = WT.fromZml(qq).convert(.f16);
            const scw = WT.fromZml(scc).repeatInterleave(1, 32);
            const w = qw.mul(scw);
            return x.dotGeneral(w.transpose(.{ 1, 0 }).z, &.{.{ 1, 0 }}, &.{});
        }
    };
    const platform = try zml.Platform.auto(alloc, io, .{});
    defer platform.deinit(alloc, io);
    if (platform.target != .rocm) return error.NotRocm;
    var prng: std.Random.DefaultPrng = .init(7);
    const rnd = prng.random();
    const x = try alloc.alloc(f16, @intCast(M * K));
    defer alloc.free(x);
    for (x) |*v| v.* = @floatCast(rnd.float(f32) - 0.5);
    // host f32 reference (Q8 activations x real Q8_0 weights)
    const xdq = try alloc.alloc(f32, @intCast(M * K));
    defer alloc.free(xdq);
    for (0..M) |r| {
        for (0..@intCast(@divTrunc(K, 32))) |kb| {
            const base = r * @as(usize, @intCast(K)) + kb * 32;
            var ma: f32 = 0;
            for (0..32) |j| ma = @max(ma, @abs(@as(f32, @floatCast(x[base + j]))));
            const d: f32 = if (ma > 0) ma / 127.0 else 0;
            for (0..32) |j| {
                const qf = if (d > 0) @round(@as(f32, @floatCast(x[base + j])) / d) else 0;
                const qi: i8 = @intFromFloat(std.math.clamp(qf, -127, 127));
                xdq[base + j] = @as(f32, @floatFromInt(qi)) * d;
            }
        }
    }
    const ref = try alloc.alloc(f32, @intCast(M * N));
    defer alloc.free(ref);
    for (0..M) |i| for (0..@intCast(N)) |n| {
        var a: f32 = 0;
        for (0..@intCast(K)) |k| {
            const w = @as(f32, @floatFromInt(@as(i8, @bitCast(q[n * @as(usize, @intCast(K)) + k])))) * @as(f32, @floatCast(sc[n * @as(usize, @intCast(@divTrunc(K, 32))) + k / 32]));
            a += xdq[i * @as(usize, @intCast(K)) + k] * w;
        }
        ref[i * @as(usize, @intCast(N)) + n] = a;
    };
    const xs: Tensor = .init(.{ M, K }, .f16);
    const qs: Tensor = .init(.{ N, K }, .i8);
    const ss: Tensor = .init(.{ N, @divTrunc(K, 32) }, .f16);
    var exe = try platform.compileFn(alloc, io, Fns.sym, .{ xs, qs, ss }, .{});
    defer exe.deinit();
    var xb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xs.shape(), std.mem.sliceAsBytes(x)));
    defer xb.deinit();
    var qb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(qs.shape(), std.mem.sliceAsBytes(q)));
    defer qb.deinit();
    var sb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ss.shape(), std.mem.sliceAsBytes(sc)));
    defer sb.deinit();
    var runner = try exe.runner(alloc);
    defer runner.deinit(alloc);
    var yb: zml.Buffer = undefined;
    runner.run(io, .{ xb, qb, sb }, .{&yb}, .{ .wait = true });
    const ys = try yb.toSliceAlloc(alloc, io);
    defer ys.free(alloc);
    var se: f64 = 0; var sr: f64 = 0; var close: usize = 0;
    const yi = ys.constItems(f16);
    for (0..@intCast(M * N)) |i| {
        const yv: f32 = @floatCast(yi[i]);
        const df: f64 = yv - ref[i];
        se += df * df;
        sr += @as(f64, ref[i]) * ref[i];
        if (@abs(df) <= 0.02 or @abs(df) <= 0.02 * @abs(ref[i])) close += 1;
    }
    const frac = @as(f64, @floatFromInt(close)) / @as(f64, @floatFromInt(M * N));
    log.info("{s} N={d} K={d}: gemmSym vs Q8 ref rel_RMS={d:.6} close_frac={d:.4}", .{ name, N, K, @sqrt(se / sr), frac });
    if (frac < 0.999) return error.RealWeightMismatch;
    yb.deinit();
    const ITERS: usize = 100;
    for (0..10) |_| runner.run(io, .{ xb, qb, sb }, .{&yb}, .{ .wait = true });
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| runner.run(io, .{ xb, qb, sb }, .{&yb}, .{ .wait = true });
    const sym_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    yb.deinit();
    var fexe = try platform.compileFn(alloc, io, Fns.f16ref, .{ xs, qs, ss }, .{});
    defer fexe.deinit();
    var fr = try fexe.runner(alloc);
    defer fr.deinit(alloc);
    var yf: zml.Buffer = undefined;
    for (0..10) |_| fr.run(io, .{ xb, qb, sb }, .{&yf}, .{ .wait = true });
    const t1 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| fr.run(io, .{ xb, qb, sb }, .{&yf}, .{ .wait = true });
    const f16_ms = @as(f64, @floatFromInt(t1.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    yf.deinit();
    log.info("{s}: gemmSym {d:.4} ms vs f16-dequant {d:.4} ms = {d:.2}x", .{ name, sym_ms, f16_ms, f16_ms / sym_ms });
}

pub fn main(init: std.process.Init) !void {
    _ = &zml.bazel.runfiles;
    const alloc = init.gpa;
    const io = init.io;
    var worst_rms: f64 = 0;
    var nten: usize = 0;
    var total_n: usize = 0;
    // pick a real dense weight for the gemm test: out%64==0, in%32==0, sizable
    var pick_name: ?[]const u8 = null;
    var pick_in: i64 = 0;
    var pick_out: i64 = 0;
    var pick_q: ?[]u8 = null;
    var pick_sc: ?[]f16 = null;
    for ([_][]const u8{ SHARD, SHARD2 }) |path| {
        var file = try gguf.File.open(alloc, io, path);
        defer file.close(io);
        for (file.infos) |info| {
            if (info.dtype != .q8_0 or info.dims.len != 2) continue;
            const in = info.dims[0];
            const out = info.dims[1];
            if (@rem(in, 32) != 0) continue;
            const n = info.count();
            const raw = try alloc.alloc(u8, info.byteSize());
            defer alloc.free(raw);
            try file.readRaw(io, info, raw);
            const ref = try alloc.alloc(f32, n);
            defer alloc.free(ref);
            gguf.dequant(info, raw, ref);
            const q = try alloc.alloc(u8, n);
            defer alloc.free(q);
            const sc = try alloc.alloc(f16, n / 32);
            defer alloc.free(sc);
            gguf.q80Pack(raw, q, sc);
            var se: f64 = 0; var sr: f64 = 0;
            for (0..n) |e| {
                const w = @as(f32, @floatFromInt(@as(i8, @bitCast(q[e])))) * @as(f32, @floatCast(sc[e / 32]));
                const df: f64 = w - ref[e];
                se += df * df;
                sr += @as(f64, ref[e]) * ref[e];
            }
            const rms = @sqrt(se / sr);
            worst_rms = @max(worst_rms, rms);
            total_n += n;
            nten += 1;
            if (rms >= 1e-6) {
                log.err("{s}: rel RMS {d:.10} >= 1e-6 (not lossless)", .{ info.name, rms });
                return error.Q80PackMismatch;
            }
            const want = std.mem.indexOf(u8, info.name, "attn_qkv_gate") != null;
            if (@rem(out, 64) == 0 and in >= 256 and in <= 4096 and out >= 2048 and
                (pick_name == null or (want and std.mem.indexOf(u8, pick_name.?, "attn_qkv_gate") == null)))
            {
                if (pick_q) |old| alloc.free(old);
                if (pick_sc) |old| alloc.free(old);
                pick_name = info.name;
                pick_in = in;
                pick_out = out;
                pick_q = try alloc.dupe(u8, q);
                pick_sc = try alloc.dupe(f16, sc);
            }
        }
    }
    log.info("Q8_0 dense tensors: {d}  elements: {d}  worst rel RMS vs f32 dequant: {d:.10} (lossless < 1e-6)", .{ nten, total_n, worst_rms });
    const name = pick_name orelse return error.NoPick;
    const q = pick_q.?;
    defer alloc.free(q);
    const sc = pick_sc.?;
    defer alloc.free(sc);
    var ran = false;
    inline for (SHAPES) |s| {
        if (!ran and pick_out == s[0] and pick_in == s[1]) {
            try runGemm(alloc, io, s[0], s[1], name, q, sc);
            ran = true;
        }
    }
    if (!ran) {
        log.err("picked shape N={d} K={d} not in SHAPES table", .{ pick_out, pick_in });
        return error.ShapeNotInTable;
    }
    log.info("NATIVE Q8_0 PACKED LOADING + INTEGER DENSE GEMM ON REAL WEIGHTS: PASS", .{});
}
