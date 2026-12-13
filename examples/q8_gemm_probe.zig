//! Sprint 12.3 validation: SYMMETRIC Q8_0 integer-WMMA dense GEMM (wick.i8wmma.gemmSym).
//! The integer compute beat: no affine min/qsum correction. Compares vs the
//! f16-dequant XLA gemm (Q8_0 codes -> f16 -> b.dot) on identical weights.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = zml.Tensor;
const WT = wick.Tensor;

pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.q8_gemm_probe);

const M: i64 = 16;
const N: i64 = 2048;
const K: i64 = 2048;
const G: i64 = K / 32;

fn forwardSym(x: Tensor, q: Tensor, sc: Tensor) Tensor {
    const q8 = wick.i8wmma.quantize(1, M, K, WT.fromZml(x));
    return wick.i8wmma.gemmSym(M, N, K, q8.xq, q8.xd, WT.fromZml(q), WT.fromZml(sc)).z;
}

fn forwardF16(x: Tensor, q: Tensor, sc: Tensor) Tensor {
    const qw = WT.fromZml(q).convert(.f16);
    const scw = WT.fromZml(sc).repeatInterleave(1, 32);
    const w = qw.mul(scw);
    return x.dotGeneral(w.transpose(.{ 1, 0 }).z, &.{.{ 1, 0 }}, &.{});
}

pub fn main(init: std.process.Init) !void {
    _ = &zml.bazel.runfiles;
    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    if (platform.target != .rocm) return error.NotRocm;
    var prng: std.Random.DefaultPrng = .init(7);
    const rnd = prng.random();
    const W = try allocator.alloc(f32, N * K);
    defer allocator.free(W);
    for (W) |*v| v.* = rnd.float(f32) - 0.5;
    const Wd = try allocator.alloc(f32, N * K);
    defer allocator.free(Wd);
    const q = try allocator.alloc(i8, N * K);
    defer allocator.free(q);
    const sc = try allocator.alloc(f16, N * G);
    defer allocator.free(sc);
    for (0..N) |n| {
        for (0..G) |kb| {
            const base = n * K + kb * 32;
            var ma: f32 = 0;
            for (0..32) |j| ma = @max(ma, @abs(W[base + j]));
            const d: f32 = if (ma > 0) ma / 127.0 else 0;
            sc[n * G + kb] = @floatCast(d);
            const d32: f32 = @floatCast(sc[n * G + kb]);
            for (0..32) |j| {
                const qf = if (d32 > 0) @round(W[base + j] / d32) else 0;
                const qi: i8 = @intFromFloat(std.math.clamp(qf, -127, 127));
                q[base + j] = qi;
                Wd[base + j] = @as(f32, @floatFromInt(qi)) * d32;
            }
        }
    }
    const x = try allocator.alloc(f16, M * K);
    defer allocator.free(x);
    for (x) |*v| v.* = @floatCast(rnd.float(f32) - 0.5);
    const xdq = try allocator.alloc(f32, M * K);
    defer allocator.free(xdq);
    for (0..M) |r| {
        for (0..G) |kb| {
            const base = r * K + kb * 32;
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
    const ref_q8 = try allocator.alloc(f32, M * N);
    defer allocator.free(ref_q8);
    const ref_true = try allocator.alloc(f32, M * N);
    defer allocator.free(ref_true);
    for (0..M) |i| for (0..N) |n| {
        var aq: f32 = 0; var at: f32 = 0;
        for (0..K) |k| {
            aq += xdq[i * K + k] * Wd[n * K + k];
            at += @as(f32, @floatCast(x[i * K + k])) * Wd[n * K + k];
        }
        ref_q8[i * N + n] = aq;
        ref_true[i * N + n] = at;
    };
    const xs: Tensor = .init(.{ M, K }, .f16);
    const qs: Tensor = .init(.{ N, K }, .i8);
    const ss: Tensor = .init(.{ N, G }, .f16);
    var exe = try platform.compileFn(allocator, io, forwardSym, .{ xs, qs, ss }, .{});
    defer exe.deinit();
    var xb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xs.shape(), std.mem.sliceAsBytes(x)));
    defer xb.deinit();
    var qb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(qs.shape(), std.mem.sliceAsBytes(q)));
    defer qb.deinit();
    var sb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ss.shape(), std.mem.sliceAsBytes(sc)));
    defer sb.deinit();
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    var yb: zml.Buffer = undefined;
    runner.run(io, .{ xb, qb, sb }, .{&yb}, .{ .wait = true });
    const ys = try yb.toSliceAlloc(allocator, io);
    defer ys.free(allocator);
    var max_abs: f32 = 0; var close: usize = 0;
    var se_q8: f64 = 0; var se_true: f64 = 0; var ref_pow: f64 = 0;
    const yitems = ys.constItems(f16);
    for (0..M * N) |i| {
        const yv: f32 = @floatCast(yitems[i]);
        const d = @abs(yv - ref_q8[i]);
        max_abs = @max(max_abs, d);
        if (d <= 0.02 or d <= 0.02 * @abs(ref_q8[i])) close += 1;
        se_q8 += @as(f64, (yv - ref_q8[i]) * (yv - ref_q8[i]));
        se_true += @as(f64, (yv - ref_true[i]) * (yv - ref_true[i]));
        ref_pow += @as(f64, ref_true[i] * ref_true[i]);
    }
    const frac = @as(f64, @floatFromInt(close)) / @as(f64, @floatFromInt(M * N));
    log.info("sym i8-WMMA vs Q8-dequant ref: max_abs={d:.5} close_frac={d:.4}", .{ max_abs, frac });
    log.info("rel_RMS vs Q8 ref: {d:.6}   vs true f32 ref (Q8 noise): {d:.6}", .{ @sqrt(se_q8 / ref_pow), @sqrt(se_true / ref_pow) });
    if (frac < 0.999) return error.SymMismatch;
    yb.deinit();
    const ITERS: usize = 100;
    const bytes: f64 = @as(f64, @floatFromInt(N * K)) * 1.0625;
    for (0..10) |_| runner.run(io, .{ xb, qb, sb }, .{&yb}, .{ .wait = true });
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| runner.run(io, .{ xb, qb, sb }, .{&yb}, .{ .wait = true });
    const sym_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    log.info("sym i8-WMMA gemm: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ sym_ms, bytes / (sym_ms / 1e3) / 1e9 });
    yb.deinit();
    var fexe = try platform.compileFn(allocator, io, forwardF16, .{ xs, qs, ss }, .{});
    defer fexe.deinit();
    var frunner = try fexe.runner(allocator);
    defer frunner.deinit(allocator);
    var yf: zml.Buffer = undefined;
    for (0..10) |_| frunner.run(io, .{ xb, qb, sb }, .{&yf}, .{ .wait = true });
    const t1 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| frunner.run(io, .{ xb, qb, sb }, .{&yf}, .{ .wait = true });
    const f16_ms = @as(f64, @floatFromInt(t1.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    log.info("f16-dequant XLA gemm: {d:.4} ms/iter", .{f16_ms});
    yf.deinit();
    log.info("sym integer vs f16-dequant: {d:.2}x", .{f16_ms / sym_ms});
    log.info("SYMMETRIC Q8_0 INTEGER-WMMA GEMM ON GFX1151: PASS", .{});
}
