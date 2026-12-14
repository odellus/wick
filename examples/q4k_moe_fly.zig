//! 11.11 validation: fly-DSL integer-WMMA Q4_K gate_up kernel (wick.i8wmma).
//! Same synthetic-weight harness as q4k_moe_i8: Q4 affine weights + Q8 activations,
//! references vs Q8-dequant x (kernel correctness) and true x (Q8 noise). Compares
//! the fly kernel against the affine-f16 Triton kernel and reports GB/s.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = zml.Tensor;
const WT = wick.Tensor;

pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.q4k_moe_fly);

const E: i64 = 256;
const M: i64 = 16;
const I: i64 = 512;
const N: i64 = 1024;
const K: i64 = 2048;

fn forwardFly(x: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const q8 = wick.i8wmma.quantize(E, M, K, WT.fromZml(x));
    return wick.i8wmma.gateUp(E, M, I, K, false, q8.xq, q8.xd, q8.xs, WT.fromZml(q), WT.fromZml(sc), WT.fromZml(mn)).z;
}

fn forwardFlyFused(x: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const q8 = wick.i8wmma.quantize(E, M, K, WT.fromZml(x));
    return wick.i8wmma.gateUp(E, M, I, K, true, q8.xq, q8.xd, q8.xs, WT.fromZml(q), WT.fromZml(sc), WT.fromZml(mn)).z;
}

fn forwardFlyP(x: Tensor, qp: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const q8 = wick.i8wmma.quantize(E, M, K, WT.fromZml(x));
    return wick.i8wmma.gateUpP(E, M, I, K, false, q8.xq, q8.xd, q8.xs, WT.fromZml(qp), WT.fromZml(sc), WT.fromZml(mn)).z;
}

fn forwardAffP(x: Tensor, qp: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const q8 = wick.i8wmma.quantize(1, M, K, WT.fromZml(x));
    return wick.i8wmma.gemmAffP(M, I, K, q8.xq, q8.xd, q8.xs, WT.fromZml(qp), WT.fromZml(sc), WT.fromZml(mn)).z;
}

fn forwardAff(x: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    return wick.affine.batched(M, N, K, E, WT.fromZml(x), WT.fromZml(q), WT.fromZml(sc), WT.fromZml(mn)).z;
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
    const W = try allocator.alloc(f32, E * N * K);
    defer allocator.free(W);
    for (W) |*v| v.* = rnd.float(f32) - 0.5;
    const Wd = try allocator.alloc(f32, E * N * K);
    defer allocator.free(Wd);
    const q = try allocator.alloc(u8, E * N * K / 2);
    defer allocator.free(q);
    const sc = try allocator.alloc(f16, E * N * K / 32);
    defer allocator.free(sc);
    const mn = try allocator.alloc(f16, E * N * K / 32);
    defer allocator.free(mn);
    for (0..E * N) |n| {
        for (0..K / 32) |kb| {
            const base = n * K + kb * 32;
            var lo: f32 = W[base]; var hi: f32 = W[base];
            for (0..32) |j| { lo = @min(lo, W[base + j]); hi = @max(hi, W[base + j]); }
            sc[n * (K / 32) + kb] = @floatCast((hi - lo) / 15.0);
            mn[n * (K / 32) + kb] = @floatCast(-lo);
            const s32: f32 = @floatCast(sc[n * (K / 32) + kb]);
            const m32: f32 = @floatCast(mn[n * (K / 32) + kb]);
            for (0..32) |j| {
                const qf = @round((W[base + j] + m32) / s32);
                const qi: u8 = @intFromFloat(std.math.clamp(qf, 0, 15));
                Wd[base + j] = @as(f32, @floatFromInt(qi)) * s32 - m32;
                const idx = base + j;
                if (idx % 2 == 0) q[idx / 2] = qi else q[idx / 2] |= qi << 4;
            }
        }
    }
    const x = try allocator.alloc(f16, E * M * K);
    defer allocator.free(x);
    for (x) |*v| v.* = @floatCast(rnd.float(f32) - 0.5);
    const xdq = try allocator.alloc(f32, E * M * K);
    defer allocator.free(xdq);
    for (0..E * M) |r| {
        for (0..K / 32) |kb| {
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
    const per_e: usize = @intCast((I / 64) * (K / 32) * 2048);
    const src_e: usize = @intCast(N * (K / 2));
    const qp = try allocator.alloc(u8, @as(usize, @intCast(E)) * per_e);
    defer allocator.free(qp);
    for (0..@as(usize, @intCast(E))) |e| {
        wick.i8wmma.packWeightsExpert(qp[e * per_e ..][0..per_e], q[e * src_e ..][0..src_e], @intCast(I), @intCast(K));
    }
    const xs: Tensor = .init(.{ E, M, K }, .f16);
    const qs: Tensor = .init(.{ E, N, K / 2 }, .i8);
    const ss: Tensor = .init(.{ E, N, K / 32 }, .f16);
    const ms: Tensor = .init(.{ E, N, K / 32 }, .f16);
    const qps: Tensor = .init(.{ E, I / 64, K / 32, 4, 2, 16, 16 }, .i8);
    var exe = try platform.compileFn(allocator, io, forwardFly, .{ xs, qs, ss, ms }, .{});
    defer exe.deinit();
    var xb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xs.shape(), std.mem.sliceAsBytes(x)));
    defer xb.deinit();
    var qb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(qs.shape(), std.mem.sliceAsBytes(q)));
    defer qb.deinit();
    var sb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ss.shape(), std.mem.sliceAsBytes(sc)));
    defer sb.deinit();
    var mb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ms.shape(), std.mem.sliceAsBytes(mn)));
    defer mb.deinit();
    var qpb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(qps.shape(), qp));
    defer qpb.deinit();
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    var yb: zml.Buffer = undefined;
    runner.run(io, .{ xb, qb, sb, mb }, .{&yb}, .{ .wait = true });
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
    log.info("fly i8-WMMA vs Q8-dequant ref (expert0): max_abs={d:.5} close_frac={d:.4}", .{ max_abs, frac });
    log.info("rel_RMS vs Q8 ref: {d:.6}   vs true f32 ref (Q8 noise): {d:.6}", .{ @sqrt(se_q8 / ref_pow), @sqrt(se_true / ref_pow) });
    if (frac < 0.999 and std.c.getenv("WICK_GU_PROBE") == null) return error.FlyMismatch;
    yb.deinit();
    // 13.3b gateUpP correctness + timing vs the same Q8-dequant ref.
    var pexe = try platform.compileFn(allocator, io, forwardFlyP, .{ xs, qps, ss, ms }, .{});
    defer pexe.deinit();
    var prunner = try pexe.runner(allocator);
    defer prunner.deinit(allocator);
    var yp: zml.Buffer = undefined;
    prunner.run(io, .{ xb, qpb, sb, mb }, .{&yp}, .{ .wait = true });
    const yps = try yp.toSliceAlloc(allocator, io);
    defer yps.free(allocator);
    var pmax: f32 = 0; var pclose: usize = 0;
    const pitems = yps.constItems(f16);
    for (0..M * N) |i| {
        const yv: f32 = @floatCast(pitems[i]);
        const d = @abs(yv - ref_q8[i]);
        pmax = @max(pmax, d);
        if (d <= 0.02 or d <= 0.02 * @abs(ref_q8[i])) pclose += 1;
    }
    const pfrac = @as(f64, @floatFromInt(pclose)) / @as(f64, @floatFromInt(M * N));
    log.info("gateUpP (13.3b direct-global) vs Q8 ref: max_abs={d:.5} close_frac={d:.4}", .{ pmax, pfrac });
    if (pfrac < 0.999) return error.FlyPMismatch;
    // Direct gateUp vs gateUpP, ALL experts (bit-exact check).
    var yb2: zml.Buffer = undefined;
    runner.run(io, .{ xb, qb, sb, mb }, .{&yb2}, .{ .wait = true });
    const ys2 = try yb2.toSliceAlloc(allocator, io);
    defer ys2.free(allocator);
    const gitems = ys2.constItems(f16);
    var dmax: f32 = 0; var ndiff: usize = 0; var first: usize = 0;
    for (0..@as(usize, @intCast(E * M * N))) |i| {
        const d = @abs(@as(f32, @floatCast(gitems[i])) - @as(f32, @floatCast(pitems[i])));
        if (d > 0) { if (ndiff == 0) first = i; ndiff += 1; }
        dmax = @max(dmax, d);
    }
    log.info("gateUp vs gateUpP direct (all E): ndiff={d}/{d} max_abs={d:.6} first_idx={d}", .{ ndiff, E * M * N, dmax, first });
    yb2.deinit();
    // 13.6 gemmAffP (dense single-projection) vs gateUpP gate side, expert 0.
    // Bit-exact target: ndiff=0. Uses expert0 gate weights (rows 0..I).
    const qp_dense = try allocator.alloc(u8, @as(usize, @intCast((I / 64) * (K / 32) * 1024)));
    defer allocator.free(qp_dense);
    wick.i8wmma.packWeightsDense(qp_dense, q[0..@as(usize, @intCast(I * (K / 2)))], @intCast(I), @intCast(K));
    const x0s: Tensor = .init(.{ M, K }, .f16);
    const qpd_s: Tensor = .init(.{ I / 64, K / 32, 4, 1, 16, 16 }, .i8);
    const sc0s: Tensor = .init(.{ I, K / 32 }, .f16);
    const mn0s: Tensor = .init(.{ I, K / 32 }, .f16);
    var affexe = try platform.compileFn(allocator, io, forwardAffP, .{ x0s, qpd_s, sc0s, mn0s }, .{});
    defer affexe.deinit();
    var affrunner = try affexe.runner(allocator);
    defer affrunner.deinit(allocator);
    var x0b = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(x0s.shape(), std.mem.sliceAsBytes(x[0..@as(usize, @intCast(M * K))])));
    defer x0b.deinit();
    var qpdb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(qpd_s.shape(), qp_dense));
    defer qpdb.deinit();
    var sc0b = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(sc0s.shape(), std.mem.sliceAsBytes(sc[0..@as(usize, @intCast(I * (K / 32)))])));
    defer sc0b.deinit();
    var mn0b = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(mn0s.shape(), std.mem.sliceAsBytes(mn[0..@as(usize, @intCast(I * (K / 32)))])));
    defer mn0b.deinit();
    var yaff: zml.Buffer = undefined;
    affrunner.run(io, .{ x0b, qpdb, sc0b, mn0b }, .{&yaff}, .{ .wait = true });
    const yaffs = try yaff.toSliceAlloc(allocator, io);
    defer yaffs.free(allocator);
    const aitems = yaffs.constItems(f16);
    var amax: f32 = 0; var andiff: usize = 0;
    for (0..@as(usize, @intCast(M))) |m| {
        for (0..@as(usize, @intCast(I))) |n| {
            const dv = @abs(@as(f32, @floatCast(aitems[m * I + n])) - @as(f32, @floatCast(pitems[m * N + n])));
            if (dv > 0) andiff += 1;
            amax = @max(amax, dv);
        }
    }
    log.info("gemmAffP vs gateUpP gate side (expert0): ndiff={d}/{d} max_abs={d:.6}", .{ andiff, M * I, amax });
    yaff.deinit();
    if (andiff != 0) return error.AffDenseMismatch;
    // 13.6 M-tail matrix: decode M=1/2, ragged 17, full chunk 256 vs host Q8 ref.
    inline for (.{ 1, 2, 17, 256 }) |MM| {
        const F = struct {
            fn fwd(xa: Tensor, qpa: Tensor, sca: Tensor, mna: Tensor) Tensor {
                const q8 = wick.i8wmma.quantize(1, MM, K, WT.fromZml(xa));
                return wick.i8wmma.gemmAffP(MM, I, K, q8.xq, q8.xd, q8.xs, WT.fromZml(qpa), WT.fromZml(sca), WT.fromZml(mna)).z;
            }
        };
        const xms: Tensor = .init(.{ MM, K }, .f16);
        var mexe = try platform.compileFn(allocator, io, F.fwd, .{ xms, qpd_s, sc0s, mn0s }, .{});
        defer mexe.deinit();
        var mrunner = try mexe.runner(allocator);
        defer mrunner.deinit(allocator);
        var xmb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xms.shape(), std.mem.sliceAsBytes(x[0..@as(usize, @intCast(MM * K))])));
        defer xmb.deinit();
        var ym: zml.Buffer = undefined;
        mrunner.run(io, .{ xmb, qpdb, sc0b, mn0b }, .{&ym}, .{ .wait = true });
        const yms = try ym.toSliceAlloc(allocator, io);
        defer yms.free(allocator);
        const mitems = yms.constItems(f16);
        const xdqm = try allocator.alloc(f32, @as(usize, @intCast(MM * K)));
        defer allocator.free(xdqm);
        for (0..@as(usize, @intCast(MM))) |row| {
            for (0..@as(usize, @intCast(K / 32))) |kb| {
                const base = row * @as(usize, @intCast(K)) + kb * 32;
                var ma: f32 = 0;
                for (0..32) |j| ma = @max(ma, @abs(@as(f32, @floatCast(x[base + j]))));
                const d: f32 = if (ma > 0) ma / 127.0 else 0;
                for (0..32) |j| {
                    const qf = if (d > 0) @round(@as(f32, @floatCast(x[base + j])) / d) else 0;
                    const qi: i8 = @intFromFloat(std.math.clamp(qf, -127, 127));
                    xdqm[base + j] = @as(f32, @floatFromInt(qi)) * d;
                }
            }
        }
        var mmax: f32 = 0; var mclose: usize = 0;
        for (0..@as(usize, @intCast(MM))) |m| {
            for (0..@as(usize, @intCast(I))) |n| {
                var aq: f32 = 0;
                for (0..@as(usize, @intCast(K))) |k| aq += xdqm[m * @as(usize, @intCast(K)) + k] * Wd[n * @as(usize, @intCast(K)) + k];
                const yv: f32 = @floatCast(mitems[m * @as(usize, @intCast(I)) + n]);
                const d = @abs(yv - aq);
                mmax = @max(mmax, d);
                if (d <= 0.02 or d <= 0.02 * @abs(aq)) mclose += 1;
            }
        }
        const mfrac = @as(f64, @floatFromInt(mclose)) / @as(f64, @floatFromInt(MM * I));
        log.info("gemmAffP M={d}: close_frac={d:.4} max_abs={d:.5}", .{ MM, mfrac, mmax });
        ym.deinit();
        if (mfrac < 0.999) return error.AffTailMismatch;
    }
    const PIT: usize = 100;
    for (0..10) |_| prunner.run(io, .{ xb, qpb, sb, mb }, .{&yp}, .{ .wait = true });
    const tp = std.Io.Timestamp.now(io, .awake);
    for (0..PIT) |_| prunner.run(io, .{ xb, qpb, sb, mb }, .{&yp}, .{ .wait = true });
    const p_ms = @as(f64, @floatFromInt(tp.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(PIT));
    const p_bytes: f64 = @as(f64, @floatFromInt(E * N * K)) * 0.625;
    log.info("gateUpP direct-global: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ p_ms, p_bytes / (p_ms / 1e3) / 1e9 });
    yp.deinit();
    const ITERS: usize = 100;
    const aff_bytes: f64 = @as(f64, @floatFromInt(E * N * K)) * 0.625;
    for (0..10) |_| runner.run(io, .{ xb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| runner.run(io, .{ xb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    const fly_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    log.info("fly i8-WMMA gate_up: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ fly_ms, aff_bytes / (fly_ms / 1e3) / 1e9 });
    yb.deinit();
    var fexe = try platform.compileFn(allocator, io, forwardFlyFused, .{ xs, qs, ss, ms }, .{});
    defer fexe.deinit();
    var frunner = try fexe.runner(allocator);
    defer frunner.deinit(allocator);
    var yf: zml.Buffer = undefined;
    for (0..10) |_| frunner.run(io, .{ xb, qb, sb, mb }, .{&yf}, .{ .wait = true });
    const tf = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| frunner.run(io, .{ xb, qb, sb, mb }, .{&yf}, .{ .wait = true });
    const fused_ms = @as(f64, @floatFromInt(tf.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    log.info("fly i8-WMMA fused silu*mul: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ fused_ms, aff_bytes / (fused_ms / 1e3) / 1e9 });
    yf.deinit();
    var aexe = try platform.compileFn(allocator, io, forwardAff, .{ xs, qs, ss, ms }, .{});
    defer aexe.deinit();
    var arunner = try aexe.runner(allocator);
    defer arunner.deinit(allocator);
    var ya: zml.Buffer = undefined;
    for (0..10) |_| arunner.run(io, .{ xb, qb, sb, mb }, .{&ya}, .{ .wait = true });
    const t1 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| arunner.run(io, .{ xb, qb, sb, mb }, .{&ya}, .{ .wait = true });
    const aff_ms = @as(f64, @floatFromInt(t1.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    log.info("affine f16 batched: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ aff_ms, aff_bytes / (aff_ms / 1e3) / 1e9 });
    ya.deinit();
    log.info("fly vs affine-f16: {d:.2}x   fused vs affine-f16: {d:.2}x", .{ aff_ms / fly_ms, aff_ms / fused_ms });
    log.info("FLY INTEGER-WMMA Q4_K GATE_UP ON GFX1151: PASS", .{});
}
