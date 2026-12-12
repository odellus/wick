//! 11.4 decode lever: bandwidth-saturating affine-int4 GEMV (M=1) on gfx1151.
//! y[N] = dequant(W)[N,K] @ x[K]. Row-per-CTA: each CTA owns BN rows of W,
//! dequants packed 4-bit (w=q*scale-min), multiplies by x and reduces over K
//! (elementwise mul + sum, NO MFMA — pure VALU + bandwidth). Many CTAs over N
//! for occupancy. Host quantizes random W, f32 reference, compares + times vs
//! f16 XLA gemm at M=1.
const std = @import("std");
const zml = @import("zml");
const tri = zml.kernel.triton;
const Tensor = zml.Tensor;

pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.q4k_gemv);

const N: i64 = 8192;
const K: i64 = 2048;

pub const Gemv = struct {
    pub const Cfg = struct { BN: i32 = 16, BK: i32 = 512, N: i32 = N, K: i32 = K };
    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "q4k_gemv",
        .inputs = &.{ "x_ptr", "q_ptr", "s_ptr", "m_ptr" },
        .outputs = &.{"y"},
        .run = run,
    });
    fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
        const a = try b.declareArgs(.{
            .x_ptr = .{ .ptr = .f16 }, .q_ptr = .{ .ptr = .i8 },
            .s_ptr = .{ .ptr = .f16 }, .m_ptr = .{ .ptr = .f16 },
            .y_ptr = .{ .ptr = .f16 },
        });
        const BN = cfg.BN; const BK = cfg.BK; const KK = cfg.K;
        const BKP = @divExact(BK, 2); const BKS = @divExact(BK, 32);
        const pid = b.programId(.x);
        const offs_n = pid.mul(BN).add(b.arange(0, BN, .i32));
        const offs_k = b.arange(0, BK, .i32);
        const offs_kp = b.arange(0, BKP, .i32);
        const offs_ks = b.arange(0, BKS, .i32);
        const x_ptrs0 = a.x_ptr.addPtr(offs_k);
        const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 2)), &.{ BN, BKP });
        const bk = b.broadcastTo(b.expandDims(offs_kp, 0), &.{ BN, BKP });
        const q_ptrs0 = a.q_ptr.addPtr(bn.add(bk));
        const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 32)), &.{ BN, BKS });
        const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
        const s_ptrs0 = a.s_ptr.addPtr(sn.add(sk));
        const m_ptrs0 = a.m_ptr.addPtr(sn.add(sk));
        const acc0 = b.zeros(&.{BN}, .f32);
        var loop = b.openFor(0, @divExact(KK, BK), 1, .{ x_ptrs0, q_ptrs0, s_ptrs0, m_ptrs0, acc0 });
        {
            const xp = loop.carried[0]; const qp = loop.carried[1];
            const sp = loop.carried[2]; const mp = loop.carried[3]; const ac = loop.carried[4];
            const xv = b.load(xp);
            const qbyte = b.load(qp).to(.i32).bitAnd(0xff);
            const codes = b.join(qbyte.bitAnd(15), qbyte.div(16));
            const q = b.reshape(codes, &.{ BN, BK }).to(.f16);
            const sc = b.load(sp);
            const mn = b.load(mp);
            const qg = b.reshape(q, &.{ BN, BKS, 32 });
            const sce = b.broadcastTo(b.expandDims(sc, 2), &.{ BN, BKS, 32 });
            const mne = b.broadcastTo(b.expandDims(mn, 2), &.{ BN, BKS, 32 });
            const w = b.reshape(qg.mul(sce).sub(mne), &.{ BN, BK });
            const xb = b.broadcastTo(b.expandDims(xv, 0), &.{ BN, BK });
            const part = b.sumOpts(w.mul(xb).to(.f32), .{ .axis = 1 });
            loop.yield(.{
                xp.addPtr(b.splat(BK, &.{BK})),
                qp.addPtr(b.splat(BKP, &.{ BN, BKP })),
                sp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                mp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                ac.add(part),
            });
        }
        const accf = loop.results[4];
        b.store(a.y_ptr.addPtr(offs_n), accf.to(.f16));
    }
};

fn forward(x: Tensor, q: Tensor, s: Tensor, m: Tensor) Tensor {
    return Gemv.Kernel.call(
        .{ .x_ptr = x, .q_ptr = q, .s_ptr = s, .m_ptr = m },
        .{ .y = .init(.{N}, .f16) },
        .{ .cfg = .{}, .grid = .{ @divExact(N, 16), 1, 1 }, .num_warps = 4, .num_stages = 3 },
    ).y;
}

fn mm16(x: Tensor, w: Tensor) Tensor {
    return x.dot(w, .k);
}

pub fn main(init: std.process.Init) !void {
    _ = &zml.bazel.runfiles;
    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    if (platform.target != .rocm) return error.NotRocm;
    log.info("platform target = {s}", .{@tagName(platform.target)});
    var prng: std.Random.DefaultPrng = .init(7);
    const rnd = prng.random();
    const W = try allocator.alloc(f32, N * K);
    defer allocator.free(W);
    for (W) |*v| v.* = rnd.float(f32) - 0.5;
    const Wd = try allocator.alloc(f32, N * K);
    defer allocator.free(Wd);
    const q = try allocator.alloc(u8, N * K / 2);
    defer allocator.free(q);
    const sc = try allocator.alloc(f16, N * K / 32);
    defer allocator.free(sc);
    const mn = try allocator.alloc(f16, N * K / 32);
    defer allocator.free(mn);
    for (0..N) |n| {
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
    const x = try allocator.alloc(f16, K);
    defer allocator.free(x);
    for (x) |*v| v.* = @floatCast(rnd.float(f32) - 0.5);
    const ref = try allocator.alloc(f32, N);
    defer allocator.free(ref);
    for (0..N) |n| {
        var acc: f32 = 0;
        for (0..K) |k| acc += @as(f32, @floatCast(x[k])) * Wd[n * K + k];
        ref[n] = acc;
    }
    const xs: Tensor = .init(.{K}, .f16);
    const qs: Tensor = .init(.{ N, K / 2 }, .i8);
    const ss: Tensor = .init(.{ N, K / 32 }, .f16);
    const ms: Tensor = .init(.{ N, K / 32 }, .f16);
    var exe = try platform.compileFn(allocator, io, forward, .{ xs, qs, ss, ms }, .{});
    defer exe.deinit();
    var xb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xs.shape(), std.mem.sliceAsBytes(x)));
    defer xb.deinit();
    var qb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(qs.shape(), std.mem.sliceAsBytes(q)));
    defer qb.deinit();
    var sb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ss.shape(), std.mem.sliceAsBytes(sc)));
    defer sb.deinit();
    var mb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ms.shape(), std.mem.sliceAsBytes(mn)));
    defer mb.deinit();
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    var yb: zml.Buffer = undefined;
    runner.run(io, .{ xb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    defer yb.deinit();
    const ys = try yb.toSliceAlloc(allocator, io);
    defer ys.free(allocator);
    var max_abs: f32 = 0; var close: usize = 0;
    for (ys.constItems(f16), 0..) |yv, i| {
        const d = @abs(@as(f32, @floatCast(yv)) - ref[i]);
        max_abs = @max(max_abs, d);
        if (d <= 0.02 or d <= 0.02 * @abs(ref[i])) close += 1;
    }
    const frac = @as(f64, @floatFromInt(close)) / @as(f64, @floatFromInt(N));
    log.info("q4k_gemv: max_abs={d:.5} close_frac={d:.4}", .{ max_abs, frac });
    if (frac < 0.999) return error.GemvMismatch;
    const ITERS: usize = 200;
    for (0..10) |_| runner.run(io, .{ xb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| runner.run(io, .{ xb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    const aff_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    const aff_bytes: f64 = @as(f64, @floatFromInt(N * K)) * 0.625;
    log.info("affine-int4 GEMV: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ aff_ms, aff_bytes / (aff_ms / 1e3) / 1e9 });
    // f16 XLA baseline at M=1: x[1,K] @ w[N,K]^T
    const xs2: Tensor = .init(.{ .m = 1, .k = K }, .f16);
    const wf: Tensor = .init(.{ .n = N, .k = K }, .f16);
    var mexe = try platform.compileFn(allocator, io, mm16, .{ xs2, wf }, .{});
    defer mexe.deinit();
    const Wdb = try allocator.alloc(f16, N * K);
    defer allocator.free(Wdb);
    for (Wdb, 0..) |*v, i| v.* = @floatCast(Wd[i]);
    var wbuf = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(wf.shape(), std.mem.sliceAsBytes(Wdb)));
    defer wbuf.deinit();
    const x2 = try allocator.alloc(f16, K);
    defer allocator.free(x2);
    @memcpy(x2, x);
    var xb2 = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xs2.shape(), std.mem.sliceAsBytes(x2)));
    defer xb2.deinit();
    var mrunner = try mexe.runner(allocator);
    defer mrunner.deinit(allocator);
    var ym: zml.Buffer = undefined;
    for (0..10) |_| mrunner.run(io, .{ xb2, wbuf }, .{&ym}, .{ .wait = true });
    const t1 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| mrunner.run(io, .{ xb2, wbuf }, .{&ym}, .{ .wait = true });
    const mm_ms = @as(f64, @floatFromInt(t1.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    const mm_bytes: f64 = @as(f64, @floatFromInt(N * K)) * 2.0;
    log.info("f16 XLA gemm M=1: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ mm_ms, mm_bytes / (mm_ms / 1e3) / 1e9 });
    log.info("affine GEMV speedup vs f16 XLA: {d:.2}x", .{mm_ms / aff_ms});
    log.info("AFFINE-INT4 GEMV ON GFX1151: PASS", .{});
}