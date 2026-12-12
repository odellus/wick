//! 11.4 feasibility: custom Triton affine-int4 dequant-in-kernel GEMM on gfx1151.
//! y[M,N] = x[M,K] @ dequant(W)[K,N], W stored affine-int4 (packed 4-bit q in
//! [0,15] + f16 scale/min per 32 along K). In-kernel dequant w = q*scale - min.
//! Host quantizes a random W, computes f32 reference, compares kernel output.
const std = @import("std");
const zml = @import("zml");
const tri = zml.kernel.triton;
const Tensor = zml.Tensor;
const Shape = zml.Shape;

pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.q4k_gemm);

const M: i64 = 32;
const N: i64 = 8192;
const K: i64 = 2048;

pub const Q4kGemm = struct {
    pub const Cfg = struct { BM: i32 = 16, BN: i32 = 64, BK: i32 = 128, M: i32 = M, N: i32 = N, K: i32 = K };
    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "q4k_gemm",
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
        const BM = cfg.BM; const BN = cfg.BN; const BK = cfg.BK;
        const NN = cfg.N; const KK = cfg.K;
        const BKP = @divExact(BK, 2); const BKS = @divExact(BK, 32);
        const pid_m = b.programId(.x); const pid_n = b.programId(.y);
        const offs_m = pid_m.mul(BM).add(b.arange(0, BM, .i32));
        const mask_m = offs_m.lt(cfg.M);
        const xmask = b.broadcastTo(b.expandDims(mask_m, 1), &.{ BM, BK });
        const ymask = b.broadcastTo(b.expandDims(mask_m, 1), &.{ BM, BN });
        const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
        const offs_k = b.arange(0, BK, .i32);
        const offs_kp = b.arange(0, BKP, .i32);
        const offs_ks = b.arange(0, BKS, .i32);

        const am = b.broadcastTo(b.expandDims(offs_m, 1).mul(KK), &.{ BM, BK });
        const ak = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BM, BK });
        const a_ptrs0 = a.x_ptr.addPtr(am.add(ak));
        const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK,2)), &.{ BN, BKP });
        const bk = b.broadcastTo(b.expandDims(offs_kp, 0), &.{ BN, BKP });
        const b_ptrs0 = a.q_ptr.addPtr(bn.add(bk));
        const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK,32)), &.{ BN, BKS });
        const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
        const s_ptrs0 = a.s_ptr.addPtr(sn.add(sk));
        const m_ptrs0 = a.m_ptr.addPtr(sn.add(sk));
        const acc0 = b.zeros(&.{ BM, BN }, .f32);

        var loop = b.openFor(0, @divExact(KK, BK), 1, .{ a_ptrs0, b_ptrs0, s_ptrs0, m_ptrs0, acc0 });
        {
            const ap = loop.carried[0]; const bp = loop.carried[1];
            const sp = loop.carried[2]; const mp = loop.carried[3]; const ac = loop.carried[4];
            const av = b.loadOpts(ap, .{ .mask = xmask, .other = b.zeros(&.{ BM, BK }, .f16) });
            const qp = b.load(bp).to(.i32).bitAnd(0xff);
            const codes = b.join(qp.bitAnd(15), qp.div(16));
            const q = b.reshape(codes, &.{ BN, BK }).to(.f16);
            const sc = b.load(sp);
            const mn = b.load(mp);
            const qg = b.reshape(q, &.{ BN, BKS, 32 });
            const sce = b.broadcastTo(b.expandDims(sc, 2), &.{ BN, BKS, 32 });
            const mne = b.broadcastTo(b.expandDims(mn, 2), &.{ BN, BKS, 32 });
            const w = b.reshape(qg.mul(sce).sub(mne), &.{ BN, BK });
            const nac = b.dot(av, b.trans(w, &.{ 1, 0 }), ac);
            loop.yield(.{
                ap.addPtr(b.splat(BK, &.{ BM, BK })),
                bp.addPtr(b.splat(BKP, &.{ BN, BKP })),
                sp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                mp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                nac,
            });
        }
        const accf = loop.results[4];
        const ym = b.broadcastTo(b.expandDims(offs_m, 1).mul(NN), &.{ BM, BN });
        const yn = b.broadcastTo(b.expandDims(offs_n, 0), &.{ BM, BN });
        const y_ptrs = a.y_ptr.addPtr(ym.add(yn));
        b.storeOpts(y_ptrs, accf.to(.f16), .{ .mask = ymask });
    }
};

fn forward(x: Tensor, q: Tensor, s: Tensor, m: Tensor) Tensor {
    return Q4kGemm.Kernel.call(
        .{ .x_ptr = x, .q_ptr = q, .s_ptr = s, .m_ptr = m },
        .{ .y = .init(.{ M, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ (M + 16 - 1) / 16, @divExact(N, 64), 1 }, .num_warps = 4, .num_stages = 3 },
    ).y;
}


fn mm16(x: Tensor, w: Tensor) Tensor {
    return x.dot(w, .k);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    if (platform.target != .rocm) return error.NotRocm;
    log.info("platform target = {s}", .{@tagName(platform.target)});

    var prng: std.Random.DefaultPrng = .init(7);
    const rnd = prng.random();
    // Host random W[N,K], quantize per-32 along K to affine-int4.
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
            const scale = (hi - lo) / 15.0;
            const minv = -lo;
            sc[n * (K / 32) + kb] = @floatCast(scale);
            mn[n * (K / 32) + kb] = @floatCast(minv);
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
    const x = try allocator.alloc(f16, M * K);
    defer allocator.free(x);
    for (x) |*v| v.* = @floatCast(rnd.float(f32) - 0.5);
    // f32 reference y = x @ Wd^T
    const ref = try allocator.alloc(f32, M * N);
    defer allocator.free(ref);
    for (0..M) |i| for (0..N) |n| {
        var acc: f32 = 0;
        for (0..K) |k| acc += @as(f32, @floatCast(x[i * K + k])) * Wd[n * K + k];
        ref[i * N + n] = acc;
    };

    const xs: Tensor = .init(.{ .m = M, .k = K }, .f16);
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
    const frac = @as(f64, @floatFromInt(close)) / @as(f64, @floatFromInt(M * N));
    log.info("q4k_gemm: max_abs={d:.5} close_frac={d:.4}", .{ max_abs, frac });
    if (frac < 0.999) return error.Q4kMismatch;

    // ---- bandwidth benchmark: affine-int4 kernel vs bf16 matmul, warm ----
    const ITERS: usize = 200;
    for (0..10) |_| runner.run(io, .{ xb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| runner.run(io, .{ xb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    const aff_ns: f64 = @floatFromInt(t0.untilNow(io, .awake).toNanoseconds());
    const aff_ms = aff_ns / 1e6 / @as(f64, @floatFromInt(ITERS));
    const aff_bytes: f64 = @as(f64, @floatFromInt(N * K)) * 0.625;
    log.info("affine-int4: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ aff_ms, aff_bytes / (aff_ms / 1e3) / 1e9 });

    const wf: Tensor = .init(.{ .n = N, .k = K }, .f16);
    var mexe = try platform.compileFn(allocator, io, mm16, .{ xs, wf }, .{});
    defer mexe.deinit();
    const Wdb = try allocator.alloc(f16, N * K);
    defer allocator.free(Wdb);
    for (Wdb, 0..) |*v, i| v.* = @floatCast(Wd[i]);
    var wbuf = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(wf.shape(), std.mem.sliceAsBytes(Wdb)));
    defer wbuf.deinit();
    var mrunner = try mexe.runner(allocator);
    defer mrunner.deinit(allocator);
    var ym: zml.Buffer = undefined;
    for (0..10) |_| mrunner.run(io, .{ xb, wbuf }, .{&ym}, .{ .wait = true });
    const t1 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| mrunner.run(io, .{ xb, wbuf }, .{&ym}, .{ .wait = true });
    const mm_ns: f64 = @floatFromInt(t1.untilNow(io, .awake).toNanoseconds());
    const mm_ms = mm_ns / 1e6 / @as(f64, @floatFromInt(ITERS));
    const mm_bytes: f64 = @as(f64, @floatFromInt(N * K)) * 2.0;
    log.info("f16 matmul (XLA): {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ mm_ms, mm_bytes / (mm_ms / 1e3) / 1e9 });
    log.info("affine speedup vs f16 XLA: {d:.2}x", .{mm_ms / aff_ms});
    log.info("AFFINE-INT4 TRITON GEMM ON GFX1151: PASS", .{});
}