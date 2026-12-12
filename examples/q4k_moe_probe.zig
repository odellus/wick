//! 11.5 kernel: batched affine-int4 expert GEMM (grouped MoE gate_up shape).
//! y[E,M,N] = x[E,M,K] @ dequant(W)[E,K,N], W packed affine-int4 per expert.
//! 3-D grid (M-tile, N-tile, expert): each expert weight read once, thousands
//! of CTAs for occupancy. Mirrors MoE.grouped gate_up bmm (E experts, M=cap,
//! N=2I, K=H). Host quantizes random W, f32 reference (expert 0), times vs f16 bmm.
const std = @import("std");
const zml = @import("zml");
const tri = zml.kernel.triton;
const Tensor = zml.Tensor;

pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.q4k_moe);

const E: i64 = 256;
const M: i64 = 16;
const N: i64 = 1024;
const K: i64 = 2048;

pub const Batched = struct {
    pub const Cfg = struct { BM: i32 = 16, BN: i32 = 64, BK: i32 = 128, M: i32 = M, N: i32 = N, K: i32 = K, E: i32 = E };
    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "q4k_moe",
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
        const MM = cfg.M; const NN = cfg.N; const KK = cfg.K;
        const BKP = @divExact(BK, 2); const BKS = @divExact(BK, 32);
        const pid_m = b.programId(.x); const pid_n = b.programId(.y); const pid_e = b.programId(.z);
        const xbase = a.x_ptr.addPtr(pid_e.mul(MM * KK));
        const qbase = a.q_ptr.addPtr(pid_e.mul(@divExact(NN * KK, 2)));
        const sbase = a.s_ptr.addPtr(pid_e.mul(@divExact(NN * KK, 32)));
        const mbase = a.m_ptr.addPtr(pid_e.mul(@divExact(NN * KK, 32)));
        const ybase = a.y_ptr.addPtr(pid_e.mul(MM * NN));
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
        const a_ptrs0 = xbase.addPtr(am.add(ak));
        const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 2)), &.{ BN, BKP });
        const bk = b.broadcastTo(b.expandDims(offs_kp, 0), &.{ BN, BKP });
        const b_ptrs0 = qbase.addPtr(bn.add(bk));
        const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 32)), &.{ BN, BKS });
        const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
        const s_ptrs0 = sbase.addPtr(sn.add(sk));
        const m_ptrs0 = mbase.addPtr(sn.add(sk));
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
        b.storeOpts(ybase.addPtr(ym.add(yn)), accf.to(.f16), .{ .mask = ymask });
    }
};

fn forward(x: Tensor, q: Tensor, s: Tensor, m: Tensor) Tensor {
    return Batched.Kernel.call(
        .{ .x_ptr = x, .q_ptr = q, .s_ptr = s, .m_ptr = m },
        .{ .y = .init(.{ E, M, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @divExact(M, 16), @divExact(N, 64), E }, .num_warps = 4, .num_stages = 3 },
    ).y;
}

fn mm(a: Tensor, w: Tensor) Tensor {
    return a.dotGeneral(w, &.{.{ 2, 1 }}, &.{.{ 0, 0 }});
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
    // f32 reference for expert 0 only (correctness), y0[m,n] = sum_k x0[m,k]*Wd0[n,k]
    const ref = try allocator.alloc(f32, M * N);
    defer allocator.free(ref);
    for (0..M) |i| for (0..N) |n| {
        var acc: f32 = 0;
        for (0..K) |k| acc += @as(f32, @floatCast(x[i * K + k])) * Wd[n * K + k];
        ref[i * N + n] = acc;
    };
    const xs: Tensor = .init(.{ E, M, K }, .f16);
    const qs: Tensor = .init(.{ E, N, K / 2 }, .i8);
    const ss: Tensor = .init(.{ E, N, K / 32 }, .f16);
    const ms: Tensor = .init(.{ E, N, K / 32 }, .f16);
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
    const yitems = ys.constItems(f16);
    for (0..M * N) |i| {
        const d = @abs(@as(f32, @floatCast(yitems[i])) - ref[i]);
        max_abs = @max(max_abs, d);
        if (d <= 0.02 or d <= 0.02 * @abs(ref[i])) close += 1;
    }
    const frac = @as(f64, @floatFromInt(close)) / @as(f64, @floatFromInt(M * N));
    log.info("q4k_moe (expert0): max_abs={d:.5} close_frac={d:.4}", .{ max_abs, frac });
    if (frac < 0.999) return error.MoeMismatch;
    const ITERS: usize = 100;
    for (0..10) |_| runner.run(io, .{ xb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| runner.run(io, .{ xb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    const aff_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    const aff_bytes: f64 = @as(f64, @floatFromInt(E * N * K)) * 0.625;
    log.info("affine batched: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ aff_ms, aff_bytes / (aff_ms / 1e3) / 1e9 });
    // f16 bmm baseline: x[E,M,K] @ Wt[E,K,N]
    const wf: Tensor = .init(.{ E, K, N }, .f16);
    var mexe = try platform.compileFn(allocator, io, mm, .{ xs, wf }, .{});
    defer mexe.deinit();
    const Wdb = try allocator.alloc(f16, E * K * N);
    defer allocator.free(Wdb);
    for (0..E) |e| for (0..K) |k| for (0..N) |n| {
        Wdb[(e * K + k) * N + n] = @floatCast(Wd[(e * N + n) * K + k]);
    };
    var wbuf = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(wf.shape(), std.mem.sliceAsBytes(Wdb)));
    defer wbuf.deinit();
    var mrunner = try mexe.runner(allocator);
    defer mrunner.deinit(allocator);
    var ym: zml.Buffer = undefined;
    for (0..10) |_| mrunner.run(io, .{ xb, wbuf }, .{&ym}, .{ .wait = true });
    const t1 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| mrunner.run(io, .{ xb, wbuf }, .{&ym}, .{ .wait = true });
    const mm_ms = @as(f64, @floatFromInt(t1.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    const mm_bytes: f64 = @as(f64, @floatFromInt(E * N * K)) * 2.0;
    log.info("f16 bmm (XLA): {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ mm_ms, mm_bytes / (mm_ms / 1e3) / 1e9 });
    log.info("affine batched speedup vs f16 bmm: {d:.2}x", .{mm_ms / aff_ms});
    log.info("AFFINE-INT4 BATCHED EXPERT GEMM ON GFX1151: PASS", .{});
}