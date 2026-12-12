//! 11.8 kernel R&D: integer-WMMA affine-int4 expert GEMM (inkspren PR#2 technique).
//! Activations Q8-quantized per group-of-32 (scale xd); Q4 nibbles unpacked to u8
//! with shift/and only; i8xi8->i32 dot per 32-group; affine min applied analytically
//! in the f32 accumulator via the activation group sum: y += xd*(sc*dot - mn*qsum).
//! No per-element float dequant. Compare GB/s vs affine-f16 kernel and XLA f16 bmm.
const std = @import("std");
const zml = @import("zml");
const tri = zml.kernel.triton;
const Tensor = zml.Tensor;

pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.q4k_moe_i8);

const E: i64 = 256;
const M: i64 = 16;
const N: i64 = 1024;
const K: i64 = 2048;

pub const I8Batched = struct {
    pub const Cfg = struct { BM: i32 = 16, BN: i32 = 64, M: i32 = M, N: i32 = N, K: i32 = K, E: i32 = E, correct: bool = true };
    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "q4k_moe_i8",
        .inputs = &.{ "xq_ptr", "xd_ptr", "xs_ptr", "q_ptr", "s_ptr", "m_ptr" },
        .outputs = &.{"y"},
        .run = run,
    });
    fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
        const a = try b.declareArgs(.{
            .xq_ptr = .{ .ptr = .i8 }, .xd_ptr = .{ .ptr = .f32 }, .xs_ptr = .{ .ptr = .i32 },
            .q_ptr = .{ .ptr = .i8 }, .s_ptr = .{ .ptr = .f16 }, .m_ptr = .{ .ptr = .f16 },
            .y_ptr = .{ .ptr = .f16 },
        });
        const BM = cfg.BM; const BN = cfg.BN;
        const MM = cfg.M; const NN = cfg.N; const KK = cfg.K;
        const pid_m = b.programId(.x); const pid_n = b.programId(.y); const pid_e = b.programId(.z);
        const xqbase = a.xq_ptr.addPtr(pid_e.mul(MM * KK));
        const xdbase = a.xd_ptr.addPtr(pid_e.mul(@divExact(MM * KK, 32)));
        const xsbase = a.xs_ptr.addPtr(pid_e.mul(@divExact(MM * KK, 32)));
        const qbase = a.q_ptr.addPtr(pid_e.mul(@divExact(NN * KK, 2)));
        const sbase = a.s_ptr.addPtr(pid_e.mul(@divExact(NN * KK, 32)));
        const mbase = a.m_ptr.addPtr(pid_e.mul(@divExact(NN * KK, 32)));
        const ybase = a.y_ptr.addPtr(pid_e.mul(MM * NN));
        const offs_m = pid_m.mul(BM).add(b.arange(0, BM, .i32));
        const mask_m = offs_m.lt(cfg.M);
        const xmask = b.broadcastTo(b.expandDims(mask_m, 1), &.{ BM, 32 });
        const ymask = b.broadcastTo(b.expandDims(mask_m, 1), &.{ BM, BN });
        const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
        const xq0 = xqbase.addPtr(b.broadcastTo(b.expandDims(offs_m, 1).mul(KK), &.{ BM, 32 }).add(b.broadcastTo(b.expandDims(b.arange(0, 32, .i32), 0), &.{ BM, 32 })));
        const xd0 = xdbase.addPtr(offs_m.mul(@divExact(KK, 32)));
        const xs0 = xsbase.addPtr(offs_m.mul(@divExact(KK, 32)));
        const q0 = qbase.addPtr(b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 2)), &.{ BN, 16 }).add(b.broadcastTo(b.expandDims(b.arange(0, 16, .i32), 0), &.{ BN, 16 })));
        const s0 = sbase.addPtr(offs_n.mul(@divExact(KK, 32)));
        const m0 = mbase.addPtr(offs_n.mul(@divExact(KK, 32)));
        const acc0 = b.zeros(&.{ BM, BN }, .f32);
        // BK=128 tile = 4 groups of 32, unrolled for ILP; 16 loop iterations.
        var loop = b.openFor(0, @divExact(KK, 128), 1, .{ xq0, xd0, xs0, q0, s0, m0, acc0 });
        {
            const xp = loop.carried[0]; const dp = loop.carried[1]; const wp = loop.carried[3];
            const xsp = loop.carried[2];
            const sp = loop.carried[4]; const mp = loop.carried[5]; const ac0 = loop.carried[6];
            var ac = ac0;
            inline for (0..4) |g| {
                const go: i32 = @intCast(g);
                const xv = b.loadOpts(xp.addPtr(b.splat(go * 32, &.{ BM, 32 })), .{ .mask = xmask, .other = b.zeros(&.{ BM, 32 }, .i8) });
                const qp = b.load(wp.addPtr(b.splat(go * 16, &.{ BN, 16 }))).to(.i32).bitAnd(0xff);
                const wv = b.reshape(b.join(qp.bitAnd(15), b.shrui(qp, b.splat(4, &.{ BN, 16 }))), &.{ BN, 32 }).to(.i8);
                const dots = b.dot(xv, b.trans(wv, &.{ 1, 0 }), b.zeros(&.{ BM, BN }, .i32));
                if (cfg.correct) {
                    const dv = b.loadOpts(dp.addPtr(b.splat(go, &.{BM})), .{ .mask = mask_m, .other = b.zeros(&.{BM}, .f32) });
                    const scv = b.load(sp.addPtr(b.splat(go, &.{BN}))).to(.f32);
                    const mnv = b.load(mp.addPtr(b.splat(go, &.{BN}))).to(.f32);
                    const qsum = b.loadOpts(xsp.addPtr(b.splat(go, &.{BM})), .{ .mask = mask_m, .other = b.zeros(&.{BM}, .i32) }).to(.f32);
                    const sce = b.broadcastTo(b.expandDims(scv, 0), &.{ BM, BN });
                    const mne = b.broadcastTo(b.expandDims(mnv, 0), &.{ BM, BN });
                    const xse = b.broadcastTo(b.expandDims(qsum, 1), &.{ BM, BN });
                    const dve = b.broadcastTo(b.expandDims(dv, 1), &.{ BM, BN });
                    ac = ac.add(dve.mul(sce.mul(dots.to(.f32)).sub(mne.mul(xse))));
                } else {
                    ac = ac.add(dots.to(.f32));
                }
            }
            loop.yield(.{
                xp.addPtr(b.splat(128, &.{ BM, 32 })),
                dp.addPtr(b.splat(4, &.{BM})),
                xsp.addPtr(b.splat(4, &.{BM})),
                wp.addPtr(b.splat(64, &.{ BN, 16 })),
                sp.addPtr(b.splat(4, &.{BN})),
                mp.addPtr(b.splat(4, &.{BN})),
                ac,
            });
        }
        const accf = loop.results[6];
        const ym = b.broadcastTo(b.expandDims(offs_m, 1).mul(NN), &.{ BM, BN });
        const yn = b.broadcastTo(b.expandDims(offs_n, 0), &.{ BM, BN });
        b.storeOpts(ybase.addPtr(ym.add(yn)), accf.to(.f16), .{ .mask = ymask });
    }
};

fn forwardI8(xq: Tensor, xd: Tensor, xs: Tensor, q: Tensor, s: Tensor, m: Tensor) Tensor {
    return I8Batched.Kernel.call(
        .{ .xq_ptr = xq, .xd_ptr = xd, .xs_ptr = xs, .q_ptr = q, .s_ptr = s, .m_ptr = m },
        .{ .y = .init(.{ E, M, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @divExact(M, 16), @divExact(N, 64), E }, .num_warps = 4, .num_stages = 3 },
    ).y;
}

fn forwardI8NoCorr(xq: Tensor, xd: Tensor, xs: Tensor, q: Tensor, s: Tensor, m: Tensor) Tensor {
    return I8Batched.Kernel.call(
        .{ .xq_ptr = xq, .xd_ptr = xd, .xs_ptr = xs, .q_ptr = q, .s_ptr = s, .m_ptr = m },
        .{ .y = .init(.{ E, M, N }, .f16) },
        .{ .cfg = .{ .correct = false }, .grid = .{ @divExact(M, 16), @divExact(N, 64), E }, .num_warps = 4, .num_stages = 3 },
    ).y;
}

pub const AffBatched = struct {
    pub const Cfg = struct { BM: i32 = 16, BN: i32 = 64, BK: i32 = 128, M: i32 = M, N: i32 = N, K: i32 = K, E: i32 = E };
    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "q4k_moe_aff",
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
            const wq = b.reshape(codes, &.{ BN, BK }).to(.f16);
            const sc = b.load(sp);
            const mn = b.load(mp);
            const qg = b.reshape(wq, &.{ BN, BKS, 32 });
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

fn forwardAff(x: Tensor, q: Tensor, s: Tensor, m: Tensor) Tensor {
    return AffBatched.Kernel.call(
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
    // Q8 activation quantization per group-of-32 along K.
    const xq = try allocator.alloc(i8, E * M * K);
    defer allocator.free(xq);
    const xd = try allocator.alloc(f32, E * M * K / 32);
    defer allocator.free(xd);
    const xsums = try allocator.alloc(i32, E * M * K / 32);
    defer allocator.free(xsums);
    const xdq = try allocator.alloc(f32, E * M * K);
    defer allocator.free(xdq);
    for (0..E * M) |r| {
        for (0..K / 32) |kb| {
            const base = r * K + kb * 32;
            var ma: f32 = 0;
            for (0..32) |j| ma = @max(ma, @abs(@as(f32, @floatCast(x[base + j]))));
            const d: f32 = if (ma > 0) ma / 127.0 else 0;
            xd[r * (K / 32) + kb] = d;
            var sm: i32 = 0;
            for (0..32) |j| {
                const qf = if (d > 0) @round(@as(f32, @floatCast(x[base + j])) / d) else 0;
                const qi: i8 = @intFromFloat(std.math.clamp(qf, -127, 127));
                xq[base + j] = qi;
                sm += qi;
                xdq[base + j] = @as(f32, @floatFromInt(qi)) * d;
            }
            xsums[r * (K / 32) + kb] = sm;
        }
    }
    // References for expert 0: vs Q8-dequant x (kernel correctness) and true x (Q8 noise).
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
    const xqs: Tensor = .init(.{ E, M, K }, .i8);
    const xds: Tensor = .init(.{ E, M, K / 32 }, .f32);
    const xss: Tensor = .init(.{ E, M, K / 32 }, .i32);
    const xs: Tensor = .init(.{ E, M, K }, .f16);
    const qs: Tensor = .init(.{ E, N, K / 2 }, .i8);
    const ss: Tensor = .init(.{ E, N, K / 32 }, .f16);
    const ms: Tensor = .init(.{ E, N, K / 32 }, .f16);
    var exe = try platform.compileFn(allocator, io, forwardI8, .{ xqs, xds, xss, qs, ss, ms }, .{});
    defer exe.deinit();
    var aexe = try platform.compileFn(allocator, io, forwardAff, .{ xs, qs, ss, ms }, .{});
    defer aexe.deinit();
    var xqb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xqs.shape(), std.mem.sliceAsBytes(xq)));
    defer xqb.deinit();
    var xdb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xds.shape(), std.mem.sliceAsBytes(xd)));
    defer xdb.deinit();
    var xsb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xss.shape(), std.mem.sliceAsBytes(xsums)));
    defer xsb.deinit();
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
    runner.run(io, .{ xqb, xdb, xsb, qb, sb, mb }, .{&yb}, .{ .wait = true });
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
    log.info("i8 kernel vs Q8-dequant ref (expert0): max_abs={d:.5} close_frac={d:.4}", .{ max_abs, frac });
    log.info("rel_RMS vs Q8 ref: {d:.6}   vs true f32 ref (Q8 noise): {d:.6}", .{ @sqrt(se_q8 / ref_pow), @sqrt(se_true / ref_pow) });
    if (frac < 0.999) return error.I8Mismatch;
    yb.deinit();
    const ITERS: usize = 100;
    for (0..10) |_| runner.run(io, .{ xqb, xdb, xsb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| runner.run(io, .{ xqb, xdb, xsb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    const i8_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    const aff_bytes: f64 = @as(f64, @floatFromInt(E * N * K)) * 0.625;
    log.info("i8 batched: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ i8_ms, aff_bytes / (i8_ms / 1e3) / 1e9 });
    // Diagnostic: same packed per-group structure, NO affine correction.
    var nexe = try platform.compileFn(allocator, io, forwardI8NoCorr, .{ xqs, xds, xss, qs, ss, ms }, .{});
    defer nexe.deinit();
    var nrunner = try nexe.runner(allocator);
    defer nrunner.deinit(allocator);
    for (0..10) |_| nrunner.run(io, .{ xqb, xdb, xsb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    const tn = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| nrunner.run(io, .{ xqb, xdb, xsb, qb, sb, mb }, .{&yb}, .{ .wait = true });
    const nc_ms = @as(f64, @floatFromInt(tn.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    log.info("i8 per-group NO-correction: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ nc_ms, aff_bytes / (nc_ms / 1e3) / 1e9 });
    var arunner = try aexe.runner(allocator);
    defer arunner.deinit(allocator);
    var ya: zml.Buffer = undefined;
    for (0..10) |_| arunner.run(io, .{ xb, qb, sb, mb }, .{&ya}, .{ .wait = true });
    const t1 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| arunner.run(io, .{ xb, qb, sb, mb }, .{&ya}, .{ .wait = true });
    const aff_ms = @as(f64, @floatFromInt(t1.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    log.info("affine f16 batched: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ aff_ms, aff_bytes / (aff_ms / 1e3) / 1e9 });
    ya.deinit();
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
    const t2 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| mrunner.run(io, .{ xb, wbuf }, .{&ym}, .{ .wait = true });
    const mm_ms = @as(f64, @floatFromInt(t2.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    const mm_bytes: f64 = @as(f64, @floatFromInt(E * N * K)) * 2.0;
    log.info("f16 bmm (XLA): {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ mm_ms, mm_bytes / (mm_ms / 1e3) / 1e9 });
    log.info("i8 vs affine-f16: {d:.2}x   i8 vs XLA f16 bmm: {d:.2}x", .{ aff_ms / i8_ms, mm_ms / i8_ms });
    log.info("INTEGER-WMMA AFFINE-INT4 BATCHED EXPERT GEMM ON GFX1151: PASS", .{});
}
