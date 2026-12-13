//! Affine-int4 custom Triton kernels for quantized inference (sprint 11).
//! Wick declares packed weights (q in [0,15] + f16 scale/min per 32 along K);
//! these ZML Triton kernels dequant in-kernel (w = q*scale - min) and gemm.
//! Proven on gfx1151: examples/q4k_{gemm,gemv,moe}_probe (BENCH §16/18/19).
const std = @import("std");
const zml = @import("zml");
const tri = zml.kernel.triton;
const Tensor = @import("tensor.zig").Tensor;

/// Batched affine-int4 expert GEMM: y[E,M,N] = x[E,M,K] @ dequant(W)[E,K,N].
/// x f16 [E,M,K]; q i8 [E,N,K/2] (packed nibbles, low=even k); sc/mn f16
/// [E,N,K/32]. 3-D grid (M-tile, N-tile, expert); each expert weight read once.
/// M must be a multiple of 16, N of 64, K of 128. f16-throughout, f32 acc.
pub fn batched(comptime M: i64, comptime N: i64, comptime K: i64, comptime E: i64, x: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BM: i32 = 16, BN: i32 = 64, BK: i32 = 128, M: i32 = M, N: i32 = N, K: i32 = K, E: i32 = E };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affine_moe",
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
                const qv = b.reshape(codes, &.{ BN, BK }).to(.f16);
            const scv = b.load(sp);
            const mnv = b.load(mp);
                const qg = b.reshape(qv, &.{ BN, BKS, 32 });
                const sce = b.broadcastTo(b.expandDims(scv, 2), &.{ BN, BKS, 32 });
                const mne = b.broadcastTo(b.expandDims(mnv, 2), &.{ BN, BKS, 32 });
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
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .q_ptr = q.z, .s_ptr = sc.z, .m_ptr = mn.z },
        .{ .y = .init(.{ E, M, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @divExact(M, 16), @divExact(N, 64), E }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

pub fn batched5(comptime M: i64, comptime N: i64, comptime K: i64, comptime E: i64, x: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BM: i32 = 16, BN: i32 = 64, BK: i32 = 128, M: i32 = M, N: i32 = N, K: i32 = K, E: i32 = E };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affine5_moe",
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
            const BKS = @divExact(BK, 32);
            const pid_m = b.programId(.x); const pid_n = b.programId(.y); const pid_e = b.programId(.z);
            const xbase = a.x_ptr.addPtr(pid_e.mul(MM * KK));
            const qbase = a.q_ptr.addPtr(pid_e.mul(NN * KK));
            const sbase = a.s_ptr.addPtr(pid_e.mul(@divExact(NN * KK, 32)));
            const mbase = a.m_ptr.addPtr(pid_e.mul(@divExact(NN * KK, 32)));
            const ybase = a.y_ptr.addPtr(pid_e.mul(MM * NN));
            const offs_m = pid_m.mul(BM).add(b.arange(0, BM, .i32));
            const mask_m = offs_m.lt(cfg.M);
            const xmask = b.broadcastTo(b.expandDims(mask_m, 1), &.{ BM, BK });
            const ymask = b.broadcastTo(b.expandDims(mask_m, 1), &.{ BM, BN });
            const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
            const offs_k = b.arange(0, BK, .i32);
                        const offs_ks = b.arange(0, BKS, .i32);
            const am = b.broadcastTo(b.expandDims(offs_m, 1).mul(KK), &.{ BM, BK });
            const ak = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BM, BK });
            const a_ptrs0 = xbase.addPtr(am.add(ak));
            const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(KK), &.{ BN, BK });
            const bk = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BN, BK });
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
                const qv = b.load(bp).to(.f16);
            const scv = b.load(sp);
            const mnv = b.load(mp);
                const qg = b.reshape(qv, &.{ BN, BKS, 32 });
                const sce = b.broadcastTo(b.expandDims(scv, 2), &.{ BN, BKS, 32 });
                const mne = b.broadcastTo(b.expandDims(mnv, 2), &.{ BN, BKS, 32 });
                const w = b.reshape(qg.mul(sce).sub(mne), &.{ BN, BK });
                const nac = b.dot(av, b.trans(w, &.{ 1, 0 }), ac);
                loop.yield(.{
                    ap.addPtr(b.splat(BK, &.{ BM, BK })),
                    bp.addPtr(b.splat(BK, &.{ BN, BK })),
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
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .q_ptr = q.z, .s_ptr = sc.z, .m_ptr = mn.z },
        .{ .y = .init(.{ E, M, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @divExact(M, 16), @divExact(N, 64), E }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

/// Decode variant of `batched` (12.5, WICK_MOEINT): the E expert weights are
/// indexed IN-KERNEL via idx[E] i32 into the full packed table [ET,N,K/2] —
/// no gather dispatch, no f16 weight materialization (0.625 B/wt read once).
/// M may be 1 (BM=16 masked tile). y[E,M,N] f16 = x[E,M,K] @ dequant(W[idx[e]]).
pub fn batchedIdx(comptime M: i64, comptime N: i64, comptime K: i64, E: i64, x: Tensor, idx: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BM: i32 = 16, BN: i32 = 64, BK: i32 = 128, M: i32 = M, N: i32 = N, K: i32 = K };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affine_moe_idx",
            .inputs = &.{ "x_ptr", "idx_ptr", "q_ptr", "s_ptr", "m_ptr" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
            const a = try b.declareArgs(.{
                .x_ptr = .{ .ptr = .f16 }, .idx_ptr = .{ .ptr = .i32 }, .q_ptr = .{ .ptr = .i8 },
                .s_ptr = .{ .ptr = .f16 }, .m_ptr = .{ .ptr = .f16 },
                .y_ptr = .{ .ptr = .f16 },
            });
            const BM = cfg.BM; const BN = cfg.BN; const BK = cfg.BK;
            const MM = cfg.M; const NN = cfg.N; const KK = cfg.K;
            const BKP = @divExact(BK, 2); const BKS = @divExact(BK, 32);
            const pid_m = b.programId(.x); const pid_n = b.programId(.y); const pid_e = b.programId(.z);
            const eidx = b.load(a.idx_ptr.addPtr(pid_e));
            const xbase = a.x_ptr.addPtr(pid_e.mul(MM * KK));
            const qbase = a.q_ptr.addPtr(eidx.mul(@divExact(NN * KK, 2)));
            const sbase = a.s_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const mbase = a.m_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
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
                const qv = b.reshape(codes, &.{ BN, BK }).to(.f16);
                const scv = b.load(sp);
                const mnv = b.load(mp);
                const qg = b.reshape(qv, &.{ BN, BKS, 32 });
                const sce = b.broadcastTo(b.expandDims(scv, 2), &.{ BN, BKS, 32 });
                const mne = b.broadcastTo(b.expandDims(mnv, 2), &.{ BN, BKS, 32 });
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
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .idx_ptr = idx.z, .q_ptr = q.z, .s_ptr = sc.z, .m_ptr = mn.z },
        .{ .y = .init(.{ E, M, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @intCast(@divTrunc(M + 15, 16)), @intCast(@divExact(N, 64)), @intCast(E) }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

/// Decode variant of `batched5` (12.5): idx-indexed Q5_K byte codes [ET,N,K],
/// sc/mn f16 [ET,N,K/32]. Same contract as batchedIdx (M may be 1).
pub fn batched5Idx(comptime M: i64, comptime N: i64, comptime K: i64, E: i64, x: Tensor, idx: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BM: i32 = 16, BN: i32 = 64, BK: i32 = 128, M: i32 = M, N: i32 = N, K: i32 = K };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affine5_moe_idx",
            .inputs = &.{ "x_ptr", "idx_ptr", "q_ptr", "s_ptr", "m_ptr" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
            const a = try b.declareArgs(.{
                .x_ptr = .{ .ptr = .f16 }, .idx_ptr = .{ .ptr = .i32 }, .q_ptr = .{ .ptr = .i8 },
                .s_ptr = .{ .ptr = .f16 }, .m_ptr = .{ .ptr = .f16 },
                .y_ptr = .{ .ptr = .f16 },
            });
            const BM = cfg.BM; const BN = cfg.BN; const BK = cfg.BK;
            const MM = cfg.M; const NN = cfg.N; const KK = cfg.K;
            const BKS = @divExact(BK, 32);
            const pid_m = b.programId(.x); const pid_n = b.programId(.y); const pid_e = b.programId(.z);
            const eidx = b.load(a.idx_ptr.addPtr(pid_e));
            const xbase = a.x_ptr.addPtr(pid_e.mul(MM * KK));
            const qbase = a.q_ptr.addPtr(eidx.mul(NN * KK));
            const sbase = a.s_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const mbase = a.m_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const ybase = a.y_ptr.addPtr(pid_e.mul(MM * NN));
            const offs_m = pid_m.mul(BM).add(b.arange(0, BM, .i32));
            const mask_m = offs_m.lt(cfg.M);
            const xmask = b.broadcastTo(b.expandDims(mask_m, 1), &.{ BM, BK });
            const ymask = b.broadcastTo(b.expandDims(mask_m, 1), &.{ BM, BN });
            const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
            const offs_k = b.arange(0, BK, .i32);
            const offs_ks = b.arange(0, BKS, .i32);
            const am = b.broadcastTo(b.expandDims(offs_m, 1).mul(KK), &.{ BM, BK });
            const ak = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BM, BK });
            const a_ptrs0 = xbase.addPtr(am.add(ak));
            const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(KK), &.{ BN, BK });
            const bk = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BN, BK });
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
                const qv = b.load(bp).to(.f16);
                const scv = b.load(sp);
                const mnv = b.load(mp);
                const qg = b.reshape(qv, &.{ BN, BKS, 32 });
                const sce = b.broadcastTo(b.expandDims(scv, 2), &.{ BN, BKS, 32 });
                const mne = b.broadcastTo(b.expandDims(mnv, 2), &.{ BN, BKS, 32 });
                const w = b.reshape(qg.mul(sce).sub(mne), &.{ BN, BK });
                const nac = b.dot(av, b.trans(w, &.{ 1, 0 }), ac);
                loop.yield(.{
                    ap.addPtr(b.splat(BK, &.{ BM, BK })),
                    bp.addPtr(b.splat(BK, &.{ BN, BK })),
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
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .idx_ptr = idx.z, .q_ptr = q.z, .s_ptr = sc.z, .m_ptr = mn.z },
        .{ .y = .init(.{ E, M, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @intCast(@divTrunc(M + 15, 16)), @intCast(@divExact(N, 64)), @intCast(E) }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}
