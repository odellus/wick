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
        const Cfg = struct { BM: i32 = 32, BN: i32 = 64, BK: i32 = 128, M: i32 = M, N: i32 = N, K: i32 = K, E: i32 = E };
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
        .{ .cfg = .{}, .grid = .{ @divTrunc(M + 31, 32), @divExact(N, 64), E }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

/// Grouped-MoE dispatch (12.6): exclusive per-expert starts from the sorted
/// assignment ids. starts[e] = #{a : se[a] < e}; se sorted => this equals the
/// exclusive prefix sum of per-expert counts. One scan kernel (grid E, chunked
/// compare+popcount-style reduce) replaces the onehot[A,E] compare + sumAxis +
/// triangular[E,E] bmm chain (~6 dispatches, ~2MB intermediates at A=2048).
/// Exact integer math — bit-identical to the f32 onehot path (A < 2^24).
/// se i32 [A] sorted; n i32 [1] = A (runtime loop bound); out i32 [E].
pub fn expertStarts(E: i64, se: Tensor, n: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BA: i32 = 1024 };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "moe_expert_starts",
            .inputs = &.{ "se_ptr", "n_ptr" },
            .outputs = &.{"starts"},
            .run = run,
        });
        fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
            const a = try b.declareArgs(.{
                .se_ptr = .{ .ptr = .i32 }, .n_ptr = .{ .ptr = .i32 },
                .starts_ptr = .{ .ptr = .i32 },
            });
            const BA = cfg.BA;
            const pid_e = b.programId(.x);
            const na = b.load(a.n_ptr);
            const offs0 = b.arange(0, BA, .i32);
            const acc0 = b.zeros(&.{1}, .i32);
            var loop = b.openFor(0, na, BA, .{ offs0, acc0 });
            {
                const ov = loop.carried[0]; const ac = loop.carried[1];
                const sv = b.loadOpts(a.se_ptr.addPtr(ov), .{ .mask = ov.lt(na), .other = b.splat(2147483647, &.{BA}) });
                const cnt = b.sumOpts(b.reshape(sv.lt(pid_e).to(.i32), &.{ 1, BA }), .{ .axis = 1 });
                loop.yield(.{ ov.add(BA), ac.add(cnt) });
            }
            const out_off = b.arange(0, 1, .i32).add(pid_e);
            b.store(a.starts_ptr.addPtr(out_off), loop.results[1]);
        }
    };
    const y = S.Kernel.call(
        .{ .se_ptr = se.z, .n_ptr = n.z },
        .{ .starts = .init(.{E}, .i32) },
        .{ .cfg = .{}, .grid = .{ @intCast(E), 1, 1 }, .num_warps = 4, .num_stages = 2 },
    ).starts;
    return Tensor.fromZml(y);
}

/// Decode MoE GEMV (12.5): row-per-CTA, NO MFMA — the BENCH §18 shape
/// (2.19x vs tiled at M=1), idx-indexed into the full expert table.
/// y[E,N] f16 = dequant(W[idx[e]])[N,K] @ x[e,K]. BN16/BK512/w4/s3.
pub fn gemvIdx(comptime N: i64, comptime K: i64, E: i64, x: Tensor, idx: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BN: i32 = 16, BK: i32 = 512, N: i32 = N, K: i32 = K };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affine_moe_gemv",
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
            const BN = cfg.BN; const BK = cfg.BK; const NN = cfg.N; const KK = cfg.K;
            const BKP = @divExact(BK, 2); const BKS = @divExact(BK, 32);
            const pid_n = b.programId(.x); const pid_e = b.programId(.y);
            const eidx = b.load(a.idx_ptr.addPtr(pid_e));
            const xbase = a.x_ptr.addPtr(pid_e.mul(KK));
            const qbase = a.q_ptr.addPtr(eidx.mul(@divExact(NN * KK, 2)));
            const sbase = a.s_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const mbase = a.m_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const ybase = a.y_ptr.addPtr(pid_e.mul(NN));
            const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
            const offs_k = b.arange(0, BK, .i32);
            const offs_kp = b.arange(0, BKP, .i32);
            const offs_ks = b.arange(0, BKS, .i32);
            const x_ptrs0 = xbase.addPtr(offs_k);
            const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 2)), &.{ BN, BKP });
            const bk = b.broadcastTo(b.expandDims(offs_kp, 0), &.{ BN, BKP });
            const q_ptrs0 = qbase.addPtr(bn.add(bk));
            const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 32)), &.{ BN, BKS });
            const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
            const s_ptrs0 = sbase.addPtr(sn.add(sk));
            const m_ptrs0 = mbase.addPtr(sn.add(sk));
            const acc0 = b.zeros(&.{BN}, .f32);
            var loop = b.openFor(0, @divExact(KK, BK), 1, .{ x_ptrs0, q_ptrs0, s_ptrs0, m_ptrs0, acc0 });
            {
                const xp = loop.carried[0]; const qp = loop.carried[1];
                const sp = loop.carried[2]; const mp = loop.carried[3]; const ac = loop.carried[4];
                const xv = b.load(xp);
                const qbyte = b.load(qp).to(.i32).bitAnd(0xff);
                const codes = b.join(qbyte.bitAnd(15), qbyte.div(16));
                const qv = b.reshape(codes, &.{ BN, BK }).to(.f16);
                const scv = b.load(sp);
                const mnv = b.load(mp);
                const qg = b.reshape(qv, &.{ BN, BKS, 32 });
                const sce = b.broadcastTo(b.expandDims(scv, 2), &.{ BN, BKS, 32 });
                const mne = b.broadcastTo(b.expandDims(mnv, 2), &.{ BN, BKS, 32 });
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
            b.store(ybase.addPtr(offs_n), accf.to(.f16));
        }
    };
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .idx_ptr = idx.z, .q_ptr = q.z, .s_ptr = sc.z, .m_ptr = mn.z },
        .{ .y = .init(.{ E, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @intCast(@divExact(N, 16)), @intCast(E), 1 }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

/// Decode MoE GEMV for Q5_K byte codes (12.5): gemvIdx with 1 B/code.
/// y[E,N] f16 = (q[idx[e]]*sc - mn)[N,K] @ x[e,K].
pub fn gemv5Idx(comptime N: i64, comptime K: i64, E: i64, x: Tensor, idx: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BN: i32 = 16, BK: i32 = 512, N: i32 = N, K: i32 = K };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affine5_moe_gemv",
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
            const BN = cfg.BN; const BK = cfg.BK; const NN = cfg.N; const KK = cfg.K;
            const BKS = @divExact(BK, 32);
            const pid_n = b.programId(.x); const pid_e = b.programId(.y);
            const eidx = b.load(a.idx_ptr.addPtr(pid_e));
            const xbase = a.x_ptr.addPtr(pid_e.mul(KK));
            const qbase = a.q_ptr.addPtr(eidx.mul(NN * KK));
            const sbase = a.s_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const mbase = a.m_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const ybase = a.y_ptr.addPtr(pid_e.mul(NN));
            const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
            const offs_k = b.arange(0, BK, .i32);
            const offs_ks = b.arange(0, BKS, .i32);
            const x_ptrs0 = xbase.addPtr(offs_k);
            const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(KK), &.{ BN, BK });
            const bk = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BN, BK });
            const q_ptrs0 = qbase.addPtr(bn.add(bk));
            const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 32)), &.{ BN, BKS });
            const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
            const s_ptrs0 = sbase.addPtr(sn.add(sk));
            const m_ptrs0 = mbase.addPtr(sn.add(sk));
            const acc0 = b.zeros(&.{BN}, .f32);
            var loop = b.openFor(0, @divExact(KK, BK), 1, .{ x_ptrs0, q_ptrs0, s_ptrs0, m_ptrs0, acc0 });
            {
                const xp = loop.carried[0]; const qp = loop.carried[1];
                const sp = loop.carried[2]; const mp = loop.carried[3]; const ac = loop.carried[4];
                const xv = b.load(xp);
                const qv = b.load(qp).to(.f16);
                const scv = b.load(sp);
                const mnv = b.load(mp);
                const qg = b.reshape(qv, &.{ BN, BKS, 32 });
                const sce = b.broadcastTo(b.expandDims(scv, 2), &.{ BN, BKS, 32 });
                const mne = b.broadcastTo(b.expandDims(mnv, 2), &.{ BN, BKS, 32 });
                const w = b.reshape(qg.mul(sce).sub(mne), &.{ BN, BK });
                const xb = b.broadcastTo(b.expandDims(xv, 0), &.{ BN, BK });
                const part = b.sumOpts(w.mul(xb).to(.f32), .{ .axis = 1 });
                loop.yield(.{
                    xp.addPtr(b.splat(BK, &.{BK})),
                    qp.addPtr(b.splat(BK, &.{ BN, BK })),
                    sp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    mp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    ac.add(part),
                });
            }
            const accf = loop.results[4];
            b.store(ybase.addPtr(offs_n), accf.to(.f16));
        }
    };
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .idx_ptr = idx.z, .q_ptr = q.z, .s_ptr = sc.z, .m_ptr = mn.z },
        .{ .y = .init(.{ E, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @intCast(@divExact(N, 16)), @intCast(E), 1 }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

/// 13.6c: symmetric byte-code expert GEMM (IQ4_XS grid codes, w = q*sc,
/// no min). batched5 minus the min operand. q i8 [E,N,K] SIGNED codes;
/// sc f16 [E,N,K/32]. M padded to 32, N of 64, K of 128. f32 acc.
pub fn batchedSym(comptime M: i64, comptime N: i64, comptime K: i64, comptime E: i64, x: Tensor, q: Tensor, sc: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BM: i32 = 32, BN: i32 = 64, BK: i32 = 128, M: i32 = M, N: i32 = N, K: i32 = K, E: i32 = E };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affinesym_moe",
            .inputs = &.{ "x_ptr", "q_ptr", "s_ptr" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
            const a = try b.declareArgs(.{
                .x_ptr = .{ .ptr = .f16 }, .q_ptr = .{ .ptr = .i8 },
                .s_ptr = .{ .ptr = .f16 },
                .y_ptr = .{ .ptr = .f16 },
            });
            const BM = cfg.BM; const BN = cfg.BN; const BK = cfg.BK;
            const MM = cfg.M; const NN = cfg.N; const KK = cfg.K;
            const BKS = @divExact(BK, 32);
            const pid_m = b.programId(.x); const pid_n = b.programId(.y); const pid_e = b.programId(.z);
            const xbase = a.x_ptr.addPtr(pid_e.mul(MM * KK));
            const qbase = a.q_ptr.addPtr(pid_e.mul(NN * KK));
            const sbase = a.s_ptr.addPtr(pid_e.mul(@divExact(NN * KK, 32)));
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
            const acc0 = b.zeros(&.{ BM, BN }, .f32);
            var loop = b.openFor(0, @divExact(KK, BK), 1, .{ a_ptrs0, b_ptrs0, s_ptrs0, acc0 });
            {
                const ap = loop.carried[0]; const bp = loop.carried[1];
                const sp = loop.carried[2]; const ac = loop.carried[3];
                const av = b.loadOpts(ap, .{ .mask = xmask, .other = b.zeros(&.{ BM, BK }, .f16) });
                const qv = b.load(bp).to(.f16);
                const scv = b.load(sp);
                const qg = b.reshape(qv, &.{ BN, BKS, 32 });
                const sce = b.broadcastTo(b.expandDims(scv, 2), &.{ BN, BKS, 32 });
                const w = b.reshape(qg.mul(sce), &.{ BN, BK });
                const nac = b.dot(av, b.trans(w, &.{ 1, 0 }), ac);
                loop.yield(.{
                    ap.addPtr(b.splat(BK, &.{ BM, BK })),
                    bp.addPtr(b.splat(BK, &.{ BN, BK })),
                    sp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    nac,
                });
            }
            const accf = loop.results[3];
            const ym = b.broadcastTo(b.expandDims(offs_m, 1).mul(NN), &.{ BM, BN });
            const yn = b.broadcastTo(b.expandDims(offs_n, 0), &.{ BM, BN });
            b.storeOpts(ybase.addPtr(ym.add(yn)), accf.to(.f16), .{ .mask = ymask });
        }
    };
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .q_ptr = q.z, .s_ptr = sc.z },
        .{ .y = .init(.{ E, M, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @divTrunc(M + 31, 32), @divExact(N, 64), E }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

/// 13.6c: decode MoE GEMV for IQ4_XS symmetric signed-byte codes.
/// y[E,N] f16 = (q[idx[e]]*sc)[N,K] @ x[e,K]. gemv5Idx minus the min.
pub fn gemvSymIdx(comptime N: i64, comptime K: i64, E: i64, x: Tensor, idx: Tensor, q: Tensor, sc: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BN: i32 = 16, BK: i32 = 512, N: i32 = N, K: i32 = K };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affinesym_moe_gemv",
            .inputs = &.{ "x_ptr", "idx_ptr", "q_ptr", "s_ptr" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
            const a = try b.declareArgs(.{
                .x_ptr = .{ .ptr = .f16 }, .idx_ptr = .{ .ptr = .i32 }, .q_ptr = .{ .ptr = .i8 },
                .s_ptr = .{ .ptr = .f16 },
                .y_ptr = .{ .ptr = .f16 },
            });
            const BN = cfg.BN; const BK = cfg.BK; const NN = cfg.N; const KK = cfg.K;
            const BKS = @divExact(BK, 32);
            const pid_n = b.programId(.x); const pid_e = b.programId(.y);
            const eidx = b.load(a.idx_ptr.addPtr(pid_e));
            const xbase = a.x_ptr.addPtr(pid_e.mul(KK));
            const qbase = a.q_ptr.addPtr(eidx.mul(NN * KK));
            const sbase = a.s_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const ybase = a.y_ptr.addPtr(pid_e.mul(NN));
            const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
            const offs_k = b.arange(0, BK, .i32);
            const offs_ks = b.arange(0, BKS, .i32);
            const x_ptrs0 = xbase.addPtr(offs_k);
            const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(KK), &.{ BN, BK });
            const bk = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BN, BK });
            const q_ptrs0 = qbase.addPtr(bn.add(bk));
            const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 32)), &.{ BN, BKS });
            const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
            const s_ptrs0 = sbase.addPtr(sn.add(sk));
            const acc0 = b.zeros(&.{BN}, .f32);
            var loop = b.openFor(0, @divExact(KK, BK), 1, .{ x_ptrs0, q_ptrs0, s_ptrs0, acc0 });
            {
                const xp = loop.carried[0]; const qp = loop.carried[1];
                const sp = loop.carried[2]; const ac = loop.carried[3];
                const xv = b.load(xp);
                const qv = b.load(qp).to(.f16);
                const scv = b.load(sp);
                const qg = b.reshape(qv, &.{ BN, BKS, 32 });
                const sce = b.broadcastTo(b.expandDims(scv, 2), &.{ BN, BKS, 32 });
                const w = b.reshape(qg.mul(sce), &.{ BN, BK });
                const xb = b.broadcastTo(b.expandDims(xv, 0), &.{ BN, BK });
                const part = b.sumOpts(w.mul(xb).to(.f32), .{ .axis = 1 });
                loop.yield(.{
                    xp.addPtr(b.splat(BK, &.{BK})),
                    qp.addPtr(b.splat(BK, &.{ BN, BK })),
                    sp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    ac.add(part),
                });
            }
            const accf = loop.results[3];
            b.store(ybase.addPtr(offs_n), accf.to(.f16));
        }
    };
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .idx_ptr = idx.z, .q_ptr = q.z, .s_ptr = sc.z },
        .{ .y = .init(.{ E, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @intCast(@divExact(N, 16)), @intCast(E), 1 }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

/// 13.6d: Q6_K symmetric expert GEMM, group-16 scales kept SOURCE-EXACT
/// (Astra reply_12 §5): q i8 [E,N,K] signed codes (-32..31), sc8 i8
/// [E,N,K/16] signed subgroup scales, d f16 [E,N,K/256] superblock scale.
/// w = q * (d*sc8) with the product formed in-kernel (f16 mul of two exact
/// f16 values = correctly-rounded, same as folding at load). BK=256 so each
/// K tile spans exactly one superblock scale per row. f32 acc.
pub fn batchedSym6(comptime M: i64, comptime N: i64, comptime K: i64, comptime E: i64, x: Tensor, q: Tensor, sc8: Tensor, d: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BM: i32 = 32, BN: i32 = 64, BK: i32 = 256, M: i32 = M, N: i32 = N, K: i32 = K, E: i32 = E };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affinesym6_moe",
            .inputs = &.{ "x_ptr", "q_ptr", "s_ptr", "d_ptr" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
            const a = try b.declareArgs(.{
                .x_ptr = .{ .ptr = .f16 }, .q_ptr = .{ .ptr = .i8 },
                .s_ptr = .{ .ptr = .i8 }, .d_ptr = .{ .ptr = .f16 },
                .y_ptr = .{ .ptr = .f16 },
            });
            const BM = cfg.BM; const BN = cfg.BN; const BK = cfg.BK;
            const MM = cfg.M; const NN = cfg.N; const KK = cfg.K;
            const BKS = @divExact(BK, 16); const BKD = @divExact(BK, 256);
            const pid_m = b.programId(.x); const pid_n = b.programId(.y); const pid_e = b.programId(.z);
            const xbase = a.x_ptr.addPtr(pid_e.mul(MM * KK));
            const qbase = a.q_ptr.addPtr(pid_e.mul(NN * KK));
            const sbase = a.s_ptr.addPtr(pid_e.mul(@divExact(NN * KK, 16)));
            const dbase = a.d_ptr.addPtr(pid_e.mul(@divExact(NN * KK, 256)));
            const ybase = a.y_ptr.addPtr(pid_e.mul(MM * NN));
            const offs_m = pid_m.mul(BM).add(b.arange(0, BM, .i32));
            const mask_m = offs_m.lt(cfg.M);
            const xmask = b.broadcastTo(b.expandDims(mask_m, 1), &.{ BM, BK });
            const ymask = b.broadcastTo(b.expandDims(mask_m, 1), &.{ BM, BN });
            const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
            const offs_k = b.arange(0, BK, .i32);
            const offs_ks = b.arange(0, BKS, .i32);
            const offs_kd = b.arange(0, BKD, .i32);
            const am = b.broadcastTo(b.expandDims(offs_m, 1).mul(KK), &.{ BM, BK });
            const ak = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BM, BK });
            const a_ptrs0 = xbase.addPtr(am.add(ak));
            const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(KK), &.{ BN, BK });
            const bk = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BN, BK });
            const b_ptrs0 = qbase.addPtr(bn.add(bk));
            const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 16)), &.{ BN, BKS });
            const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
            const s_ptrs0 = sbase.addPtr(sn.add(sk));
            const dn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 256)), &.{ BN, BKD });
            const dk = b.broadcastTo(b.expandDims(offs_kd, 0), &.{ BN, BKD });
            const d_ptrs0 = dbase.addPtr(dn.add(dk));
            const acc0 = b.zeros(&.{ BM, BN }, .f32);
            var loop = b.openFor(0, @divExact(KK, BK), 1, .{ a_ptrs0, b_ptrs0, s_ptrs0, d_ptrs0, acc0 });
            {
                const ap = loop.carried[0]; const bp = loop.carried[1];
                const sp = loop.carried[2]; const dp = loop.carried[3]; const ac = loop.carried[4];
                const av = b.loadOpts(ap, .{ .mask = xmask, .other = b.zeros(&.{ BM, BK }, .f16) });
                const qv = b.load(bp).to(.f16);
                const sc8v = b.load(sp).to(.f16);
                const dv = b.load(dp);
                const scg = b.reshape(sc8v, &.{ BN, BKD, 16 });
                const de = b.broadcastTo(b.expandDims(dv, 2), &.{ BN, BKD, 16 });
                const sce = b.reshape(scg.mul(de), &.{ BN, BKS });
                const qg = b.reshape(qv, &.{ BN, BKS, 16 });
                const sce2 = b.broadcastTo(b.expandDims(sce, 2), &.{ BN, BKS, 16 });
                const w = b.reshape(qg.mul(sce2), &.{ BN, BK });
                const nac = b.dot(av, b.trans(w, &.{ 1, 0 }), ac);
                loop.yield(.{
                    ap.addPtr(b.splat(BK, &.{ BM, BK })),
                    bp.addPtr(b.splat(BK, &.{ BN, BK })),
                    sp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    dp.addPtr(b.splat(BKD, &.{ BN, BKD })),
                    nac,
                });
            }
            const accf = loop.results[4];
            const ym = b.broadcastTo(b.expandDims(offs_m, 1).mul(NN), &.{ BM, BN });
            const yn = b.broadcastTo(b.expandDims(offs_n, 0), &.{ BM, BN });
            b.storeOpts(ybase.addPtr(ym.add(yn)), accf.to(.f16), .{ .mask = ymask });
        }
    };
    // BK=256 tiles double LDS vs batched5: 2 pipeline stages stay under the
    // gfx1151 64KB shared-memory limit (3 stages requested 67840B -> OOM).
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .q_ptr = q.z, .s_ptr = sc8.z, .d_ptr = d.z },
        .{ .y = .init(.{ E, M, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @divTrunc(M + 31, 32), @divExact(N, 64), E }, .num_warps = 4, .num_stages = 2 },
    ).y;
    return Tensor.fromZml(y);
}

/// 13.6d: decode MoE GEMV for Q6_K (group-16 sc8 i8 + per-256 d f16).
/// y[E,N] f16 = (q[idx[e]] * d*sc8)[N,K] @ x[e,K].
pub fn gemvSym6Idx(comptime N: i64, comptime K: i64, E: i64, x: Tensor, idx: Tensor, q: Tensor, sc8: Tensor, d: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BN: i32 = 16, BK: i32 = 512, N: i32 = N, K: i32 = K };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affinesym6_moe_gemv",
            .inputs = &.{ "x_ptr", "idx_ptr", "q_ptr", "s_ptr", "d_ptr" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
            const a = try b.declareArgs(.{
                .x_ptr = .{ .ptr = .f16 }, .idx_ptr = .{ .ptr = .i32 }, .q_ptr = .{ .ptr = .i8 },
                .s_ptr = .{ .ptr = .i8 }, .d_ptr = .{ .ptr = .f16 },
                .y_ptr = .{ .ptr = .f16 },
            });
            const BN = cfg.BN; const BK = cfg.BK; const NN = cfg.N; const KK = cfg.K;
            const BKS = @divExact(BK, 16); const BKD = @divExact(BK, 256);
            const pid_n = b.programId(.x); const pid_e = b.programId(.y);
            const eidx = b.load(a.idx_ptr.addPtr(pid_e));
            const xbase = a.x_ptr.addPtr(pid_e.mul(KK));
            const qbase = a.q_ptr.addPtr(eidx.mul(NN * KK));
            const sbase = a.s_ptr.addPtr(eidx.mul(@divExact(NN * KK, 16)));
            const dbase = a.d_ptr.addPtr(eidx.mul(@divExact(NN * KK, 256)));
            const ybase = a.y_ptr.addPtr(pid_e.mul(NN));
            const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
            const offs_k = b.arange(0, BK, .i32);
            const offs_ks = b.arange(0, BKS, .i32);
            const offs_kd = b.arange(0, BKD, .i32);
            const x_ptrs0 = xbase.addPtr(offs_k);
            const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(KK), &.{ BN, BK });
            const bk = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BN, BK });
            const q_ptrs0 = qbase.addPtr(bn.add(bk));
            const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 16)), &.{ BN, BKS });
            const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
            const s_ptrs0 = sbase.addPtr(sn.add(sk));
            const dn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 256)), &.{ BN, BKD });
            const dk = b.broadcastTo(b.expandDims(offs_kd, 0), &.{ BN, BKD });
            const d_ptrs0 = dbase.addPtr(dn.add(dk));
            const acc0 = b.zeros(&.{BN}, .f32);
            var loop = b.openFor(0, @divExact(KK, BK), 1, .{ x_ptrs0, q_ptrs0, s_ptrs0, d_ptrs0, acc0 });
            {
                const xp = loop.carried[0]; const qp = loop.carried[1];
                const sp = loop.carried[2]; const dp = loop.carried[3]; const ac = loop.carried[4];
                const xv = b.load(xp);
                const qv = b.load(qp).to(.f16);
                const sc8v = b.load(sp).to(.f16);
                const dv = b.load(dp);
                const scg = b.reshape(sc8v, &.{ BN, BKD, 16 });
                const de = b.broadcastTo(b.expandDims(dv, 2), &.{ BN, BKD, 16 });
                const sce = b.reshape(scg.mul(de), &.{ BN, BKS });
                const qg = b.reshape(qv, &.{ BN, BKS, 16 });
                const sce2 = b.broadcastTo(b.expandDims(sce, 2), &.{ BN, BKS, 16 });
                const w = b.reshape(qg.mul(sce2), &.{ BN, BK });
                const xb = b.broadcastTo(b.expandDims(xv, 0), &.{ BN, BK });
                const part = b.sumOpts(w.mul(xb).to(.f32), .{ .axis = 1 });
                loop.yield(.{
                    xp.addPtr(b.splat(BK, &.{BK})),
                    qp.addPtr(b.splat(BK, &.{ BN, BK })),
                    sp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    dp.addPtr(b.splat(BKD, &.{ BN, BKD })),
                    ac.add(part),
                });
            }
            const accf = loop.results[4];
            b.store(ybase.addPtr(offs_n), accf.to(.f16));
        }
    };
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .idx_ptr = idx.z, .q_ptr = q.z, .s_ptr = sc8.z, .d_ptr = d.z },
        .{ .y = .init(.{ E, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @intCast(@divExact(N, 16)), @intCast(E), 1 }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

/// 13.7a: fused indexed gate/up GEMV + SiLU-product (Astra reply_12 §8.3).
/// One dispatch replaces gemvIdx + split + silu + mul: each CTA computes
/// gate row i AND up row I+i for route slot pid_e, z = silu(g)*u in f32.
/// Rounding points preserved vs the GREEDY32-proven chain: acc f32 -> f16
/// (gemv output) -> f32 (x.dtype) -> silu/mul f32 -> f16 (dn input).
/// N = 2I (full gu rows); grid {I/BN, slots}; y [slots, I] f16.
pub fn gateUpIdx4(comptime N: i64, comptime K: i64, E: i64, x: Tensor, idx: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BN: i32 = 16, BK: i32 = 512, N: i32 = N, K: i32 = K };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affine_moe_gemv_fused",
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
            const BN = cfg.BN; const BK = cfg.BK; const NN = cfg.N; const KK = cfg.K;
            const BKP = @divExact(BK, 2); const BKS = @divExact(BK, 32);
            const II = @divExact(NN, 2);
            const pid_n = b.programId(.x); const pid_e = b.programId(.y);
            const eidx = b.load(a.idx_ptr.addPtr(pid_e));
            const xbase = a.x_ptr.addPtr(pid_e.mul(KK));
            const qbase = a.q_ptr.addPtr(eidx.mul(@divExact(NN * KK, 2)));
            const sbase = a.s_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const mbase = a.m_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const ybase = a.y_ptr.addPtr(pid_e.mul(II));
            const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
            const offs_k = b.arange(0, BK, .i32);
            const offs_kp = b.arange(0, BKP, .i32);
            const offs_ks = b.arange(0, BKS, .i32);
            const x_ptrs0 = xbase.addPtr(offs_k);
            const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 2)), &.{ BN, BKP });
            const bk = b.broadcastTo(b.expandDims(offs_kp, 0), &.{ BN, BKP });
            const upq = b.splat(II * @divExact(KK, 2), &.{ BN, BKP });
            const qg_ptrs0 = qbase.addPtr(bn.add(bk));
            const qu_ptrs0 = qbase.addPtr(bn.add(bk).add(upq));
            const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 32)), &.{ BN, BKS });
            const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
            const ups = b.splat(II * @divExact(KK, 32), &.{ BN, BKS });
            const sg_ptrs0 = sbase.addPtr(sn.add(sk));
            const su_ptrs0 = sbase.addPtr(sn.add(sk).add(ups));
            const mg_ptrs0 = mbase.addPtr(sn.add(sk));
            const mu_ptrs0 = mbase.addPtr(sn.add(sk).add(ups));
            const ag0 = b.zeros(&.{BN}, .f32);
            const au0 = b.zeros(&.{BN}, .f32);
            var loop = b.openFor(0, @divExact(KK, BK), 1, .{ x_ptrs0, qg_ptrs0, qu_ptrs0, sg_ptrs0, su_ptrs0, mg_ptrs0, mu_ptrs0, ag0, au0 });
            {
                const xp = loop.carried[0]; const qgp = loop.carried[1]; const qup = loop.carried[2];
                const sgp = loop.carried[3]; const sup = loop.carried[4];
                const mgp = loop.carried[5]; const mup = loop.carried[6];
                const ag = loop.carried[7]; const au = loop.carried[8];
                const xv = b.load(xp);
                const xb = b.broadcastTo(b.expandDims(xv, 0), &.{ BN, BK });
                const gbyte = b.load(qgp).to(.i32).bitAnd(0xff);
                const gcodes = b.join(gbyte.bitAnd(15), gbyte.div(16));
                const gqv = b.reshape(gcodes, &.{ BN, BK }).to(.f16);
                const ubyte = b.load(qup).to(.i32).bitAnd(0xff);
                const ucodes = b.join(ubyte.bitAnd(15), ubyte.div(16));
                const uqv = b.reshape(ucodes, &.{ BN, BK }).to(.f16);
                const gsc = b.load(sgp); const usc = b.load(sup);
                const gmn = b.load(mgp); const umn = b.load(mup);
                const gqg = b.reshape(gqv, &.{ BN, BKS, 32 });
                const uqg = b.reshape(uqv, &.{ BN, BKS, 32 });
                const gsce = b.broadcastTo(b.expandDims(gsc, 2), &.{ BN, BKS, 32 });
                const usce = b.broadcastTo(b.expandDims(usc, 2), &.{ BN, BKS, 32 });
                const gmne = b.broadcastTo(b.expandDims(gmn, 2), &.{ BN, BKS, 32 });
                const umne = b.broadcastTo(b.expandDims(umn, 2), &.{ BN, BKS, 32 });
                const gw = b.reshape(gqg.mul(gsce).sub(gmne), &.{ BN, BK });
                const uw = b.reshape(uqg.mul(usce).sub(umne), &.{ BN, BK });
                const pg = b.sumOpts(gw.mul(xb).to(.f32), .{ .axis = 1 });
                const pu = b.sumOpts(uw.mul(xb).to(.f32), .{ .axis = 1 });
                loop.yield(.{
                    xp.addPtr(b.splat(BK, &.{BK})),
                    qgp.addPtr(b.splat(BKP, &.{ BN, BKP })),
                    qup.addPtr(b.splat(BKP, &.{ BN, BKP })),
                    sgp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    sup.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    mgp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    mup.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    ag.add(pg),
                    au.add(pu),
                });
            }
            const gf = loop.results[7].to(.f16).to(.f32);
            const uf = loop.results[8].to(.f16).to(.f32);
            const one = b.full(&.{BN}, 1.0, .f32);
            const sig = one.div(one.add(b.exp(b.negf(gf))));
            const z = gf.mul(sig).mul(uf);
            b.store(ybase.addPtr(offs_n), z.to(.f16));
        }
    };
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .idx_ptr = idx.z, .q_ptr = q.z, .s_ptr = sc.z, .m_ptr = mn.z },
        .{ .y = .init(.{ E, @divExact(N, 2) }, .f16) },
        .{ .cfg = .{}, .grid = .{ @intCast(@divExact(N, 32)), @intCast(E), 1 }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

/// 13.7a: Q5_K byte-code variant of gateUpIdx4 (w = q*sc - mn).
/// One dispatch replaces gemv5Idx + split + silu + mul: each CTA computes
/// gate row i AND up row I+i for route slot pid_e, z = silu(g)*u in f32.
/// Rounding points preserved vs the GREEDY32-proven chain: acc f32 -> f16
/// (gemv output) -> f32 (x.dtype) -> silu/mul f32 -> f16 (dn input).
/// N = 2I (full gu rows); grid {I/BN, slots}; y [slots, I] f16.
pub fn gateUpIdx5(comptime N: i64, comptime K: i64, E: i64, x: Tensor, idx: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BN: i32 = 16, BK: i32 = 512, N: i32 = N, K: i32 = K };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affine5_moe_gemv_fused",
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
            const BN = cfg.BN; const BK = cfg.BK; const NN = cfg.N; const KK = cfg.K;
            const BKS = @divExact(BK, 32);
            const II = @divExact(NN, 2);
            const pid_n = b.programId(.x); const pid_e = b.programId(.y);
            const eidx = b.load(a.idx_ptr.addPtr(pid_e));
            const xbase = a.x_ptr.addPtr(pid_e.mul(KK));
            const qbase = a.q_ptr.addPtr(eidx.mul(NN * KK));
            const sbase = a.s_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const mbase = a.m_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const ybase = a.y_ptr.addPtr(pid_e.mul(II));
            const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
            const offs_k = b.arange(0, BK, .i32);
            const offs_ks = b.arange(0, BKS, .i32);
            const x_ptrs0 = xbase.addPtr(offs_k);
            const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(KK), &.{ BN, BK });
            const bk = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BN, BK });
            const upq = b.splat(II * KK, &.{ BN, BK });
            const qg_ptrs0 = qbase.addPtr(bn.add(bk));
            const qu_ptrs0 = qbase.addPtr(bn.add(bk).add(upq));
            const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 32)), &.{ BN, BKS });
            const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
            const ups = b.splat(II * @divExact(KK, 32), &.{ BN, BKS });
            const sg_ptrs0 = sbase.addPtr(sn.add(sk));
            const su_ptrs0 = sbase.addPtr(sn.add(sk).add(ups));
            const mg_ptrs0 = mbase.addPtr(sn.add(sk));
            const mu_ptrs0 = mbase.addPtr(sn.add(sk).add(ups));
            const ag0 = b.zeros(&.{BN}, .f32);
            const au0 = b.zeros(&.{BN}, .f32);
            var loop = b.openFor(0, @divExact(KK, BK), 1, .{ x_ptrs0, qg_ptrs0, qu_ptrs0, sg_ptrs0, su_ptrs0, mg_ptrs0, mu_ptrs0, ag0, au0 });
            {
                const xp = loop.carried[0]; const qgp = loop.carried[1]; const qup = loop.carried[2];
                const sgp = loop.carried[3]; const sup = loop.carried[4];
                const mgp = loop.carried[5]; const mup = loop.carried[6];
                const ag = loop.carried[7]; const au = loop.carried[8];
                const xv = b.load(xp);
                const xb = b.broadcastTo(b.expandDims(xv, 0), &.{ BN, BK });
                const gqv = b.load(qgp).to(.f16);
                const uqv = b.load(qup).to(.f16);
                const gsc = b.load(sgp); const usc = b.load(sup);
                const gmn = b.load(mgp); const umn = b.load(mup);
                const gqg = b.reshape(gqv, &.{ BN, BKS, 32 });
                const uqg = b.reshape(uqv, &.{ BN, BKS, 32 });
                const gsce = b.broadcastTo(b.expandDims(gsc, 2), &.{ BN, BKS, 32 });
                const usce = b.broadcastTo(b.expandDims(usc, 2), &.{ BN, BKS, 32 });
                const gmne = b.broadcastTo(b.expandDims(gmn, 2), &.{ BN, BKS, 32 });
                const umne = b.broadcastTo(b.expandDims(umn, 2), &.{ BN, BKS, 32 });
                const gw = b.reshape(gqg.mul(gsce).sub(gmne), &.{ BN, BK });
                const uw = b.reshape(uqg.mul(usce).sub(umne), &.{ BN, BK });
                const pg = b.sumOpts(gw.mul(xb).to(.f32), .{ .axis = 1 });
                const pu = b.sumOpts(uw.mul(xb).to(.f32), .{ .axis = 1 });
                loop.yield(.{
                    xp.addPtr(b.splat(BK, &.{BK})),
                    qgp.addPtr(b.splat(BK, &.{ BN, BK })),
                    qup.addPtr(b.splat(BK, &.{ BN, BK })),
                    sgp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    sup.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    mgp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    mup.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    ag.add(pg),
                    au.add(pu),
                });
            }
            const gf = loop.results[7].to(.f16).to(.f32);
            const uf = loop.results[8].to(.f16).to(.f32);
            const one = b.full(&.{BN}, 1.0, .f32);
            const sig = one.div(one.add(b.exp(b.negf(gf))));
            const z = gf.mul(sig).mul(uf);
            b.store(ybase.addPtr(offs_n), z.to(.f16));
        }
    };
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .idx_ptr = idx.z, .q_ptr = q.z, .s_ptr = sc.z, .m_ptr = mn.z },
        .{ .y = .init(.{ E, @divExact(N, 2) }, .f16) },
        .{ .cfg = .{}, .grid = .{ @intCast(@divExact(N, 32)), @intCast(E), 1 }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

/// 13.7a: IQ4_XS symmetric variant of gateUpIdx4 (w = q*sc, no min).
/// One dispatch replaces gemvSymIdx + split + silu + mul: each CTA computes
/// gate row i AND up row I+i for route slot pid_e, z = silu(g)*u in f32.
/// Rounding points preserved vs the GREEDY32-proven chain: acc f32 -> f16
/// (gemv output) -> f32 (x.dtype) -> silu/mul f32 -> f16 (dn input).
/// N = 2I (full gu rows); grid {I/BN, slots}; y [slots, I] f16.
pub fn gateUpIdx4x(comptime N: i64, comptime K: i64, E: i64, x: Tensor, idx: Tensor, q: Tensor, sc: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BN: i32 = 16, BK: i32 = 512, N: i32 = N, K: i32 = K };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affinesym_moe_gemv_fused",
            .inputs = &.{ "x_ptr", "idx_ptr", "q_ptr", "s_ptr" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
            const a = try b.declareArgs(.{
                .x_ptr = .{ .ptr = .f16 }, .idx_ptr = .{ .ptr = .i32 }, .q_ptr = .{ .ptr = .i8 },
                .s_ptr = .{ .ptr = .f16 },
                .y_ptr = .{ .ptr = .f16 },
            });
            const BN = cfg.BN; const BK = cfg.BK; const NN = cfg.N; const KK = cfg.K;
            const BKS = @divExact(BK, 32);
            const II = @divExact(NN, 2);
            const pid_n = b.programId(.x); const pid_e = b.programId(.y);
            const eidx = b.load(a.idx_ptr.addPtr(pid_e));
            const xbase = a.x_ptr.addPtr(pid_e.mul(KK));
            const qbase = a.q_ptr.addPtr(eidx.mul(NN * KK));
            const sbase = a.s_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
            const ybase = a.y_ptr.addPtr(pid_e.mul(II));
            const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
            const offs_k = b.arange(0, BK, .i32);
            const offs_ks = b.arange(0, BKS, .i32);
            const x_ptrs0 = xbase.addPtr(offs_k);
            const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(KK), &.{ BN, BK });
            const bk = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BN, BK });
            const upq = b.splat(II * KK, &.{ BN, BK });
            const qg_ptrs0 = qbase.addPtr(bn.add(bk));
            const qu_ptrs0 = qbase.addPtr(bn.add(bk).add(upq));
            const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 32)), &.{ BN, BKS });
            const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
            const ups = b.splat(II * @divExact(KK, 32), &.{ BN, BKS });
            const sg_ptrs0 = sbase.addPtr(sn.add(sk));
            const su_ptrs0 = sbase.addPtr(sn.add(sk).add(ups));
            const ag0 = b.zeros(&.{BN}, .f32);
            const au0 = b.zeros(&.{BN}, .f32);
            var loop = b.openFor(0, @divExact(KK, BK), 1, .{ x_ptrs0, qg_ptrs0, qu_ptrs0, sg_ptrs0, su_ptrs0, ag0, au0 });
            {
                const xp = loop.carried[0]; const qgp = loop.carried[1]; const qup = loop.carried[2];
                const sgp = loop.carried[3]; const sup = loop.carried[4];
                const ag = loop.carried[5]; const au = loop.carried[6];
                const xv = b.load(xp);
                const xb = b.broadcastTo(b.expandDims(xv, 0), &.{ BN, BK });
                const gqv = b.load(qgp).to(.f16);
                const uqv = b.load(qup).to(.f16);
                const gsc = b.load(sgp); const usc = b.load(sup);
                const gqg = b.reshape(gqv, &.{ BN, BKS, 32 });
                const uqg = b.reshape(uqv, &.{ BN, BKS, 32 });
                const gsce = b.broadcastTo(b.expandDims(gsc, 2), &.{ BN, BKS, 32 });
                const usce = b.broadcastTo(b.expandDims(usc, 2), &.{ BN, BKS, 32 });
                const gw = b.reshape(gqg.mul(gsce), &.{ BN, BK });
                const uw = b.reshape(uqg.mul(usce), &.{ BN, BK });
                const pg = b.sumOpts(gw.mul(xb).to(.f32), .{ .axis = 1 });
                const pu = b.sumOpts(uw.mul(xb).to(.f32), .{ .axis = 1 });
                loop.yield(.{
                    xp.addPtr(b.splat(BK, &.{BK})),
                    qgp.addPtr(b.splat(BK, &.{ BN, BK })),
                    qup.addPtr(b.splat(BK, &.{ BN, BK })),
                    sgp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    sup.addPtr(b.splat(BKS, &.{ BN, BKS })),
                    ag.add(pg),
                    au.add(pu),
                });
            }
            const gf = loop.results[5].to(.f16).to(.f32);
            const uf = loop.results[6].to(.f16).to(.f32);
            const one = b.full(&.{BN}, 1.0, .f32);
            const sig = one.div(one.add(b.exp(b.negf(gf))));
            const z = gf.mul(sig).mul(uf);
            b.store(ybase.addPtr(offs_n), z.to(.f16));
        }
    };
    const y = S.Kernel.call(
        .{ .x_ptr = x.z, .idx_ptr = idx.z, .q_ptr = q.z, .s_ptr = sc.z },
        .{ .y = .init(.{ E, @divExact(N, 2) }, .f16) },
        .{ .cfg = .{}, .grid = .{ @intCast(@divExact(N, 32)), @intCast(E), 1 }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

/// 13.7b: fused indexed down GEMV + route-weighted reduce (Astra reply_12 §8.4
/// version 1). One dispatch replaces gemv5Idx + eo route-mul + sumAxis and the
/// [Tk,1,H] intermediate. Each CTA owns an H-tile for token pid_t and loops the
/// R routes in deterministic order (NO atomics -> GREEDY32 reproducible):
///   partial = dot(z[slot,:], dn[e,h,:]) f32 acc -> f16 -> f32 (eo rounding)
///   total  += router[slot] * partial
/// Q5_K load math copied verbatim from gemv5Idx (sc/mn f16 per-32).
/// N = H, K = I, R = top-k; z [Tk,I] f16, idx/w [Tk]; y [T,N] f16, T = Tk/R.
pub fn downIdx5(comptime N: i64, comptime K: i64, comptime R: i64, Tk: i64, z: Tensor, idx: Tensor, w: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BN: i32 = 16, BK: i32 = 512, N: i32 = N, K: i32 = K, R: i32 = R };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affine5_moe_down_fused",
            .inputs = &.{ "z_ptr", "idx_ptr", "w_ptr", "q_ptr", "s_ptr", "m_ptr" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
            const a = try b.declareArgs(.{
                .z_ptr = .{ .ptr = .f16 }, .idx_ptr = .{ .ptr = .i32 }, .w_ptr = .{ .ptr = .f16 },
                .q_ptr = .{ .ptr = .i8 }, .s_ptr = .{ .ptr = .f16 }, .m_ptr = .{ .ptr = .f16 },
                .y_ptr = .{ .ptr = .f16 },
            });
            const BN = cfg.BN; const BK = cfg.BK; const NN = cfg.N; const KK = cfg.K; const RR = cfg.R;
            const BKS = @divExact(BK, 32);
            const pid_n = b.programId(.x); const pid_t = b.programId(.y);
            const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
            const offs_k = b.arange(0, BK, .i32);
            const offs_ks = b.arange(0, BKS, .i32);
            const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(KK), &.{ BN, BK });
            const bk = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BN, BK });
            const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 32)), &.{ BN, BKS });
            const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
            const ybase = a.y_ptr.addPtr(pid_t.mul(NN));
            var total = b.zeros(&.{BN}, .f32);
            inline for (0..@as(usize, @intCast(R))) |r| {
                const slot = pid_t.mul(RR).add(r);
                const eidx = b.load(a.idx_ptr.addPtr(slot));
                const rw = b.load(a.w_ptr.addPtr(slot)).to(.f32);
                const xbase = a.z_ptr.addPtr(slot.mul(KK));
                const qbase = a.q_ptr.addPtr(eidx.mul(NN * KK));
                const sbase = a.s_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
                const mbase = a.m_ptr.addPtr(eidx.mul(@divExact(NN * KK, 32)));
                const x_ptrs0 = xbase.addPtr(offs_k);
                const q_ptrs0 = qbase.addPtr(bn.add(bk));
                const s_ptrs0 = sbase.addPtr(sn.add(sk));
                const m_ptrs0 = mbase.addPtr(sn.add(sk));
                const acc0 = b.zeros(&.{BN}, .f32);
                var loop = b.openFor(0, @divExact(KK, BK), 1, .{ x_ptrs0, q_ptrs0, s_ptrs0, m_ptrs0, acc0 });
                {
                    const xp = loop.carried[0]; const qp = loop.carried[1];
                    const sp = loop.carried[2]; const mp = loop.carried[3]; const ac = loop.carried[4];
                    const xv = b.load(xp);
                    const qv = b.load(qp).to(.f16);
                    const scv = b.load(sp);
                    const mnv = b.load(mp);
                    const qg = b.reshape(qv, &.{ BN, BKS, 32 });
                    const sce = b.broadcastTo(b.expandDims(scv, 2), &.{ BN, BKS, 32 });
                    const mne = b.broadcastTo(b.expandDims(mnv, 2), &.{ BN, BKS, 32 });
                    const wgt = b.reshape(qg.mul(sce).sub(mne), &.{ BN, BK });
                    const xb = b.broadcastTo(b.expandDims(xv, 0), &.{ BN, BK });
                    const part = b.sumOpts(wgt.mul(xb).to(.f32), .{ .axis = 1 });
                    loop.yield(.{
                        xp.addPtr(b.splat(BK, &.{BK})),
                        qp.addPtr(b.splat(BK, &.{ BN, BK })),
                        sp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                        mp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                        ac.add(part),
                    });
                }
                const partial = loop.results[4].to(.f16).to(.f32);
                total = total.add(partial.mul(rw));
            }
            b.store(ybase.addPtr(offs_n), total.to(.f16));
        }
    };
    const T = @divExact(Tk, R);
    const y = S.Kernel.call(
        .{ .z_ptr = z.z, .idx_ptr = idx.z, .w_ptr = w.z, .q_ptr = q.z, .s_ptr = sc.z, .m_ptr = mn.z },
        .{ .y = .init(.{ T, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @intCast(@divExact(N, 16)), @intCast(T), 1 }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}

/// 13.7b: Q6_K variant of downIdx5 (sc8 i8 per-16 + d f16 per-256, sc = sc8*d
/// formed in-kernel). Load math copied verbatim from gemvSym6Idx. Same fused
/// route loop / deterministic reduce. N = H, K = I, R = top-k; y [T,N] f16.
pub fn downIdx6(comptime N: i64, comptime K: i64, comptime R: i64, Tk: i64, z: Tensor, idx: Tensor, w: Tensor, q: Tensor, sc8: Tensor, d: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { BN: i32 = 16, BK: i32 = 512, N: i32 = N, K: i32 = K, R: i32 = R };
        const Kernel = tri.Kernel(Cfg, .{
            .name = "affinesym6_moe_down_fused",
            .inputs = &.{ "z_ptr", "idx_ptr", "w_ptr", "q_ptr", "s_ptr", "d_ptr" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
            const a = try b.declareArgs(.{
                .z_ptr = .{ .ptr = .f16 }, .idx_ptr = .{ .ptr = .i32 }, .w_ptr = .{ .ptr = .f16 },
                .q_ptr = .{ .ptr = .i8 }, .s_ptr = .{ .ptr = .i8 }, .d_ptr = .{ .ptr = .f16 },
                .y_ptr = .{ .ptr = .f16 },
            });
            const BN = cfg.BN; const BK = cfg.BK; const NN = cfg.N; const KK = cfg.K; const RR = cfg.R;
            const BKS = @divExact(BK, 16); const BKD = @divExact(BK, 256);
            const pid_n = b.programId(.x); const pid_t = b.programId(.y);
            const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
            const offs_k = b.arange(0, BK, .i32);
            const offs_ks = b.arange(0, BKS, .i32);
            const offs_kd = b.arange(0, BKD, .i32);
            const bn = b.broadcastTo(b.expandDims(offs_n, 1).mul(KK), &.{ BN, BK });
            const bk = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BN, BK });
            const sn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 16)), &.{ BN, BKS });
            const sk = b.broadcastTo(b.expandDims(offs_ks, 0), &.{ BN, BKS });
            const dn = b.broadcastTo(b.expandDims(offs_n, 1).mul(@divExact(KK, 256)), &.{ BN, BKD });
            const dk = b.broadcastTo(b.expandDims(offs_kd, 0), &.{ BN, BKD });
            const ybase = a.y_ptr.addPtr(pid_t.mul(NN));
            var total = b.zeros(&.{BN}, .f32);
            inline for (0..@as(usize, @intCast(R))) |r| {
                const slot = pid_t.mul(RR).add(r);
                const eidx = b.load(a.idx_ptr.addPtr(slot));
                const rw = b.load(a.w_ptr.addPtr(slot)).to(.f32);
                const xbase = a.z_ptr.addPtr(slot.mul(KK));
                const qbase = a.q_ptr.addPtr(eidx.mul(NN * KK));
                const sbase = a.s_ptr.addPtr(eidx.mul(@divExact(NN * KK, 16)));
                const dbase = a.d_ptr.addPtr(eidx.mul(@divExact(NN * KK, 256)));
                const x_ptrs0 = xbase.addPtr(offs_k);
                const q_ptrs0 = qbase.addPtr(bn.add(bk));
                const s_ptrs0 = sbase.addPtr(sn.add(sk));
                const d_ptrs0 = dbase.addPtr(dn.add(dk));
                const acc0 = b.zeros(&.{BN}, .f32);
                var loop = b.openFor(0, @divExact(KK, BK), 1, .{ x_ptrs0, q_ptrs0, s_ptrs0, d_ptrs0, acc0 });
                {
                    const xp = loop.carried[0]; const qp = loop.carried[1];
                    const sp = loop.carried[2]; const dp = loop.carried[3]; const ac = loop.carried[4];
                    const xv = b.load(xp);
                    const qv = b.load(qp).to(.f16);
                    const sc8v = b.load(sp).to(.f16);
                    const dv = b.load(dp);
                    const scg = b.reshape(sc8v, &.{ BN, BKD, 16 });
                    const de = b.broadcastTo(b.expandDims(dv, 2), &.{ BN, BKD, 16 });
                    const sce = b.reshape(scg.mul(de), &.{ BN, BKS });
                    const qg = b.reshape(qv, &.{ BN, BKS, 16 });
                    const sce2 = b.broadcastTo(b.expandDims(sce, 2), &.{ BN, BKS, 16 });
                    const wgt = b.reshape(qg.mul(sce2), &.{ BN, BK });
                    const xb = b.broadcastTo(b.expandDims(xv, 0), &.{ BN, BK });
                    const part = b.sumOpts(wgt.mul(xb).to(.f32), .{ .axis = 1 });
                    loop.yield(.{
                        xp.addPtr(b.splat(BK, &.{BK})),
                        qp.addPtr(b.splat(BK, &.{ BN, BK })),
                        sp.addPtr(b.splat(BKS, &.{ BN, BKS })),
                        dp.addPtr(b.splat(BKD, &.{ BN, BKD })),
                        ac.add(part),
                    });
                }
                const partial = loop.results[4].to(.f16).to(.f32);
                total = total.add(partial.mul(rw));
            }
            b.store(ybase.addPtr(offs_n), total.to(.f16));
        }
    };
    const T = @divExact(Tk, R);
    const y = S.Kernel.call(
        .{ .z_ptr = z.z, .idx_ptr = idx.z, .w_ptr = w.z, .q_ptr = q.z, .s_ptr = sc8.z, .d_ptr = d.z },
        .{ .y = .init(.{ T, N }, .f16) },
        .{ .cfg = .{}, .grid = .{ @intCast(@divExact(N, 16)), @intCast(T), 1 }, .num_warps = 4, .num_stages = 3 },
    ).y;
    return Tensor.fromZml(y);
}
