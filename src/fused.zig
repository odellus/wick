//! 12.8: hand-fused decoder-layer kernels (fly DSL, gfx1151). Native packed
//! weight residency (i8 codes + f16 scales), exact in-register dequant dot
//! (bit-quiet, no activation quantization), fused epilogues — one GPU launch
//! replaces many XLA dispatches. Decode is GPU-dispatch-bound (~1400
//! kernels/verify); fusion cuts the count without changing the math.
const std = @import("std");
const zml = @import("zml");
const fly = zml.kernel.fly;
const Tensor = @import("tensor.zig").Tensor;

/// Fused GatedDeltaNet input projection + causal conv + SiLU (decode M=1).
/// One launch computes qkv = SiLU(conv1d(x @ Wqkv)) and z = x @ Wz from the
/// concatenated projection weight proj_q[CD+VD, H] (Q8_0 i8 codes + f16 sc),
/// reading x[H] once. Replaces 2 gemvSym + 2 split-K reduce + concat + conv
/// (K mul/add) + silu (~8 dispatches) with ONE kernel. Exact dequant: the dot
/// is sum_g sc[c,g] * sum_{k in g} q[c,k]*x[k] in f32 — bit-identical to the
/// unfused gemvSym path (same accumulation order per channel).
///   x        [1, H]      f32   mixed input
///   proj_q   [CD+VD, H]  i8    concat(in_proj_qkv, in_proj_z) codes
///   proj_sc  [CD+VD, H/32] f16 concat scales
///   conv_hist[K-1, CD]   f32   recurrent conv window (oldest..newest)
///   conv_w   [CD, K]     f32   depthwise conv weight
/// Returns qkv[1,CD] f32 (conv+silu), z[1,VD] f32, new_conv[K-1,CD] f32.
pub fn gdnProj(comptime K: i64, CD: i64, VD: i64, H: i64, x: Tensor, proj_q: Tensor, proj_sc: Tensor, conv_hist: Tensor, conv_w: Tensor) struct { qkv: Tensor, z: Tensor, new_conv: Tensor } {
    const N = CD + VD;
    const S = struct {
        const Cfg = struct { CD: i64, VD: i64, H: i64 };
        const Kernel = fly.Kernel(Cfg, .{
            .name = "gdn_proj_fused",
            .inputs = &.{ "x", "q", "sc", "ch", "cw" },
            .outputs = &.{ "qkv", "z", "nc" },
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            const nCD = cfg.CD;
            const nH = cfg.H;
            const nG = @divExact(nH, 32);
            const args = Kernel.args(b);
            const fzero = b.constant(.f32, 0.0);
            const one = b.constant(.f32, 1.0);
            const tid = b.threadId(.x).to(.i64);
            const wave = tid.divUnsigned(32);
            const lane = tid.remUnsigned(32);
            const chan_base = b.blockId(.x).to(.i64).mul(128);
            const c = chan_base.add(wave.mul(32)).add(lane);
            const c_local = wave.mul(32).add(lane);
            const lds_w = b.sharedArray(.i8, 128 * 132, 16);
            const lds_x = b.sharedArray(.f32, 128, 16);
            const w_lc = tid.divUnsigned(8);
            const w_j = tid.remUnsigned(8);
            var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, nG), b.constant(.i64, 4), .{fzero});
            {
                const g0 = loop.iv;
                inline for (0..8) |it| {
                    const lc = w_lc.add(it * 16);
                    const src = args.q.emitIter().addOffset(chan_base.add(lc).mul(nH).add(g0.mul(32)).add(w_j.mul(16)));
                    const dst = lds_w.emitIter().addOffset(lc.mul(132).add(w_j.mul(16)));
                    dst.view(fly.L(16, 1)).store(src.view(fly.L(16, 1)).load());
                }
                {
                    const xv = args.x.emitIter().addOffset(g0.mul(32)).addOffset(tid).ptrLoad();
                    lds_x.emitIter().addOffset(tid).ptrStore(xv);
                }
                b.barrier();
                var acc = loop.carried[0];
                inline for (0..4) |u| {
                    const wv = lds_w.emitIter().addOffset(c_local.mul(132).add(u * 32)).view(fly.L(32, 1)).load().to(.f32);
                    const scv = args.sc.emitIter().addOffset(c.mul(nG).add(g0).add(u)).ptrLoad().to(.f32);
                    const xv = lds_x.emitIter().addOffset(u * 32).view(fly.L(32, 1)).load();
                    const dot = wv.mul(xv).reduce(.add);
                    acc = acc.add(scv.mul(dot));
                }
                b.barrier();
                loop.yield(.{acc});
            }
            const acc = loop.results[0];
            // qkv channels: depthwise causal conv over [hist, acc] + SiLU.
            var gq = b.openIf(c.cmp(.lt, nCD));
            {
                var conv = fzero;
                inline for (0..@intCast(K - 1)) |j| {
                    const hj = args.ch.emitIter().addOffset(@as(i64, @intCast(j)) * nCD).addOffset(c).ptrLoad();
                    const wj = args.cw.emitIter().addOffset(c.mul(K).add(@as(i64, @intCast(j)))).ptrLoad();
                    conv = conv.add(hj.mul(wj));
                }
                const wk = args.cw.emitIter().addOffset(c.mul(K).add(K - 1)).ptrLoad();
                conv = conv.add(acc.mul(wk));
                const sig = one.div(one.add(b.exp(conv.neg())));
                args.qkv.emitIter().addOffset(c).ptrStore(conv.mul(sig));
                // new_conv = [hist[1..K-1], acc]
                inline for (0..@intCast(K - 2)) |j| {
                    const hj = args.ch.emitIter().addOffset((@as(i64, @intCast(j)) + 1) * nCD).addOffset(c).ptrLoad();
                    args.nc.emitIter().addOffset(@as(i64, @intCast(j)) * nCD).addOffset(c).ptrStore(hj);
                }
                args.nc.emitIter().addOffset((K - 2) * nCD).addOffset(c).ptrStore(acc);
                gq.close();
            }
            // z channels: raw projection.
            var gz = b.openIf(c.cmp(.ge, nCD));
            {
                args.z.emitIter().addOffset(c.sub(nCD)).ptrStore(acc);
                gz.close();
            }
        }
    };
    const r = S.Kernel.call(
        .{ .x = x.z, .q = proj_q.z, .sc = proj_sc.z, .ch = conv_hist.z, .cw = conv_w.z },
        .{ .qkv = .init(.{ 1, CD }, .f32), .z = .init(.{ 1, VD }, .f32), .nc = .init(.{ K - 1, CD }, .f32) },
        .{ .cfg = .{ .CD = CD, .VD = VD, .H = H }, .grid = .{ @intCast(@divExact(N, 128)), 1, 1 }, .threads = 128 },
    );
    return .{ .qkv = Tensor.fromZml(r.qkv), .z = Tensor.fromZml(r.z), .new_conv = Tensor.fromZml(r.nc) };
}

/// Fused GatedDeltaNet delta-rule recurrence + gated RMSNorm (decode M=1).
/// One launch per head (grid NV, 128 threads = DV columns): decay S, kv_mem =
/// S^T k, delta = (v - kv_mem)*beta, S += k (x) delta, ot = S^T q / sqrt(DV),
/// then RMSNorm(ot)*w*sigmoid(z). Replaces ~14 XLA dispatches (mul/sumAxis/
/// sub/add/square/rsqrt/sigmoid chain) with ONE kernel. S is read twice,
/// written twice (decayed pass + update pass); q/k staged in LDS.
///   S      [NV, DK, DV] f32   recurrent state (input)
///   qh/kh  [NV, DK]     f32   l2-normalized, head-repeated q/k
///   v      [NV, DV]     f32
///   beta   [NV]         f32   sigmoid(b)
///   decay  [NV]         f32   exp(g)
///   z      [NV, DV]     f32   gate (raw projection)
///   norm_w [DV]         f32
/// Returns Snew[NV,DK,DV] f32, normed[NV,DV] f32 (ready for out_proj).
pub fn gdnRec(comptime DK: i64, comptime DV: i64, comptime eps: f64, NV: i64, S: Tensor, qh: Tensor, kh: Tensor, v: Tensor, beta: Tensor, decay: Tensor, z: Tensor, norm_w: Tensor) struct { Snew: Tensor, normed: Tensor } {
    const S2 = struct {
        const Cfg = struct { NV: i64 };
        const Kernel = fly.Kernel(Cfg, .{
            .name = "gdn_rec_fused",
            .inputs = &.{ "S", "qh", "kh", "v", "beta", "decay", "z", "nw" },
            .outputs = &.{ "Sn", "normed" },
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            _ = cfg;
            const args = Kernel.args(b);
            const fzero = b.constant(.f32, 0.0);
            const one = b.constant(.f32, 1.0);
            const tid = b.threadId(.x).to(.i64);
            const h = b.blockId(.x).to(.i64);
            const sbase = h.mul(DK * DV);
            const qbase = h.mul(DK);
            const vbase = h.mul(DV);
            const lds_k = b.sharedArray(.f32, DK, 16);
            const lds_q = b.sharedArray(.f32, DK, 16);
            const lds_r = b.sharedArray(.f32, DV, 16);
            lds_k.emitIter().addOffset(tid).ptrStore(args.kh.emitIter().addOffset(qbase).addOffset(tid).ptrLoad());
            lds_q.emitIter().addOffset(tid).ptrStore(args.qh.emitIter().addOffset(qbase).addOffset(tid).ptrLoad());
            b.barrier();
            const beta_h = args.beta.emitIter().addOffset(h).ptrLoad();
            const decay_h = args.decay.emitIter().addOffset(h).ptrLoad();
            const v_t = args.v.emitIter().addOffset(vbase).addOffset(tid).ptrLoad();
            // Pass 1: kv_mem[t] = sum_dk S[dk,t]*k[dk]; stash decayed S.
            var p1 = b.openFor(b.constant(.i64, 0), b.constant(.i64, DK), b.constant(.i64, 1), .{fzero});
            {
                const dk = p1.iv;
                const off = sbase.add(dk.mul(DV)).add(tid);
                const s = args.S.emitIter().addOffset(off).ptrLoad().mul(decay_h);
                const kv = p1.carried[0].add(s.mul(lds_k.emitIter().addOffset(dk).ptrLoad()));
                args.Sn.emitIter().addOffset(off).ptrStore(s);
                p1.yield(.{kv});
            }
            const delta = v_t.sub(p1.results[0]).mul(beta_h);
            // Pass 2: S += k (x) delta; ot[t] = sum_dk S[dk,t]*q[dk].
            var p2 = b.openFor(b.constant(.i64, 0), b.constant(.i64, DK), b.constant(.i64, 1), .{fzero});
            {
                const dk = p2.iv;
                const off = sbase.add(dk.mul(DV)).add(tid);
                const s = args.Sn.emitIter().addOffset(off).ptrLoad().add(lds_k.emitIter().addOffset(dk).ptrLoad().mul(delta));
                args.Sn.emitIter().addOffset(off).ptrStore(s);
                p2.yield(.{p2.carried[0].add(s.mul(lds_q.emitIter().addOffset(dk).ptrLoad()))});
            }
            const inv_sqrt_dv = b.constant(.f32, 1.0 / @sqrt(@as(f64, @floatFromInt(DV))));
            const ot = p2.results[0].mul(inv_sqrt_dv);
            // RMS over DV via LDS tree reduction (uniform barriers).
            lds_r.emitIter().addOffset(tid).ptrStore(ot.mul(ot));
            b.barrier();
            inline for (.{ 64, 32, 16, 8, 4, 2, 1 }) |stride| {
                var g = b.openIf(tid.cmp(.lt, stride));
                {
                    const a = lds_r.emitIter().addOffset(tid).ptrLoad();
                    const bb2 = lds_r.emitIter().addOffset(tid.add(@as(i64, stride))).ptrLoad();
                    lds_r.emitIter().addOffset(tid).ptrStore(a.add(bb2));
                    g.close();
                }
                b.barrier();
            }
            const ms = lds_r.emitIter().addOffset(b.constant(.i64, 0)).ptrLoad().div(b.constant(.f32, @as(f64, @floatFromInt(DV))));
            const r = b.rsqrt(ms.add(b.constant(.f32, eps)));
            const zv = args.z.emitIter().addOffset(vbase).addOffset(tid).ptrLoad();
            const sig = one.div(one.add(b.exp(zv.neg())));
            const nw = args.nw.emitIter().addOffset(tid).ptrLoad().to(.f32);
            args.normed.emitIter().addOffset(vbase).addOffset(tid).ptrStore(ot.mul(r).mul(nw).mul(sig));
        }
    };
    const r = S2.Kernel.call(
        .{ .S = S.z, .qh = qh.z, .kh = kh.z, .v = v.z, .beta = beta.z, .decay = decay.z, .z = z.z, .nw = norm_w.z },
        .{ .Sn = .init(.{ NV, DK, DV }, .f32), .normed = .init(.{ NV, DV }, .f32) },
        .{ .cfg = .{ .NV = NV }, .grid = .{ @intCast(NV), 1, 1 }, .threads = 128 },
    );
    return .{ .Snew = Tensor.fromZml(r.Sn), .normed = Tensor.fromZml(r.normed) };
}


/// Persistent PREFILL GatedDeltaNet recurrence (Sprint 12.9 megakernel).
/// ONE launch for all T tokens: grid NV heads x 128 threads (DV columns).
/// S[DK,DV] per head lives in REGISTERS (splat(DK) per thread = one DV column)
/// carried across the whole T loop — read from global ONCE, written ONCE.
/// Replaces stepN's 256-step unrolled recurrence that materializes the 2MiB S
/// tensor through global memory every token (~30GiB/chunk state traffic).
/// Per-token math identical to gdnRec (decode) => GREEDY32 bit-exact.
///   S      [NV,DK,DV] f32   qh/kh [T,NV,DK] f32 (l2-normed, head-repeated)
///   v/z    [T,NV,DV] f32    beta/decay [T,NV] f32   norm_w [DV] f16
/// Returns Snew[NV,DK,DV], normed[T,NV,DV] (ready for out_proj).
pub fn gdnRecPrefill(comptime DK: i64, comptime DV: i64, comptime eps: f64, NV: i64, NK: i64, T: i64, S: Tensor, qh: Tensor, kh: Tensor, v: Tensor, beta: Tensor, decay: Tensor, z: Tensor, norm_w: Tensor) struct { Snew: Tensor, normed: Tensor } {
    const S2 = struct {
        const Cfg = struct { NV: i64, NK: i64, T: i64 };
        const Kernel = fly.Kernel(Cfg, .{
            .name = "gdn_rec_prefill",
            .inputs = &.{ "S", "qh", "kh", "v", "beta", "decay", "z", "nw" },
            .outputs = &.{ "Sn", "normed" },
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            const nT = cfg.T;
            const args = Kernel.args(b);
            const fzero = b.constant(.f32, 0.0);
            const one = b.constant(.f32, 1.0);
            const tid = b.threadId(.x).to(.i64);
            const h = b.blockId(.x).to(.i64);
            const sbase = h.mul(DK * DV);
            // Compact q/k [T,NK,DK]: v-head h reads q/k-head h % NK (tiled GQA).
            const qbase = h.rem(cfg.NK).mul(DK);
            const vbase = h.mul(DV);
            const lds_k = b.sharedArray(.f32, DK, 16);
            const lds_q = b.sharedArray(.f32, DK, 16);
            const lds_r = b.sharedArray(.f32, DV, 16);
            const inv_sqrt_dv = b.constant(.f32, 1.0 / @sqrt(@as(f64, @floatFromInt(DV))));
            // Load S column into registers: sreg[dk] = S[h,dk,tid].
            var sreg0 = fzero.splat(DK);
            inline for (0..DK) |dk| {
                sreg0 = sreg0.insert(dk, args.S.emitIter().addOffset(sbase.add(dk * DV).add(tid)).ptrLoad());
            }
            var tloop = b.openFor(b.constant(.i64, 0), b.constant(.i64, nT), b.constant(.i64, 1), .{sreg0});
            {
                const t = tloop.iv;
                var sreg = tloop.carried[0];
                const tq = t.mul(cfg.NK * DK).add(qbase);
                const tv = t.mul(cfg.NV * DV).add(vbase);
                const tb = t.mul(cfg.NV).add(h);
                lds_k.emitIter().addOffset(tid).ptrStore(args.kh.emitIter().addOffset(tq).addOffset(tid).ptrLoad());
                lds_q.emitIter().addOffset(tid).ptrStore(args.qh.emitIter().addOffset(tq).addOffset(tid).ptrLoad());
                b.barrier();
                const beta_h = args.beta.emitIter().addOffset(tb).ptrLoad();
                const decay_h = args.decay.emitIter().addOffset(tb).ptrLoad();
                const v_t = args.v.emitIter().addOffset(tv).addOffset(tid).ptrLoad();
                // Pass 1: decay S, kv_mem = sum_dk S[dk]*k[dk].
                var kv = fzero;
                inline for (0..DK) |dk| {
                    const s = sreg.extract(dk).mul(decay_h);
                    kv = kv.add(s.mul(lds_k.emitIter().addOffset(dk).ptrLoad()));
                    sreg = sreg.insert(dk, s);
                }
                const delta = v_t.sub(kv).mul(beta_h);
                // Pass 2: S += k (x) delta; ot = sum_dk S[dk]*q[dk].
                var ot = fzero;
                inline for (0..DK) |dk| {
                    const s = sreg.extract(dk).add(lds_k.emitIter().addOffset(dk).ptrLoad().mul(delta));
                    sreg = sreg.insert(dk, s);
                    ot = ot.add(s.mul(lds_q.emitIter().addOffset(dk).ptrLoad()));
                }
                ot = ot.mul(inv_sqrt_dv);
                // Gated RMSNorm over DV via LDS tree (identical to gdnRec).
                lds_r.emitIter().addOffset(tid).ptrStore(ot.mul(ot));
                b.barrier();
                inline for (.{ 64, 32, 16, 8, 4, 2, 1 }) |stride| {
                    var g = b.openIf(tid.cmp(.lt, stride));
                    {
                        const a = lds_r.emitIter().addOffset(tid).ptrLoad();
                        const bb2 = lds_r.emitIter().addOffset(tid.add(@as(i64, stride))).ptrLoad();
                        lds_r.emitIter().addOffset(tid).ptrStore(a.add(bb2));
                        g.close();
                    }
                    b.barrier();
                }
                const ms = lds_r.emitIter().addOffset(b.constant(.i64, 0)).ptrLoad().div(b.constant(.f32, @as(f64, @floatFromInt(DV))));
                const r = b.rsqrt(ms.add(b.constant(.f32, eps)));
                const zv = args.z.emitIter().addOffset(tv).addOffset(tid).ptrLoad();
                const sig = one.div(one.add(b.exp(zv.neg())));
                const nw = args.nw.emitIter().addOffset(tid).ptrLoad().to(.f32);
                args.normed.emitIter().addOffset(tv).addOffset(tid).ptrStore(ot.mul(r).mul(nw).mul(sig));
                b.barrier();
                tloop.yield(.{sreg});
            }
            // Store final S column once.
            const sfin = tloop.results[0];
            inline for (0..DK) |dk| {
                args.Sn.emitIter().addOffset(sbase.add(dk * DV).add(tid)).ptrStore(sfin.extract(dk));
            }
        }
    };
    const r = S2.Kernel.call(
        .{ .S = S.z, .qh = qh.z, .kh = kh.z, .v = v.z, .beta = beta.z, .decay = decay.z, .z = z.z, .nw = norm_w.z },
        .{ .Sn = .init(.{ NV, DK, DV }, .f32), .normed = .init(.{ T, NV, DV }, .f32) },
        .{ .cfg = .{ .NV = NV, .NK = NK, .T = T }, .grid = .{ @intCast(NV), 1, 1 }, .threads = 128 },
    );
    return .{ .Snew = Tensor.fromZml(r.Sn), .normed = Tensor.fromZml(r.normed) };
}

/// Fused group-RMSNorm for hyper-connections (decode B=T=1). One CTA per
/// branch group: 256 threads x 8 elements, sequential squares + LDS tree,
/// normed = x * rsqrt(mean+eps) * w. Replaces the XLA square/sumAxis/scale/
/// add/rsqrt/mul/mul chain (~3 dispatches) with ONE launch, 80x/token.
///   hyper  [1, HC*H] f32   residual stream
///   nw     [HC*H]    f16   plain gain (converted in-kernel)
/// Returns normed[1, HC*H] f32.
pub fn hcNorm(comptime HC: i64, comptime H: i64, comptime eps: f64, hyper: Tensor, nw: Tensor) Tensor {
    const S = struct {
        const Cfg = struct {};
        const Kernel = fly.Kernel(Cfg, .{
            .name = "hc_norm_fused",
            .inputs = &.{ "x", "w" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            _ = cfg;
            const args = Kernel.args(b);
            const fzero = b.constant(.f32, 0.0);
            const tid = b.threadId(.x).to(.i64);
            const gbase = b.blockId(.x).to(.i64).mul(H);
            const lds_r = b.sharedArray(.f32, 256, 16);
            var sq = fzero;
            inline for (0..@divExact(H, 256)) |j| {
                const off = gbase.add(tid.mul(@divExact(H, 256))).add(@as(i64, @intCast(j)));
                const xv = args.x.emitIter().addOffset(off).ptrLoad();
                sq = sq.add(xv.mul(xv));
            }
            lds_r.emitIter().addOffset(tid).ptrStore(sq);
            b.barrier();
            inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
                var g = b.openIf(tid.cmp(.lt, stride));
                {
                    const a = lds_r.emitIter().addOffset(tid).ptrLoad();
                    const bb2 = lds_r.emitIter().addOffset(tid.add(@as(i64, stride))).ptrLoad();
                    lds_r.emitIter().addOffset(tid).ptrStore(a.add(bb2));
                    g.close();
                }
                b.barrier();
            }
            const ms = lds_r.emitIter().addOffset(b.constant(.i64, 0)).ptrLoad().div(b.constant(.f32, @as(f64, @floatFromInt(H))));
            const r = b.rsqrt(ms.add(b.constant(.f32, eps)));
            inline for (0..@divExact(H, 256)) |j| {
                const off = gbase.add(tid.mul(@divExact(H, 256))).add(@as(i64, @intCast(j)));
                const xv = args.x.emitIter().addOffset(off).ptrLoad();
                const wv = args.w.emitIter().addOffset(off).ptrLoad().to(.f32);
                args.y.emitIter().addOffset(off).ptrStore(xv.mul(r).mul(wv));
            }
        }
    };
    const y = S.Kernel.call(
        .{ .x = hyper.z, .w = nw.z },
        .{ .y = .init(.{ 1, HC * H }, .f32) },
        .{ .cfg = .{}, .grid = .{ HC, 1, 1 }, .threads = 256 },
    ).y;
    return Tensor.fromZml(y);
}

/// Fused hyper-connection output mix (decode B=T=1): sigmoid(m_up) * normed,
/// sum over HC branches, scale 1/HC. Feature-aligned tiles: 64 CTAs x 128
/// threads, wave = branch group, lane = feature. Replaces sigmoid + mul +
/// sumAxis + scale (~3 dispatches) with ONE launch, 80x/token.
///   m_up   [1, HC*H] f32   raw mix_up projection (pre-sigmoid)
///   normed [1, HC*H] f32   group-normalized residual
/// Returns mixed[1, H] f32.
pub fn hcMix(comptime HC: i64, comptime H: i64, m_up: Tensor, normed: Tensor) Tensor {
    const S = struct {
        const Cfg = struct {};
        const Kernel = fly.Kernel(Cfg, .{
            .name = "hc_mix_fused",
            .inputs = &.{ "m", "n" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            _ = cfg;
            const args = Kernel.args(b);
            const one = b.constant(.f32, 1.0);
            const tid = b.threadId(.x).to(.i64);
            const wave = tid.divUnsigned(32);
            const lane = tid.remUnsigned(32);
            const feature = b.blockId(.x).to(.i64).mul(32).add(lane);
            const row = wave.mul(H).add(feature);
            const mv = args.m.emitIter().addOffset(row).ptrLoad();
            const sig = one.div(one.add(b.exp(mv.neg())));
            const nv = args.n.emitIter().addOffset(row).ptrLoad();
            const lds_p = b.sharedArray(.f32, HC * 32, 16);
            lds_p.emitIter().addOffset(tid).ptrStore(sig.mul(nv));
            b.barrier();
            var emit = b.openIf(tid.cmp(.lt, 32));
            {
                var acc = lds_p.emitIter().addOffset(tid).ptrLoad();
                inline for (1..@intCast(HC)) |g| {
                    acc = acc.add(lds_p.emitIter().addOffset(tid.add(@as(i64, @intCast(g)) * 32)).ptrLoad());
                }
                args.y.emitIter().addOffset(feature).ptrStore(acc.mul(b.constant(.f32, 1.0 / @as(f64, @floatFromInt(HC)))));
                emit.close();
            }
        }
    };
    const y = S.Kernel.call(
        .{ .m = m_up.z, .n = normed.z },
        .{ .y = .init(.{ 1, H }, .f32) },
        .{ .cfg = .{}, .grid = .{ @divExact(H, 32), 1, 1 }, .threads = 128 },
    ).y;
    return Tensor.fromZml(y);
}



/// Prefill group-RMSNorm (T tokens): one CTA per (token, branch) row of H.
/// Same arithmetic as decode hcNorm (sequential 8-square sum + LDS tree),
/// norm_w indexed by branch only. hyper [T, HC*H] -> normed [T, HC*H].
pub fn hcNormPrefill(comptime HC: i64, comptime H: i64, comptime T: i64, comptime eps: f64, hyper: Tensor, nw: Tensor) Tensor {
    const S = struct {
        const Cfg = struct {};
        const Kernel = fly.Kernel(Cfg, .{
            .name = "hc_norm_prefill",
            .inputs = &.{ "x", "w" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            _ = cfg;
            const args = Kernel.args(b);
            const fzero = b.constant(.f32, 0.0);
            const tid = b.threadId(.x).to(.i64);
            const row = b.blockId(.x).to(.i64);
            const gbase = row.mul(H);
            const wbase = row.remUnsigned(HC).mul(H);
            const lds_r = b.sharedArray(.f32, 256, 16);
            var sq = fzero;
            inline for (0..@divExact(H, 256)) |j| {
                const off = gbase.add(tid.mul(@divExact(H, 256))).add(@as(i64, @intCast(j)));
                const xv = args.x.emitIter().addOffset(off).ptrLoad();
                sq = sq.add(xv.mul(xv));
            }
            lds_r.emitIter().addOffset(tid).ptrStore(sq);
            b.barrier();
            inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
                var g = b.openIf(tid.cmp(.lt, stride));
                {
                    const a = lds_r.emitIter().addOffset(tid).ptrLoad();
                    const bb2 = lds_r.emitIter().addOffset(tid.add(@as(i64, stride))).ptrLoad();
                    lds_r.emitIter().addOffset(tid).ptrStore(a.add(bb2));
                    g.close();
                }
                b.barrier();
            }
            const ms = lds_r.emitIter().addOffset(b.constant(.i64, 0)).ptrLoad().div(b.constant(.f32, @as(f64, @floatFromInt(H))));
            const r = b.rsqrt(ms.add(b.constant(.f32, eps)));
            inline for (0..@divExact(H, 256)) |j| {
                const i = tid.mul(@divExact(H, 256)).add(@as(i64, @intCast(j)));
                const xv = args.x.emitIter().addOffset(gbase.add(i)).ptrLoad();
                const wv = args.w.emitIter().addOffset(wbase.add(i)).ptrLoad().to(.f32);
                args.y.emitIter().addOffset(gbase.add(i)).ptrStore(xv.mul(r).mul(wv));
            }
        }
    };
    const y = S.Kernel.call(
        .{ .x = hyper.z, .w = nw.z },
        .{ .y = .init(.{ T, HC * H }, .f32) },
        .{ .cfg = .{}, .grid = .{ T * HC, 1, 1 }, .threads = 256 },
    ).y;
    return Tensor.fromZml(y);
}

/// Prefill HC output mix (T tokens): sigmoid(m_up)*normed summed over HC
/// branches, scale 1/HC. One thread per output (t,h); sequential branch add
/// matches decode hcMix order. No LDS. m_up/normed [T,HC*H] -> mixed [T,H].
pub fn hcMixPrefill(comptime HC: i64, comptime H: i64, comptime T: i64, m_up: Tensor, normed: Tensor) Tensor {
    const S = struct {
        const Cfg = struct {};
        const Kernel = fly.Kernel(Cfg, .{
            .name = "hc_mix_prefill",
            .inputs = &.{ "m", "n" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            _ = cfg;
            const args = Kernel.args(b);
            const one = b.constant(.f32, 1.0);
            const tid = b.threadId(.x).to(.i64);
            const t = b.blockId(.y).to(.i64);
            const h = b.blockId(.x).to(.i64).mul(256).add(tid);
            const base = t.mul(HC * H).add(h);
            const m0 = args.m.emitIter().addOffset(base).ptrLoad();
            const s0 = one.div(one.add(b.exp(m0.neg())));
            var acc = s0.mul(args.n.emitIter().addOffset(base).ptrLoad());
            inline for (1..@intCast(HC)) |g| {
                const idx = base.add(@as(i64, @intCast(g)) * H);
                const mv = args.m.emitIter().addOffset(idx).ptrLoad();
                const sig = one.div(one.add(b.exp(mv.neg())));
                acc = acc.add(sig.mul(args.n.emitIter().addOffset(idx).ptrLoad()));
            }
            args.y.emitIter().addOffset(t.mul(H).add(h)).ptrStore(acc.mul(b.constant(.f32, 1.0 / @as(f64, @floatFromInt(HC)))));
        }
    };
    const y = S.Kernel.call(
        .{ .m = m_up.z, .n = normed.z },
        .{ .y = .init(.{ T, H }, .f32) },
        .{ .cfg = .{}, .grid = .{ @divExact(H, 256), T, 1 }, .threads = 256 },
    ).y;
    return Tensor.fromZml(y);
}

/// Prefill conv(K-tap)+SiLU+q/k L2norm in ONE launch. One CTA per (token,
/// head): D threads = channels; sequential K-tap acc (matches the XLA add
/// chain), silu, then for q/k heads an LDS square-sum tree (strides 64..1) +
/// rsqrt(sum+eps) — l2norm semantics. v heads store silu only (the extra LDS
/// reduction is uniform-per-CTA and unused). Replaces ~15 dispatches/layer.
///   win [K-1+T, CD] f32  conv history ++ qkv projection (time-major)
///   cw  [CD, K] f32      depthwise conv weights
/// Returns qk [T, 2*NK, D] (l2-normalized; q heads then k heads), v [T, NV, D].
pub fn convQKNormPrefill(comptime K: i64, comptime NK: i64, comptime NV: i64, comptime D: i64, comptime T: i64, comptime eps: f64, win: Tensor, cw: Tensor) struct { qk: Tensor, v: Tensor } {
    const CD = (2 * NK + NV) * D;
    const S = struct {
        const Cfg = struct {};
        const Kernel = fly.Kernel(Cfg, .{
            .name = "conv_qknorm_prefill",
            .inputs = &.{ "win", "cw" },
            .outputs = &.{ "qk", "v" },
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            _ = cfg;
            const args = Kernel.args(b);
            const one = b.constant(.f32, 1.0);
            const tid = b.threadId(.x).to(.i64);
            const h = b.blockId(.x).to(.i64);
            const t = b.blockId(.y).to(.i64);
            const c = h.mul(D).add(tid);
            const w0 = args.cw.emitIter().addOffset(c.mul(K)).ptrLoad();
            const x0 = args.win.emitIter().addOffset(t.mul(CD).add(c)).ptrLoad();
            var conv = x0.mul(w0);
            inline for (1..@intCast(K)) |j| {
                const wj = args.cw.emitIter().addOffset(c.mul(K).add(@as(i64, @intCast(j)))).ptrLoad();
                const xj = args.win.emitIter().addOffset(t.add(@as(i64, @intCast(j))).mul(CD).add(c)).ptrLoad();
                conv = conv.add(xj.mul(wj));
            }
            const s = conv.mul(one.div(one.add(b.exp(conv.neg()))));
            const lds_r = b.sharedArray(.f32, 128, 16);
            lds_r.emitIter().addOffset(tid).ptrStore(s.mul(s));
            b.barrier();
            inline for (.{ 64, 32, 16, 8, 4, 2, 1 }) |stride| {
                var g = b.openIf(tid.cmp(.lt, stride));
                {
                    const a0 = lds_r.emitIter().addOffset(tid).ptrLoad();
                    const a1 = lds_r.emitIter().addOffset(tid.add(@as(i64, stride))).ptrLoad();
                    lds_r.emitIter().addOffset(tid).ptrStore(a0.add(a1));
                    g.close();
                }
                b.barrier();
            }
            const r = b.rsqrt(lds_r.emitIter().addOffset(b.constant(.i64, 0)).ptrLoad().add(b.constant(.f32, eps)));
            var gqk = b.openIf(h.cmp(.lt, 2 * NK));
            {
                args.qk.emitIter().addOffset(t.mul(2 * NK * D).add(h.mul(D)).add(tid)).ptrStore(s.mul(r));
                gqk.close();
            }
            var gv = b.openIf(h.cmp(.ge, 2 * NK));
            {
                args.v.emitIter().addOffset(t.mul(NV * D).add(h.sub(2 * NK).mul(D)).add(tid)).ptrStore(s);
                gv.close();
            }
        }
    };
    const res = S.Kernel.call(
        .{ .win = win.z, .cw = cw.z },
        .{ .qk = .init(.{ T, 2 * NK, D }, .f32), .v = .init(.{ T, NV, D }, .f32) },
        .{ .cfg = .{}, .grid = .{ 2 * NK + NV, T, 1 }, .threads = 128 },
    );
    return .{ .qk = Tensor.fromZml(res.qk), .v = Tensor.fromZml(res.v) };
}

/// Fused mix_down Q8_0 GEMV + split-K reduce + scale(1/HC) + SiLU (decode).
/// Virtual split-K-in-CTA: 32 CTAs x 128 threads, ch_local=tid/16, split=tid%16
/// (8 channels/CTA, 16 splits/channel). Each thread reproduces gemvSym's
/// KSPLIT=16 partial EXACTLY (16 groups sequential, same order); LDS left-fold
/// over the 16 partials replaces the XLA sumAxis dispatch. Weights stay packed.
///   x   [1, K]      f32   normed residual (K=HC*H=8192)
///   q   [N, K]      i8    mix_down codes (N=256)
///   sc  [N, K/32]   f16   scales
/// Returns hidden[1, N] f32 = SiLU(sumAxis(partials) * (1/HC)).
pub fn hcDown(comptime N: i64, comptime K: i64, comptime HC: i64, x: Tensor, q: Tensor, sc: Tensor) Tensor {
    comptime {
        if (@mod(N, 8) != 0) @compileError("hcDown: N must be multiple of 8");
        if (@mod(K, 512) != 0) @compileError("hcDown: K must be multiple of 512");
    }
    const S = struct {
        const Cfg = struct {};
        const Kernel = fly.Kernel(Cfg, .{
            .name = "hc_down_fused",
            .inputs = &.{ "x", "q", "sc" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            _ = cfg;
            const nG = @divExact(K, 32); // 256
            const splits = 16;
            const gps = @divExact(nG, splits); // 16 groups/split
            const rounds = @divExact(gps, 4); // 4
            const args = Kernel.args(b);
            const fzero = b.constant(.f32, 0.0);
            const one = b.constant(.f32, 1.0);
            const tid = b.threadId(.x).to(.i64);
            const block = b.blockId(.x).to(.i64);
            const ch_local = tid.divUnsigned(splits);
            const split = tid.remUnsigned(splits);
            const ch = block.mul(8).add(ch_local);
            const lds_w = b.sharedArray(.i8, 128 * 132, 16);
            const lds_x = b.sharedArray(.f32, splits * 132, 16);
            const lds_p = b.sharedArray(.f32, 128, 16);
            const load_row = tid.divUnsigned(8);
            const load_vec = tid.remUnsigned(8);
            const x_split0 = tid.divUnsigned(32);
            const x_vec = tid.remUnsigned(32);
            var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, rounds), b.constant(.i64, 1), .{fzero});
            {
                const round = loop.iv;
                inline for (0..8) |it| {
                    const owner = load_row.add(it * 16);
                    const owner_ch = owner.divUnsigned(splits);
                    const owner_split = owner.remUnsigned(splits);
                    const global_ch = block.mul(8).add(owner_ch);
                    const src_off = global_ch.mul(K).add(owner_split.mul(512)).add(round.mul(128)).add(load_vec.mul(16));
                    const dst_off = owner.mul(132).add(load_vec.mul(16));
                    lds_w.emitIter().addOffset(dst_off).view(fly.L(16, 1)).store(args.q.emitIter().addOffset(src_off).view(fly.L(16, 1)).load());
                }
                inline for (0..4) |it| {
                    const xs = x_split0.add(it * 4);
                    const src_off = xs.mul(512).add(round.mul(128)).add(x_vec.mul(4));
                    const dst_off = xs.mul(132).add(x_vec.mul(4));
                    lds_x.emitIter().addOffset(dst_off).view(fly.L(4, 1)).store(args.x.emitIter().addOffset(src_off).view(fly.L(4, 1)).load());
                }
                b.barrier();
                var acc = loop.carried[0];
                inline for (0..4) |u| {
                    const wv = lds_w.emitIter().addOffset(tid.mul(132)).addOffset(u * 32).view(fly.L(32, 1)).load().to(.f32);
                    const xv = lds_x.emitIter().addOffset(split.mul(132)).addOffset(u * 32).view(fly.L(32, 1)).load();
                    const scv = args.sc.emitIter().addOffset(ch.mul(nG)).addOffset(split.mul(gps)).addOffset(round.mul(4)).addOffset(u).ptrLoad().to(.f32);
                    acc = acc.add(scv.mul(wv.mul(xv).reduce(.add)));
                }
                b.barrier();
                loop.yield(.{acc});
            }
            lds_p.emitIter().addOffset(tid).ptrStore(loop.results[0]);
            b.barrier();
            var emit = b.openIf(tid.cmp(.lt, 8));
            {
                const pbase = tid.mul(splits);
                var sum = lds_p.emitIter().addOffset(pbase).ptrLoad();
                inline for (1..splits) |s| {
                    sum = sum.add(lds_p.emitIter().addOffset(pbase).addOffset(@as(i64, @intCast(s))).ptrLoad());
                }
                const t = sum.mul(b.constant(.f32, 1.0 / @as(f64, @floatFromInt(HC))));
                const sig = one.div(one.add(b.exp(t.neg())));
                args.y.emitIter().addOffset(block.mul(8)).addOffset(tid).ptrStore(t.mul(sig));
                emit.close();
            }
        }
    };
    const y = S.Kernel.call(
        .{ .x = x.z, .q = q.z, .sc = sc.z },
        .{ .y = .init(.{ 1, N }, .f32) },
        .{ .cfg = .{}, .grid = .{ @divExact(N, 8), 1, 1 }, .threads = 128 },
    ).y;
    return Tensor.fromZml(y);
}
