//! Sprint 12.4: flash attention for QSA (gfx1151 fly/MLIR, f16 WMMA).
//! Online softmax over 16-key blocks; no materialized S=QK^T, no
//! repeatInterleave of the KV cache (kv heads read directly), no
//! indexer-membership expansion (budget >= L => mask is exactly causal).
//! One kernel serves decode (N=1), spec (N=2), MTP catchup (N=32) and
//! chunked prefill stepN (N=256): query t attends keys j <= pos+t over the
//! FINAL KV cache -- identical to per-token causal snapshots.
//! Split-K over key blocks (grid.z) for small N; partial (O,m,l) merged
//! with XLA ops in fixed order (deterministic). O stored UNNORMALIZED so
//! fully-masked slices contribute exact zeros (no 0/0 NaN).
const std = @import("std");
const zml = @import("zml");
const fly = zml.kernel.fly;
const Tensor = @import("tensor.zig").Tensor;

/// Runtime-dims dispatch (hd must be 256: the QSA head dim).
pub fn attnDyn(B: i64, heads: i64, kv: i64, N: i64, hd: i64, L: i64, q: Tensor, k: Tensor, v: Tensor, pos: Tensor) Tensor {
    const pos1 = pos.reshape(.{1}); // scalar pos -> rank-1 memref for fly
    inline for (.{256}) |HD| {
        if (hd == HD) return attn(HD, B, heads, kv, N, L, q, k, v, pos1);
    }
    std.debug.panic("flash.attn: unsupported head_dim {d}", .{hd});
}

/// q [B,heads,N,hd], k/v [B,kv,L,hd] (f16 or f32), pos [1] i32.
/// Returns [B,N,heads*hd] f32. Causal: query t sees keys j <= pos+t.
pub fn attn(comptime hd: i64, B: i64, heads: i64, kv: i64, N: i64, L: i64, q: Tensor, k: Tensor, v: Tensor, pos: Tensor) Tensor {
    std.debug.assert(hd % 64 == 0 and @mod(heads, kv) == 0);
    const rep = @divExact(heads, kv);
    const nQT = @divTrunc(N + 15, 16);
    const nblk = @divTrunc(L + 15, 16);
    var KS: i64 = 1;
    while (KS < 8 and heads * nQT * KS < 128 and @mod(nblk, KS * 2) == 0) : (KS *= 2) {}
    const S = struct {
        const Cfg = struct { B: i64, heads: i64, kv: i64, N: i64, L: i64, KS: i64, rep: i64, blkPerKS: i64 };
        const Kernel = fly.Kernel(Cfg, .{
            .name = "qsa_flash_attn",
            .inputs = &.{ "q", "k", "v", "pos" },
            .outputs = &.{ "o", "m", "l" },
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            const nB = cfg.B;
            const nH = cfg.heads;
            const nKV = cfg.kv;
            const nN = cfg.N;
            const nL = cfg.L;
            const nRep = cfg.rep;
            const nBPK = cfg.blkPerKS;
            const args = Kernel.args(b);
            const tid = b.threadId(.x).to(.i64);
            const wave = tid.divUnsigned(32);
            const lane = tid.remUnsigned(32);
            const lane16 = lane.remUnsigned(16);
            const half = lane.divUnsigned(16);
            const head = b.blockId(.x).to(.i64).remUnsigned(nH);
            const qt = b.blockId(.x).to(.i64).divUnsigned(nH);
            const bb = b.blockId(.y).to(.i64);
            const ks = b.blockId(.z).to(.i64);
            const kvh = head.divUnsigned(nRep);
            const t0 = qt.mul(16);
            const posv = args.pos.emitIter().ptrLoad().to(.i64);
            const fzero = b.constant(.f32, 0.0);
            const fneg = b.constant(.f32, -1e30);
            const scale = b.constant(.f32, 1.0 / @sqrt(@as(f64, @floatFromInt(hd))));
            const atom = b.mmaAtom(fly.MmaFlavor.gfx11_wmma.atomType(b.ctx));
            const qbuf = b.sharedArray(.f16, 16 * 258, 16);
            const kbuf = b.sharedArray(.f16, 16 * 258, 16);
            const vbuf = b.sharedArray(.f16, hd * 18, 16);
            const sbuf = b.sharedArray(.f32, 4 * 256, 16);
            const pbuf = b.sharedArray(.f16, 16 * 18, 16);
            // Q staging (once): row=tid/8, chunk=tid%8, 32 elems/thread.
            {
                const row = tid.divUnsigned(8);
                const d0 = tid.remUnsigned(8).mul(32);
                const traw = t0.add(row);
                const t = traw.cmp(.lt, nN).select(traw, b.constant(.i64, nN - 1));
                const src = args.q.emitIter().addOffset(((bb.mul(nH).add(head)).mul(nN).add(t)).mul(hd).add(d0));
                const dst = qbuf.emitIter().addOffset(row.mul(258).add(d0));
                dst.view(fly.L(16, 1)).store(src.view(fly.L(16, 1)).load().to(.f16));
                dst.addOffset(16).view(fly.L(16, 1)).store(src.addOffset(16).view(fly.L(16, 1)).load().to(.f16));
            }
            b.barrier();
            const lo = ks.mul(nBPK);
            const ks_hi = lo.add(nBPK);
            const hi_causal = posv.add(t0).add(15).divUnsigned(16).add(1);
            const hi = hi_causal.cmp(.lt, ks_hi).select(hi_causal, ks_hi);
            var loop = b.openFor(lo, hi, b.constant(.i64, 1), .{ fzero.splat(32), fneg.splat(8), fzero.splat(8) });
            {
                const kb = loop.iv;
                const j0 = kb.mul(16);
                const kvbase = (bb.mul(nKV).add(kvh)).mul(nL);
                // K staging: 16 keys x hd, row=tid/8 chunk=tid%8.
                {
                    const jrow = tid.divUnsigned(8);
                    const d0 = tid.remUnsigned(8).mul(32);
                    const jraw = j0.add(jrow);
                    const j = jraw.cmp(.lt, nL).select(jraw, b.constant(.i64, nL - 1));
                    const src = args.k.emitIter().addOffset(kvbase.add(j).mul(hd).add(d0));
                    const dst = kbuf.emitIter().addOffset(jrow.mul(258).add(d0));
                    dst.view(fly.L(16, 1)).store(src.view(fly.L(16, 1)).load().to(.f16));
                    dst.addOffset(16).view(fly.L(16, 1)).store(src.addOffset(16).view(fly.L(16, 1)).load().to(.f16));
                }
                // V staging transposed [d][k]: k=tid%16, d0=(tid/16)*32.
                {
                    const krow = tid.remUnsigned(16);
                    const d0 = tid.divUnsigned(16).mul(32);
                    const jraw = j0.add(krow);
                    const j = jraw.cmp(.lt, nL).select(jraw, b.constant(.i64, nL - 1));
                    const src = args.v.emitIter().addOffset(kvbase.add(j).mul(hd).add(d0));
                    const vv = src.view(fly.L(32, 1)).load().to(.f16);
                    inline for (0..32) |i| {
                        vbuf.emitIter().addOffset(d0.add(i).mul(18).add(krow)).ptrStore(vv.extract(i));
                    }
                }
                b.barrier();
                // QK^T partial over hd slice [wave*64, +64): 4 k-steps.
                var sp = fzero.splat(8);
                inline for (0..4) |kst| {
                    const off = lane16.mul(258).add(wave.mul(64)).add(kst * 16);
                    const a = qbuf.emitIter().addOffset(off).view(fly.L(16, 1)).load();
                    const bf = kbuf.emitIter().addOffset(off).view(fly.L(16, 1)).load();
                    sp = b.mmaAtomCall(atom, a, bf, sp);
                }
                inline for (0..8) |vi| {
                    sbuf.emitIter().addOffset(wave.mul(256).add(half.add(vi * 2).mul(16)).add(lane16)).ptrStore(sp.extract(vi));
                }
                b.barrier();
                const m_old = loop.carried[1];
                const l_old = loop.carried[2];
                var o_new = loop.carried[0];
                var m_new = fzero.splat(8);
                var l_new = fzero.splat(8);
                var p_vec = fzero.splat(8);
                inline for (0..8) |vi| {
                    const qrow = half.add(vi * 2);
                    var sv = fzero;
                    inline for (0..4) |ww| {
                        sv = sv.add(sbuf.emitIter().addOffset(qrow.mul(16).add(lane16).add(ww * 256)).ptrLoad());
                    }
                    sv = sv.mul(scale);
                    const j = j0.add(lane16);
                    const lim = posv.add(t0).add(qrow);
                    sv = j.cmp(.lt, lim.add(1)).select(sv, fneg);
                    var mx = sv;
                    inline for (.{ 1, 2, 4, 8 }) |o| {
                        mx = mx.maximum(mx.shuffleXor(o, 32));
                    }
                    const mn = m_old.extract(vi).maximum(mx);
                    const alpha = b.exp(m_old.extract(vi).sub(mn));
                    var pv = b.exp(sv.sub(mn));
                    pv = sv.cmpf(.gt, b.constant(.f32, -1e29)).select(pv, fzero);
                    var ls = pv;
                    inline for (.{ 1, 2, 4, 8 }) |o| {
                        ls = ls.add(ls.shuffleXor(o, 32));
                    }
                    m_new = m_new.insert(vi, mn);
                    l_new = l_new.insert(vi, l_old.extract(vi).mul(alpha).add(ls));
                    p_vec = p_vec.insert(vi, pv);
                    inline for (0..4) |dt| {
                        o_new = o_new.insert(dt * 8 + vi, o_new.extract(dt * 8 + vi).mul(alpha));
                    }
                }
                inline for (0..8) |vi| {
                    pbuf.emitIter().addOffset(half.add(vi * 2).mul(18).add(lane16)).ptrStore(p_vec.extract(vi).to(.f16));
                }
                b.barrier();
                const a_p = pbuf.emitIter().addOffset(lane16.mul(18)).view(fly.L(16, 1)).load();
                inline for (0..4) |dt| {
                    const d = wave.mul(64).add(dt * 16).add(lane16);
                    const b_v = vbuf.emitIter().addOffset(d.mul(18)).view(fly.L(16, 1)).load();
                    var t8 = fzero.splat(8);
                    inline for (0..8) |vi| {
                        t8 = t8.insert(vi, o_new.extract(dt * 8 + vi));
                    }
                    const r8 = b.mmaAtomCall(atom, a_p, b_v, t8);
                    inline for (0..8) |vi| {
                        o_new = o_new.insert(dt * 8 + vi, r8.extract(vi));
                    }
                }
                b.barrier();
                loop.yield(.{ o_new, m_new, l_new });
            }
            const o_acc = loop.results[0];
            const m_f = loop.results[1];
            const l_f = loop.results[2];
            const obase = ((ks.mul(nB).add(bb)).mul(nH).add(head)).mul(nN);
            inline for (0..8) |vi| {
                const t = t0.add(half.add(vi * 2));
                var guard = b.openIf(t.cmp(.lt, nN));
                inline for (0..4) |dt| {
                    const d = wave.mul(64).add(dt * 16).add(lane16);
                    args.o.emitIter().addOffset(obase.add(t).mul(hd).add(d)).ptrStore(o_acc.extract(dt * 8 + vi));
                }
                args.m.emitIter().addOffset(obase.add(t)).ptrStore(m_f.extract(vi));
                args.l.emitIter().addOffset(obase.add(t)).ptrStore(l_f.extract(vi));
                guard.close();
            }
        }
    };
    const r = S.Kernel.call(
        .{ .q = q.z, .k = k.z, .v = v.z, .pos = pos.z },
        .{ .o = .init(.{ KS, B, heads, N, hd }, .f32), .m = .init(.{ KS, B, heads, N }, .f32), .l = .init(.{ KS, B, heads, N }, .f32) },
        .{ .cfg = .{ .B = B, .heads = heads, .kv = kv, .N = N, .L = L, .KS = KS, .rep = rep, .blkPerKS = @divExact(nblk, KS) }, .grid = .{ @intCast(heads * nQT), @intCast(B), @intCast(KS) }, .threads = 128 },
    );
    const o = Tensor.fromZml(r.o);
    const m = Tensor.fromZml(r.m);
    const l = Tensor.fromZml(r.l);
    const out = if (KS == 1) blk: {
        break :blk o.reshape(.{ B, heads, N, hd }).div(l.reshape(.{ B, heads, N, 1 }));
    } else blk: {
        const mstar = m.maxAxis(0); // [1,B,heads,N] keepdims
        const w = m.sub(mstar.reshape(.{ 1, B, heads, N })).exp(); // [KS,B,heads,N]
        const num = o.mul(w.reshape(.{ KS, B, heads, N, 1 })).sumAxis(0).reshape(.{ B, heads, N, hd });
        const den = l.mul(w).sumAxis(0).reshape(.{ B, heads, N, 1 });
        break :blk num.div(den);
    };
    return out.transpose(.{ 0, 2, 1, 3 }).reshape(.{ B, N, heads * hd });
}
