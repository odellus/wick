//! 11.11: fly-DSL integer-WMMA Q4_K MoE gate_up kernel for gfx1151 (RDNA3.5).
//! Clean reimplementation of the affine-int4 integer technique (BENCH §25):
//! activations Q8-quantized per group-of-32; Q4 nibbles unpacked to i8 in
//! registers; i8xi8->i32 WMMA per 16-K step; the affine min applied analytically
//! in the f32 accumulator via the activation group sum:
//!   y += xd * (sc * idot - mn * qsum).
//! No per-element float dequant, no f16 weight materialization. Weights stay
//! packed (0.5 B/wt + 0.125 B/wt scales). Optionally fuses silu(gate)*up.
const std = @import("std");
const zml = @import("zml");
const fly = zml.kernel.fly;
const Tensor = @import("tensor.zig").Tensor;

/// Q8-quantize x[E,M,K] (f16) per group-of-32 along K.
/// Returns xq[E,M,K] i8, xd[E,M,K/32] f32 (scale), xs[E,M,K/32] i32 (group sum).
pub fn quantize(E: i64, M: i64, K: i64, x: Tensor) struct { xq: Tensor, xd: Tensor, xs: Tensor } {
    const G = @divExact(K, 32);
    const S = struct {
        const Cfg = struct { E: i64, M: i64, K: i64 };
        const Kernel = fly.Kernel(Cfg, .{
            .name = "q8_quantize",
            .inputs = &.{"x"},
            .outputs = &.{ "xq", "xd", "xs" },
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            const nE = cfg.E;
            const nM = cfg.M;
            const nK = cfg.K;
            const nG = @divExact(nK, 32);
            const args = Kernel.args(b);
            const gid = b.blockId(.x).to(.i64).mul(256).add(b.threadId(.x).to(.i64));
            var guard = b.openIf(gid.cmpUnsigned(.lt, nE * nM * nG));
            {
                const g = gid.remUnsigned(nG);
                const row = gid.divUnsigned(nG);
                const base = row.mul(nK).add(g.mul(32));
                const xv = args.x.emitIter().addOffset(base).view(fly.L(32, 1)).load().to(.f32);
                const amax = xv.maximum(xv.neg()).reduce(.maxf);
                const d = amax.div(127.0);
                const d_safe = amax.cmpf(.gt, b.constant(.f32, 0.0)).select(d, b.constant(.f32, 1.0));
                const qf = xv.div(d_safe);
                const half32 = b.constant(.f32, 0.5).splat(32);
                const sign_half = qf.cmpf(.ge, b.constant(.f32, 0.0).splat(32)).select(half32, half32.neg());
                const qr = qf.add(sign_half).to(.i32);
                args.xq.emitIter().addOffset(base).view(fly.L(32, 1)).store(qr.to(.i8));
                const so = row.mul(nG).add(g);
                args.xd.emitIter().addOffset(so).ptrStore(d);
                args.xs.emitIter().addOffset(so).ptrStore(qr.reduce(.add));
                guard.close();
            }
        }
    };
    const r = S.Kernel.call(
        .{ .x = x.z },
        .{ .xq = .init(.{ E, M, K }, .i8), .xd = .init(.{ E, M, G }, .f32), .xs = .init(.{ E, M, G }, .i32) },
        .{ .cfg = .{ .E = E, .M = M, .K = K }, .grid = .{ @intCast(@divTrunc(E * M * G + 255, 256)), 1, 1 }, .threads = 256 },
    );
    return .{ .xq = Tensor.fromZml(r.xq), .xd = Tensor.fromZml(r.xd), .xs = Tensor.fromZml(r.xs) };
}

/// Q4_K gate_up expert GEMM with integer WMMA + affine correction.
/// xq[E,M,K] i8, xd[E,M,K/32] f32, xs[E,M,K/32] i32 (from `quantize`);
/// q[E,2I,K/2] i8 packed nibbles (low=even k), sc/mn[E,2I,K/32] f16.
/// fuse=false: y[E,M,2I] f16 (gate rows 0..I, up rows I..2I), drop-in for affine.batched.
/// fuse=true:  y[E,M,I] f16 = silu(gate)*up.
const interleave16 = blk: {
    var a: [16]i64 = undefined;
    for (0..8) |i| { a[2 * i] = i; a[2 * i + 1] = 8 + i; }
    break :blk a;
};
const GU_UNROLL = 8;
/// Combined gate+up accumulation with COALESCED cooperative weight LDS staging
/// (Sprint 12.1). Per 256-K block, all 128 threads cooperatively load the
/// 128-channel x 128B packed-weight tile from global in a coalesced pattern
/// (consecutive threads -> consecutive 16B along K within a channel row), then
/// store it transposed to LDS [g][ks][chan][8B] so each lane's WMMA A-fragment
/// read is conflict-free. No per-lane strided global loads, no ds_bpermute.
/// A = weights (M = channel), B = activations (N = token). Affine correction:
/// one dx/qsum per lane + per-row scales via shuffle.
fn accBoth(b: *fly.Builder, args: anytype, atom: fly.Value, lds_xq: fly.Value, lds_xd: fly.Value, lds_xs: fly.Value, lds_w: fly.Value, block_base: fly.Value, sc_row_g: fly.Value, sc_row_u: fly.Value, token_base: fly.Value, lane16: fly.Value, half: fly.Value, wave: fly.Value, e: fly.Value, comptime M: i64, comptime G: i64, comptime I: i64, comptime K: i64) struct { gate: fly.Value, up: fly.Value } {
    const fzero = b.constant(.f32, 0.0);
    const izero = b.constant(.i32, 0);
    const tid = b.threadId(.x).to(.i64);
    const st_gl = tid.divUnsigned(16);
    const st_tok = tid.remUnsigned(16);
    const w_lc = tid.divUnsigned(8);
    const w_g = tid.remUnsigned(8);
    const N = 2 * I;
    const KH = @divExact(K, 2);
    var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, G), b.constant(.i64, GU_UNROLL), .{ fzero.splat(8), fzero.splat(8) });
    {
        const g0 = loop.iv;
        var gate = loop.carried[0];
        var up = loop.carried[1];
        inline for (0..8) |it| {
            const lc = w_lc.add(it * 16);
            const is_gate = lc.cmp(.lt, 64);
            const c = is_gate.select(block_base.add(lc), block_base.add(I).add(lc).sub(64));
            const qrow = e.mul(N).add(c).mul(KH);
            const src = args.q.emitIter().addOffset(qrow.add(g0.add(w_g).mul(16)));
            const dst_base = w_g.mul(2 * 129 * 8).add(lc.mul(8));
            lds_w.emitIter().addOffset(dst_base).view(fly.L(8, 1)).store(src.view(fly.L(8, 1)).load());
            lds_w.emitIter().addOffset(dst_base.add(129 * 8)).view(fly.L(8, 1)).store(src.addOffset(8).view(fly.L(8, 1)).load());
        }
        {
            const row = e.mul(M).add(token_base).add(st_tok);
            const g = g0.add(st_gl);
            const src = args.xq.emitIter().addOffset(row.mul(G * 32).add(g.mul(32)));
            const dst = lds_xq.emitIter().addOffset(st_gl.mul(512).add(st_tok.mul(16)));
            dst.view(fly.L(16, 1)).store(src.view(fly.L(16, 1)).load());
            dst.addOffset(256).view(fly.L(16, 1)).store(src.addOffset(16).view(fly.L(16, 1)).load());
            const so = row.mul(G).add(g);
            lds_xd.emitIter().addOffset(st_gl.mul(16).add(st_tok)).ptrStore(args.xd.emitIter().addOffset(so).ptrLoad());
            lds_xs.emitIter().addOffset(st_gl.mul(16).add(st_tok)).ptrStore(args.xs.emitIter().addOffset(so).ptrLoad());
        }
        b.barrier();
        const lc_g = wave.mul(16).add(lane16);
        const lc_u = lc_g.add(64);
        // 13.4 VecG: one 16B load per lane covers all GU_UNROLL groups of its
        // channel (sc[channel, g0..g0+7] contiguous) — 4 b128 vs 32 scalar
        // loads per block. Same line reuse, same shuffles, exact values.
        const scg8 = args.sc.emitIter().addOffset(sc_row_g.add(g0)).view(fly.L(GU_UNROLL, 1)).load();
        const mng8 = args.mn.emitIter().addOffset(sc_row_g.add(g0)).view(fly.L(GU_UNROLL, 1)).load();
        const scu8 = args.sc.emitIter().addOffset(sc_row_u.add(g0)).view(fly.L(GU_UNROLL, 1)).load();
        const mnu8 = args.mn.emitIter().addOffset(sc_row_u.add(g0)).view(fly.L(GU_UNROLL, 1)).load();
        inline for (0..GU_UNROLL) |u| {
            const dx = lds_xd.emitIter().addOffset(u * 16).addOffset(lane16).ptrLoad();
            const qs = lds_xs.emitIter().addOffset(u * 16).addOffset(lane16).ptrLoad().to(.f32);
            const scg_own = scg8.extract(u).to(.f32);
            const mng_own = mng8.extract(u).to(.f32);
            const scu_own = scu8.extract(u).to(.f32);
            const mnu_own = mnu8.extract(u).to(.f32);
            var scg_v = fzero.splat(8);
            var mng_v = fzero.splat(8);
            var scu_v = fzero.splat(8);
            var mnu_v = fzero.splat(8);
            inline for (0..8) |i| {
                scg_v = scg_v.insert(i, scg_own.shuffle(.idx, half.add(2 * i).to(.i32), 32));
                mng_v = mng_v.insert(i, mng_own.shuffle(.idx, half.add(2 * i).to(.i32), 32));
                scu_v = scu_v.insert(i, scu_own.shuffle(.idx, half.add(2 * i).to(.i32), 32));
                mnu_v = mnu_v.insert(i, mnu_own.shuffle(.idx, half.add(2 * i).to(.i32), 32));
            }
            var ig = izero.splat(8);
            var iu = izero.splat(8);
            inline for (0..2) |ks| {
                const a_g = weightFragLds(lds_w, u, ks, lc_g);
                const a_u = weightFragLds(lds_w, u, ks, lc_u);
                const b_frag = lds_xq.emitIter().addOffset((u * 2 + ks) * 256).addOffset(lane16.mul(16)).view(fly.L(16, 1)).load();
                ig = b.mmaAtomCall(atom, a_g, b_frag, ig);
                iu = b.mmaAtomCall(atom, a_u, b_frag, iu);
            }
            // WICK_GU_PROBE (diagnostic, breaks quality): d=dot-only,
            // n=no-min, l=lane-local-meta (no shuffles), f=full (default).
            const pm: u8 = if (std.c.getenv("WICK_GU_PROBE")) |p| p[0] else 'f';
            if (pm == 'd') {
                gate = gate.add(ig.to(.f32));
                up = up.add(iu.to(.f32));
            } else if (pm == 'n') {
                gate = gate.add(scg_v.mul(ig.to(.f32)).mul(dx));
                up = up.add(scu_v.mul(iu.to(.f32)).mul(dx));
            } else if (pm == 'l') {
                gate = gate.add(scg_own.splat(8).mul(ig.to(.f32)).sub(mng_own.splat(8).mul(qs)).mul(dx));
                up = up.add(scu_own.splat(8).mul(iu.to(.f32)).sub(mnu_own.splat(8).mul(qs)).mul(dx));
            } else {
                gate = gate.add(scg_v.mul(ig.to(.f32)).sub(mng_v.mul(qs)).mul(dx));
                up = up.add(scu_v.mul(iu.to(.f32)).sub(mnu_v.mul(qs)).mul(dx));
            }
        }
        b.barrier();
        loop.yield(.{ gate, up });
    }
    return .{ .gate = loop.results[0], .up = loop.results[1] };
}

/// One 16-code i8 weight fragment (A operand, K-step ks of group g) read from
/// the transposed LDS tile [g][ks][chan][8B]. Conflict-free: lanes 0..15 read
/// consecutive channels (8B stride -> 32 distinct banks); lanes 16..31 broadcast.
fn weightFragLds(lds_w: fly.Value, comptime g: i64, comptime ks: i64, lc: fly.Value) fly.Value {
    const off = (g * 2 + ks) * 129 * 8;
    const bytes8 = lds_w.emitIter().addOffset(off).addOffset(lc.mul(8)).view(fly.L(8, 1)).load();
    return bytes8.bitAnd(15).shuffleVector(bytes8.shrU(4).bitAnd(15), &interleave16);
}

pub fn gateUp(comptime E: i64, comptime M: i64, comptime I: i64, comptime K: i64, comptime fuse: bool, xq: Tensor, xd: Tensor, xs: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const G = @divExact(K, 32);
    const N = 2 * I;
    const S = struct {
        const Cfg = struct {};
        const Kernel = fly.Kernel(Cfg, .{
            .name = "q4k_gu_i8wmma",
            .inputs = &.{ "xq", "xd", "xs", "q", "sc", "mn" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            _ = cfg;
            const args = Kernel.args(b);
            const tid = b.threadId(.x).to(.i64);
            const wave = tid.divUnsigned(32);
            const lane = tid.remUnsigned(32);
            const lane16 = lane.remUnsigned(16);
            const half = lane.divUnsigned(16);
            const e = b.blockId(.z).to(.i64);
            const block_base = b.blockId(.x).to(.i64).mul(64);
            const chan_base = block_base.add(wave.mul(16));
            const chan = chan_base.add(lane16);
            const up_chan = chan.add(I);
            const token_base = b.blockId(.y).to(.i64).mul(16);
            const sc_row = e.mul(N).add(chan).mul(G);
            const sc_row_u = e.mul(N).add(up_chan).mul(G);
            const atom = b.mmaAtom(fly.MmaFlavor.gfx11_wmma_i8.atomType(b.ctx));
            const lds_xq = b.sharedArray(.i8, 8 * 2 * 16 * 16, 16);
            const lds_xd = b.sharedArray(.f32, 8 * 16, 16);
            const lds_xs = b.sharedArray(.i32, 8 * 16, 16);
            const lds_w = b.sharedArray(.i8, 8 * 2 * 129 * 8, 16);
            const r2 = accBoth(b, args, atom, lds_xq, lds_xd, lds_xs, lds_w, block_base, sc_row, sc_row_u, token_base, lane16, half, wave, e, M, G, I, K);
            const gate = r2.gate;
            const up = r2.up;
            inline for (0..8) |v| {
                const tok = token_base.add(lane16);
                const ch = chan_base.add(v * 2).add(half);
                const row = e.mul(M).add(tok);
                if (fuse) {
                    const gv = gate.extract(v);
                    const sig = b.constant(.f32, 1.0).div(b.constant(.f32, 1.0).add(b.exp(gv.neg())));
                    args.y.emitIter().addOffset(row.mul(I).add(ch)).ptrStore(gv.mul(sig).mul(up.extract(v)).to(.f16));
                } else {
                    args.y.emitIter().addOffset(row.mul(N).add(ch)).ptrStore(gate.extract(v).to(.f16));
                    args.y.emitIter().addOffset(row.mul(N).add(ch).add(I)).ptrStore(up.extract(v).to(.f16));
                }
            }
        }
    };
    const out_dims = if (fuse) .{ E, M, I } else .{ E, M, N };
    const y = S.Kernel.call(
        .{ .xq = xq.z, .xd = xd.z, .xs = xs.z, .q = q.z, .sc = sc.z, .mn = mn.z },
        .{ .y = .init(out_dims, .f16) },
        .{ .cfg = .{}, .grid = .{ @divExact(I, 64), @divExact(M, 16), @intCast(E) }, .threads = 128 },
    ).y;
    return Tensor.fromZml(y);
}

const frag_lo8 = blk: {
    var a: [8]i64 = undefined;
    for (0..8) |i| a[i] = @intCast(i);
    break :blk a;
};
const frag_hi8 = blk: {
    var a: [8]i64 = undefined;
    for (0..8) |i| a[i] = @intCast(i + 8);
    break :blk a;
};
const concat16 = blk: {
    var a: [16]i64 = undefined;
    for (0..16) |i| a[i] = @intCast(i);
    break :blk a;
};

/// 13.3b: host prepack of ONE expert's gu Q4 weights [2I,K/2] (even/odd
/// nibbles) into the fragment-native direct-global layout [I/64,G,4,2,16,16]:
/// [block][g][wave][side][lane][16B]. K-separated nibbles (byte j = q[j]|q[j+8]<<4
/// per 16-code K-step) so fragment construction is contiguous concat, no interleave.
/// Pure permutation of the same Q4 codes — bit-exact weights.
pub fn packWeightsExpert(out: []u8, src: []const u8, I: usize, K: usize) void {
    const G = K / 32;
    const B = I / 64;
    const KH = K / 2;
    for (0..B) |blk| {
        for (0..G) |g| {
            for (0..4) |w| {
                for (0..2) |side| {
                    for (0..16) |lane| {
                        const c = blk * 64 + w * 16 + lane + side * I;
                        const in = src[c * KH + g * 16 ..][0..16];
                        const dst_off = (((blk * G + g) * 4 + w) * 2 + side) * 256 + lane * 16;
                        for (0..2) |ks| {
                            for (0..8) |j| {
                                const k = ks * 16 + j;
                                const lo = (in[k / 2] >> @as(u3, @intCast((k % 2) * 4))) & 15;
                                const hi = (in[(k + 8) / 2] >> @as(u3, @intCast(((k + 8) % 2) * 4))) & 15;
                                out[dst_off + ks * 8 + j] = lo | (hi << 4);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// 13.6: single-sided fragment-native pack for a dense [N,K] Q4_K matrix.
/// src[N,K/2] adjacent-k nibbles (q4kAffine output) -> out[N/64,K/32,4,1,16,16].
/// Byte-identical to the gate side of packWeightsExpert (no up side).
pub fn packWeightsDense(out: []u8, src: []const u8, N: usize, K: usize) void {
    std.debug.assert(N % 64 == 0 and K % 32 == 0);
    std.debug.assert(src.len == N * (K / 2) and out.len == src.len);
    const G = K / 32;
    const B = N / 64;
    const KH = K / 2;
    for (0..B) |blk| {
        for (0..G) |g| {
            for (0..4) |w| {
                for (0..16) |lane| {
                    const c = blk * 64 + w * 16 + lane;
                    const in = src[c * KH + g * 16 ..][0..16];
                    const dst_off = ((blk * G + g) * 4 + w) * 256 + lane * 16;
                    for (0..2) |ks| {
                        for (0..8) |j| {
                            const k = ks * 16 + j;
                            const lo = (in[k / 2] >> @as(u3, @intCast((k % 2) * 4))) & 15;
                            const hi = (in[(k + 8) / 2] >> @as(u3, @intCast(((k + 8) % 2) * 4))) & 15;
                            out[dst_off + ks * 8 + j] = lo | (hi << 4);
                        }
                    }
                }
            }
        }
    }
}

/// 13.3b: A-fragment from a 16B K-separated packed group (both K-steps).
fn weightFragPacked(packed16: fly.Value, comptime ks: i64) fly.Value {
    const bytes8 = if (ks == 0) packed16.shuffleVector(packed16, &frag_lo8) else packed16.shuffleVector(packed16, &frag_hi8);
    return bytes8.bitAnd(15).shuffleVector(bytes8.shrU(4).bitAnd(15), &concat16);
}

/// 13.3b: accBoth with direct-global fragment-native weights (no weight LDS,
/// no cooperative staging, no interleave). Activation staging + VecG metadata
/// + affine correction unchanged from accBoth.
/// P3-U4 (Astra #9): register-prefetch the entire GU_P_U-group weight tile so
/// multiple independent global loads are in flight (vs P1 load-right-before-WMMA
/// which serializes global latency with compute). U=4 keeps packed-weight VGPR
/// cost ~32/lane; staging uses the first U*16 threads, barrier outside the guard.
const GU_P_U: i64 = 4;
fn accBothP(b: *fly.Builder, args: anytype, atom: fly.Value, lds_xq: fly.Value, lds_xd: fly.Value, lds_xs: fly.Value, sc_row_g: fly.Value, sc_row_u: fly.Value, token_base: fly.Value, lane16: fly.Value, half: fly.Value, wave: fly.Value, e: fly.Value, blk: fly.Value, comptime M: i64, comptime G: i64, comptime I: i64) struct { gate: fly.Value, up: fly.Value } {
    const fzero = b.constant(.f32, 0.0);
    const izero = b.constant(.i32, 0);
    const tid = b.threadId(.x).to(.i64);
    const st_gl = tid.divUnsigned(16);
    const st_tok = tid.remUnsigned(16);
    const qp_block = e.mul(@divExact(I, 64)).add(blk).mul(G);
    const qp_local = wave.mul(512).add(lane16.mul(16));
    var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, G), b.constant(.i64, GU_P_U), .{ fzero.splat(8), fzero.splat(8) });
    {
        const g0 = loop.iv;
        var gate = loop.carried[0];
        var up = loop.carried[1];
        var stg = b.openIf(st_gl.cmp(.lt, GU_P_U));
        {
            const row = e.mul(M).add(token_base).add(st_tok);
            const g = g0.add(st_gl);
            const src = args.xq.emitIter().addOffset(row.mul(G * 32).add(g.mul(32)));
            const dst = lds_xq.emitIter().addOffset(st_gl.mul(512).add(st_tok.mul(16)));
            dst.view(fly.L(16, 1)).store(src.view(fly.L(16, 1)).load());
            dst.addOffset(256).view(fly.L(16, 1)).store(src.addOffset(16).view(fly.L(16, 1)).load());
            const so = row.mul(G).add(g);
            lds_xd.emitIter().addOffset(st_gl.mul(16).add(st_tok)).ptrStore(args.xd.emitIter().addOffset(so).ptrLoad());
            lds_xs.emitIter().addOffset(st_gl.mul(16).add(st_tok)).ptrStore(args.xs.emitIter().addOffset(so).ptrLoad());
            stg.close();
        }
        b.barrier();
        // P3: prefetch the whole tile's packed gate/up weights up front.
        var pg: [GU_P_U]fly.Value = undefined;
        var pu: [GU_P_U]fly.Value = undefined;
        inline for (0..GU_P_U) |u| {
            const off = qp_block.add(g0.add(u)).mul(2048).add(qp_local);
            pg[u] = args.qp.emitIter().addOffset(off).view(fly.L(16, 1)).load();
            pu[u] = args.qp.emitIter().addOffset(off.add(256)).view(fly.L(16, 1)).load();
        }
        const scg8 = args.sc.emitIter().addOffset(sc_row_g.add(g0)).view(fly.L(GU_P_U, 1)).load();
        const mng8 = args.mn.emitIter().addOffset(sc_row_g.add(g0)).view(fly.L(GU_P_U, 1)).load();
        const scu8 = args.sc.emitIter().addOffset(sc_row_u.add(g0)).view(fly.L(GU_P_U, 1)).load();
        const mnu8 = args.mn.emitIter().addOffset(sc_row_u.add(g0)).view(fly.L(GU_P_U, 1)).load();
        inline for (0..GU_P_U) |u| {
            const dx = lds_xd.emitIter().addOffset(u * 16).addOffset(lane16).ptrLoad();
            const qs = lds_xs.emitIter().addOffset(u * 16).addOffset(lane16).ptrLoad().to(.f32);
            const scg_own = scg8.extract(u).to(.f32);
            const mng_own = mng8.extract(u).to(.f32);
            const scu_own = scu8.extract(u).to(.f32);
            const mnu_own = mnu8.extract(u).to(.f32);
            var scg_v = fzero.splat(8);
            var mng_v = fzero.splat(8);
            var scu_v = fzero.splat(8);
            var mnu_v = fzero.splat(8);
            inline for (0..8) |i| {
                scg_v = scg_v.insert(i, scg_own.shuffle(.idx, half.add(2 * i).to(.i32), 32));
                mng_v = mng_v.insert(i, mng_own.shuffle(.idx, half.add(2 * i).to(.i32), 32));
                scu_v = scu_v.insert(i, scu_own.shuffle(.idx, half.add(2 * i).to(.i32), 32));
                mnu_v = mnu_v.insert(i, mnu_own.shuffle(.idx, half.add(2 * i).to(.i32), 32));
            }
            var ig = izero.splat(8);
            var iu = izero.splat(8);
            inline for (0..2) |ks| {
                const a_g = weightFragPacked(pg[u], ks);
                const a_u = weightFragPacked(pu[u], ks);
                const b_frag = lds_xq.emitIter().addOffset((u * 2 + ks) * 256).addOffset(lane16.mul(16)).view(fly.L(16, 1)).load();
                ig = b.mmaAtomCall(atom, a_g, b_frag, ig);
                iu = b.mmaAtomCall(atom, a_u, b_frag, iu);
            }
            gate = gate.add(scg_v.mul(ig.to(.f32)).sub(mng_v.mul(qs)).mul(dx));
            up = up.add(scu_v.mul(iu.to(.f32)).sub(mnu_v.mul(qs)).mul(dx));
        }
        b.barrier();
        loop.yield(.{ gate, up });
    }
    return .{ .gate = loop.results[0], .up = loop.results[1] };
}

/// 13.3b: gateUp with fragment-native direct-global Q4 weights (qp). Drop-in
/// for gateUp but qp[E,I/64,K/32,4,2,16,16] u8 (packWeightsExpert) replaces q.
pub fn gateUpP(comptime E: i64, comptime M: i64, comptime I: i64, comptime K: i64, comptime fuse: bool, xq: Tensor, xd: Tensor, xs: Tensor, qp: Tensor, sc: Tensor, mn: Tensor) Tensor {
    const G = @divExact(K, 32);
    const N = 2 * I;
    const S = struct {
        const Cfg = struct {};
        const Kernel = fly.Kernel(Cfg, .{
            .name = "q4k_gu_i8wmma_p",
            .inputs = &.{ "xq", "xd", "xs", "qp", "sc", "mn" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            _ = cfg;
            const args = Kernel.args(b);
            const tid = b.threadId(.x).to(.i64);
            const wave = tid.divUnsigned(32);
            const lane = tid.remUnsigned(32);
            const lane16 = lane.remUnsigned(16);
            const half = lane.divUnsigned(16);
            const e = b.blockId(.z).to(.i64);
            const blk = b.blockId(.x).to(.i64);
            const chan_base = blk.mul(64).add(wave.mul(16));
            const chan = chan_base.add(lane16);
            const up_chan = chan.add(I);
            const token_base = b.blockId(.y).to(.i64).mul(16);
            const sc_row = e.mul(N).add(chan).mul(G);
            const sc_row_u = e.mul(N).add(up_chan).mul(G);
            const atom = b.mmaAtom(fly.MmaFlavor.gfx11_wmma_i8.atomType(b.ctx));
            const lds_xq = b.sharedArray(.i8, GU_P_U * 2 * 16 * 16, 16);
            const lds_xd = b.sharedArray(.f32, GU_P_U * 16, 16);
            const lds_xs = b.sharedArray(.i32, GU_P_U * 16, 16);
            const r2 = accBothP(b, args, atom, lds_xq, lds_xd, lds_xs, sc_row, sc_row_u, token_base, lane16, half, wave, e, blk, M, G, I);
            const gate = r2.gate;
            const up = r2.up;
            inline for (0..8) |v| {
                const tok = token_base.add(lane16);
                const ch = chan_base.add(v * 2).add(half);
                const row = e.mul(M).add(tok);
                if (fuse) {
                    const gv = gate.extract(v);
                    const sig = b.constant(.f32, 1.0).div(b.constant(.f32, 1.0).add(b.exp(gv.neg())));
                    args.y.emitIter().addOffset(row.mul(I).add(ch)).ptrStore(gv.mul(sig).mul(up.extract(v)).to(.f16));
                } else {
                    args.y.emitIter().addOffset(row.mul(N).add(ch)).ptrStore(gate.extract(v).to(.f16));
                    args.y.emitIter().addOffset(row.mul(N).add(ch).add(I)).ptrStore(up.extract(v).to(.f16));
                }
            }
        }
    };
    const out_dims = if (fuse) .{ E, M, I } else .{ E, M, N };
    const y = S.Kernel.call(
        .{ .xq = xq.z, .xd = xd.z, .xs = xs.z, .qp = qp.z, .sc = sc.z, .mn = mn.z },
        .{ .y = .init(out_dims, .f16) },
        .{ .cfg = .{}, .grid = .{ @divExact(I, 64), @divExact(M, 16), @intCast(E) }, .threads = 128 },
    ).y;
    return Tensor.fromZml(y);
}


/// 13.6: native dense affine Q4_K GEMM (single projection, no gate/up, no silu).
/// qp[N/64,K/32,4,1,16,16] u8, sc/mn[N,K/32] f16; xq[M,K] i8, xd[M,K/32] f32,
/// xs[M,K/32] i32 (from quantize). y[M,N] f16 = sum_g xd*(sc*idot - mn*qsum).
/// Single-sided specialization of accBothP (P3-U4 prefetch, VecG metadata).
/// Supports any M>=1 incl decode M=1 (token rows clamped, output masked).
pub fn gemmAffP(M: i64, N: i64, K: i64, xq: Tensor, xd: Tensor, xs: Tensor, qp: Tensor, sc: Tensor, mn: Tensor) Tensor {
    std.debug.assert(M >= 1 and N > 0 and K > 0);
    std.debug.assert(@rem(N, 64) == 0 and @rem(K, 256) == 0);
    const U = GU_P_U;
    const S = struct {
        const Cfg = struct { M: i64, N: i64, K: i64 };
        const Kernel = fly.Kernel(Cfg, .{
            .name = "q4k_dense_aff_i8wmma_p",
            .inputs = &.{ "xq", "xd", "xs", "qp", "sc", "mn" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            const nM = cfg.M;
            const nN = cfg.N;
            const nK = cfg.K;
            const nG = @divExact(nK, 32);
            const args = Kernel.args(b);
            const fzero = b.constant(.f32, 0.0);
            const izero = b.constant(.i32, 0);
            const tid = b.threadId(.x).to(.i64);
            const wave = tid.divUnsigned(32);
            const lane = tid.remUnsigned(32);
            const lane16 = lane.remUnsigned(16);
            const half = lane.divUnsigned(16);
            const blk = b.blockId(.x).to(.i64);
            const token_base = b.blockId(.y).to(.i64).mul(16);
            const chan_base = blk.mul(64).add(wave.mul(16));
            const chan = chan_base.add(lane16);
            const st_gl = tid.divUnsigned(16);
            const st_tok = tid.remUnsigned(16);
            const qp_block = blk.mul(nG);
            const qp_local = wave.mul(256).add(lane16.mul(16));
            const sc_row = chan.mul(nG);
            const atom = b.mmaAtom(fly.MmaFlavor.gfx11_wmma_i8.atomType(b.ctx));
            const lds_xq = b.sharedArray(.i8, U * 2 * 16 * 16, 16);
            const lds_xd = b.sharedArray(.f32, U * 16, 16);
            const lds_xs = b.sharedArray(.i32, U * 16, 16);
            var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, nG), b.constant(.i64, U), .{fzero.splat(8)});
            {
                const g0 = loop.iv;
                var acc = loop.carried[0];
                var stg = b.openIf(st_gl.cmp(.lt, U));
                {
                    const row_raw = token_base.add(st_tok);
                    const row = row_raw.cmp(.lt, nM).select(row_raw, b.constant(.i64, nM - 1));
                    const g = g0.add(st_gl);
                    const src = args.xq.emitIter().addOffset(row.mul(nK).add(g.mul(32)));
                    const dst = lds_xq.emitIter().addOffset(st_gl.mul(512).add(st_tok.mul(16)));
                    dst.view(fly.L(16, 1)).store(src.view(fly.L(16, 1)).load());
                    dst.addOffset(256).view(fly.L(16, 1)).store(src.addOffset(16).view(fly.L(16, 1)).load());
                    const so = row.mul(nG).add(g);
                    const meta_dst = st_gl.mul(16).add(st_tok);
                    lds_xd.emitIter().addOffset(meta_dst).ptrStore(args.xd.emitIter().addOffset(so).ptrLoad());
                    lds_xs.emitIter().addOffset(meta_dst).ptrStore(args.xs.emitIter().addOffset(so).ptrLoad());
                    stg.close();
                }
                b.barrier();
                var pw: [U]fly.Value = undefined;
                inline for (0..U) |u| {
                    const off = qp_block.add(g0.add(u)).mul(1024).add(qp_local);
                    pw[u] = args.qp.emitIter().addOffset(off).view(fly.L(16, 1)).load();
                }
                const sc4 = args.sc.emitIter().addOffset(sc_row.add(g0)).view(fly.L(U, 1)).load();
                const mn4 = args.mn.emitIter().addOffset(sc_row.add(g0)).view(fly.L(U, 1)).load();
                inline for (0..U) |u| {
                    const dx = lds_xd.emitIter().addOffset(u * 16).addOffset(lane16).ptrLoad();
                    const qs = lds_xs.emitIter().addOffset(u * 16).addOffset(lane16).ptrLoad().to(.f32);
                    const sc_own = sc4.extract(u).to(.f32);
                    const mn_own = mn4.extract(u).to(.f32);
                    var sc_v = fzero.splat(8);
                    var mn_v = fzero.splat(8);
                    inline for (0..8) |i| {
                        const src_lane = half.add(2 * i).to(.i32);
                        sc_v = sc_v.insert(i, sc_own.shuffle(.idx, src_lane, 32));
                        mn_v = mn_v.insert(i, mn_own.shuffle(.idx, src_lane, 32));
                    }
                    var idot = izero.splat(8);
                    inline for (0..2) |ks| {
                        const a_frag = weightFragPacked(pw[u], ks);
                        const b_frag = lds_xq.emitIter().addOffset((u * 2 + ks) * 256).addOffset(lane16.mul(16)).view(fly.L(16, 1)).load();
                        idot = b.mmaAtomCall(atom, a_frag, b_frag, idot);
                    }
                    acc = acc.add(sc_v.mul(idot.to(.f32)).sub(mn_v.mul(qs)).mul(dx));
                }
                b.barrier();
                loop.yield(.{acc});
            }
            const acc = loop.results[0];
            const tok = token_base.add(lane16);
            var guard = b.openIf(tok.cmp(.lt, nM));
            {
                inline for (0..8) |v| {
                    const ch = chan_base.add(v * 2).add(half);
                    args.y.emitIter().addOffset(tok.mul(nN).add(ch)).ptrStore(acc.extract(v).to(.f16));
                }
                guard.close();
            }
        }
    };
    const y = S.Kernel.call(
        .{ .xq = xq.z, .xd = xd.z, .xs = xs.z, .qp = qp.z, .sc = sc.z, .mn = mn.z },
        .{ .y = .init(.{ M, N }, .f16) },
        .{ .cfg = .{ .M = M, .N = N, .K = K }, .grid = .{ @intCast(@divExact(N, 64)), @intCast(@divTrunc(M + 15, 16)), 1 }, .threads = 128 },
    ).y;
    return Tensor.fromZml(y);
}

/// Sprint 12.3: SYMMETRIC Q8_0 integer-WMMA dense GEMM (the integer compute beat).
/// Weights q[N,K] i8 (symmetric codes -127..127), sc[N,K/32] f16 per-group scale.
/// Activations xq[M,K] i8, xd[M,K/32] f32 (from `quantize`, xs unused).
/// y[M,N] f16 = sum_g xd[m,g]*sc[n,g]*idot[m,n,g]. NO min, NO qsum -> correction
/// is just dx*sc*idot (~4x cheaper than the affine Q4_K path). Coalesced
/// cooperative weight LDS staging [g][ks][chan(65)][16B], conflict-free reads.
pub fn gemmSym(M: i64, N: i64, K: i64, xq: Tensor, xd: Tensor, q: Tensor, sc: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { M: i64, N: i64, K: i64 };
        const Kernel = fly.Kernel(Cfg, .{
            .name = "q8_gemm_sym_i8wmma",
            .inputs = &.{ "xq", "xd", "q", "sc" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            const nM = cfg.M;
            const nN = cfg.N;
            const nK = cfg.K;
            const nG = @divExact(nK, 32);
            const args = Kernel.args(b);
            const fzero = b.constant(.f32, 0.0);
            const izero = b.constant(.i32, 0);
            const tid = b.threadId(.x).to(.i64);
            const wave = tid.divUnsigned(32);
            const lane = tid.remUnsigned(32);
            const lane16 = lane.remUnsigned(16);
            const half = lane.divUnsigned(16);
            const block_base = b.blockId(.x).to(.i64).mul(64);
            const chan_base = block_base.add(wave.mul(16));
            const token_base = b.blockId(.y).to(.i64).mul(16);
            const st_gl = tid.divUnsigned(16);
            const st_tok = tid.remUnsigned(16);
            const w_lc = tid.divUnsigned(8);
            const w_g = tid.remUnsigned(8);
            const atom = b.mmaAtom(fly.MmaFlavor.gfx11_wmma_i8.atomType(b.ctx));
            const lds_xq = b.sharedArray(.i8, 8 * 2 * 16 * 16, 16);
            const lds_xd = b.sharedArray(.f32, 8 * 16, 16);
            const lds_w = b.sharedArray(.i8, 8 * 2 * 65 * 16, 16);
            const sc_row = chan_base.add(lane16).mul(nG);
            var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, nG), b.constant(.i64, GU_UNROLL), .{fzero.splat(8)});
            {
                const g0 = loop.iv;
                var acc = loop.carried[0];
                // Weight staging: 64 channels x 8 groups, i8 codes (16B per ks).
                inline for (0..4) |it| {
                    const lc = w_lc.add(it * 16);
                    const c = block_base.add(lc);
                    const qrow = c.mul(nK);
                    const src = args.q.emitIter().addOffset(qrow.add(g0.add(w_g).mul(32)));
                    const dst_base = w_g.mul(2 * 65 * 16).add(lc.mul(16));
                    lds_w.emitIter().addOffset(dst_base).view(fly.L(16, 1)).store(src.view(fly.L(16, 1)).load());
                    lds_w.emitIter().addOffset(dst_base.add(65 * 16)).view(fly.L(16, 1)).store(src.addOffset(16).view(fly.L(16, 1)).load());
                }
                // Activation staging: 8 groups x 16 tokens (clamp masked rows).
                {
                    const row_raw = token_base.add(st_tok);
                    const row = row_raw.cmp(.lt, nM).select(row_raw, b.constant(.i64, nM - 1));
                    const g = g0.add(st_gl);
                    const src = args.xq.emitIter().addOffset(row.mul(nK).add(g.mul(32)));
                    const dst = lds_xq.emitIter().addOffset(st_gl.mul(512).add(st_tok.mul(16)));
                    dst.view(fly.L(16, 1)).store(src.view(fly.L(16, 1)).load());
                    dst.addOffset(256).view(fly.L(16, 1)).store(src.addOffset(16).view(fly.L(16, 1)).load());
                    lds_xd.emitIter().addOffset(st_gl.mul(16).add(st_tok)).ptrStore(args.xd.emitIter().addOffset(row.mul(nG).add(g)).ptrLoad());
                }
                b.barrier();
                const lc_g = wave.mul(16).add(lane16);
                inline for (0..GU_UNROLL) |u| {
                    const g = g0.add(u);
                    const dx = lds_xd.emitIter().addOffset(u * 16).addOffset(lane16).ptrLoad();
                    const sc_own = args.sc.emitIter().addOffset(sc_row.add(g)).ptrLoad().to(.f32);
                    var sc_v = fzero.splat(8);
                    inline for (0..8) |i| {
                        sc_v = sc_v.insert(i, sc_own.shuffle(.idx, half.add(2 * i).to(.i32), 32));
                    }
                    var ig = izero.splat(8);
                    inline for (0..2) |ks| {
                        const off = (u * 2 + ks) * 65 * 16;
                        const a_frag = lds_w.emitIter().addOffset(off).addOffset(lc_g.mul(16)).view(fly.L(16, 1)).load();
                        const b_frag = lds_xq.emitIter().addOffset((u * 2 + ks) * 256).addOffset(lane16.mul(16)).view(fly.L(16, 1)).load();
                        ig = b.mmaAtomCall(atom, a_frag, b_frag, ig);
                    }
                    acc = acc.add(sc_v.mul(ig.to(.f32)).mul(dx));
                }
                b.barrier();
                loop.yield(.{acc});
            }
            const acc = loop.results[0];
            inline for (0..8) |v| {
                const tok = token_base.add(lane16);
                const ch = chan_base.add(v * 2).add(half);
                var guard = b.openIf(tok.cmp(.lt, nM));
                args.y.emitIter().addOffset(tok.mul(nN).add(ch)).ptrStore(acc.extract(v));
                guard.close();
            }
        }
    };
    const y = S.Kernel.call(
        .{ .xq = xq.z, .xd = xd.z, .q = q.z, .sc = sc.z },
        .{ .y = .init(.{ M, N }, .f32) },
        .{ .cfg = .{ .M = M, .N = N, .K = K }, .grid = .{ @intCast(@divExact(N, 64)), @intCast(@divTrunc(M + 15, 16)), 1 }, .threads = 128 },
    ).y;
    return Tensor.fromZml(y);
}

/// Sprint 12.9 prefill GEMM (inkspren q8_wmma.hip port): 64 channels x 64
/// tokens per 128-thread CTA (NT=4 token tiles of 16). Weights staged to LDS
/// once per 4-group iteration and reused across all 4 token tiles -> 4x less
/// global weight traffic than gemmSym (16 tok/CTA) at prefill M>=64. LDS kept
/// ~17.5KB (4 groups, not 8) for 3 CTAs/CU occupancy — the 8-group/35KB variant
/// measured SLOWER (TTFT 977 vs 837ms): occupancy beats weight reuse (inkspren
/// Wave 2: 47KB->9.2KB LDS). Per-element accumulation order identical to
/// gemmSym (bit-exact, verified GREEDY32).
pub fn gemmSymW(M: i64, N: i64, K: i64, xq: Tensor, xd: Tensor, q: Tensor, sc: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { M: i64, N: i64, K: i64 };
        const Kernel = fly.Kernel(Cfg, .{
            .name = "q8_gemm_sym_w",
            .inputs = &.{ "xq", "xd", "q", "sc" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            const nM = cfg.M;
            const nN = cfg.N;
            const nK = cfg.K;
            const nG = @divExact(nK, 32);
            const args = Kernel.args(b);
            const fzero = b.constant(.f32, 0.0);
            const izero = b.constant(.i32, 0);
            const tid = b.threadId(.x).to(.i64);
            const wave = tid.divUnsigned(32);
            const lane = tid.remUnsigned(32);
            const lane16 = lane.remUnsigned(16);
            const half = lane.divUnsigned(16);
            const block_base = b.blockId(.x).to(.i64).mul(64);
            const chan_base = block_base.add(wave.mul(16));
            const token_base = b.blockId(.y).to(.i64).mul(64);
            const w_lc = tid.divUnsigned(4);
            const w_g = tid.remUnsigned(4);
            const st_gl = tid.divUnsigned(32);
            const st_tok = tid.remUnsigned(32);
            const atom = b.mmaAtom(fly.MmaFlavor.gfx11_wmma_i8.atomType(b.ctx));
            const lds_xq = b.sharedArray(.i8, 4 * 4 * 2 * 16 * 16, 16);
            const lds_xd = b.sharedArray(.f32, 4 * 4 * 16, 16);
            const lds_w = b.sharedArray(.i8, 4 * 2 * 65 * 16, 16);
            const sc_row = chan_base.add(lane16).mul(nG);
            var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, nG), b.constant(.i64, 4), .{ fzero.splat(8), fzero.splat(8), fzero.splat(8), fzero.splat(8) });
            {
                const g0 = loop.iv;
                var acc0 = loop.carried[0];
                var acc1 = loop.carried[1];
                var acc2 = loop.carried[2];
                var acc3 = loop.carried[3];
                // Weight staging: 64 channels x 4 groups, i8 codes (16B per ks).
                inline for (0..2) |it| {
                    const lc = w_lc.add(it * 32);
                    const c = block_base.add(lc);
                    const qrow = c.mul(nK);
                    const src = args.q.emitIter().addOffset(qrow.add(g0.add(w_g).mul(32)));
                    const dst_base = w_g.mul(2 * 65 * 16).add(lc.mul(16));
                    lds_w.emitIter().addOffset(dst_base).view(fly.L(16, 1)).store(src.view(fly.L(16, 1)).load());
                    lds_w.emitIter().addOffset(dst_base.add(65 * 16)).view(fly.L(16, 1)).store(src.addOffset(16).view(fly.L(16, 1)).load());
                }
                // Activation staging: 4 groups x 4 tiles x 16 tokens (clamp masked rows).
                inline for (0..2) |it| {
                    const t = st_tok.divUnsigned(16).add(it * 2);
                    const tok = st_tok.remUnsigned(16);
                    const row_raw = token_base.add(t.mul(16)).add(tok);
                    const row = row_raw.cmp(.lt, nM).select(row_raw, b.constant(.i64, nM - 1));
                    const g = g0.add(st_gl);
                    const src = args.xq.emitIter().addOffset(row.mul(nK).add(g.mul(32)));
                    const dst = lds_xq.emitIter().addOffset(st_gl.mul(4 * 512).add(t.mul(512)).add(tok.mul(16)));
                    dst.view(fly.L(16, 1)).store(src.view(fly.L(16, 1)).load());
                    dst.addOffset(256).view(fly.L(16, 1)).store(src.addOffset(16).view(fly.L(16, 1)).load());
                    lds_xd.emitIter().addOffset(st_gl.mul(64).add(t.mul(16)).add(tok)).ptrStore(args.xd.emitIter().addOffset(row.mul(nG).add(g)).ptrLoad());
                }
                b.barrier();
                const lc_g = wave.mul(16).add(lane16);
                inline for (0..4) |u| {
                    const g = g0.add(u);
                    const sc_own = args.sc.emitIter().addOffset(sc_row.add(g)).ptrLoad().to(.f32);
                    var sc_v = fzero.splat(8);
                    inline for (0..8) |i| {
                        sc_v = sc_v.insert(i, sc_own.shuffle(.idx, half.add(2 * i).to(.i32), 32));
                    }
                    inline for (0..4) |t| {
                        const dx = lds_xd.emitIter().addOffset(u * 64).addOffset(t * 16).addOffset(lane16).ptrLoad();
                        var ig = izero.splat(8);
                        inline for (0..2) |ks| {
                            const off = (u * 2 + ks) * 65 * 16;
                            const a_frag = lds_w.emitIter().addOffset(off).addOffset(lc_g.mul(16)).view(fly.L(16, 1)).load();
                            const b_frag = lds_xq.emitIter().addOffset(u * 4 * 512).addOffset(t * 512).addOffset(ks * 256).addOffset(lane16.mul(16)).view(fly.L(16, 1)).load();
                            ig = b.mmaAtomCall(atom, a_frag, b_frag, ig);
                        }
                        const upd = sc_v.mul(ig.to(.f32)).mul(dx);
                        if (t == 0) acc0 = acc0.add(upd);
                        if (t == 1) acc1 = acc1.add(upd);
                        if (t == 2) acc2 = acc2.add(upd);
                        if (t == 3) acc3 = acc3.add(upd);
                    }
                }
                b.barrier();
                loop.yield(.{ acc0, acc1, acc2, acc3 });
            }
            inline for (0..4) |t| {
                const acc = loop.results[t];
                inline for (0..8) |v| {
                    const tok = token_base.add(t * 16).add(lane16);
                    const ch = chan_base.add(v * 2).add(half);
                    var guard = b.openIf(tok.cmp(.lt, nM));
                    args.y.emitIter().addOffset(tok.mul(nN).add(ch)).ptrStore(acc.extract(v));
                    guard.close();
                }
            }
        }
    };
    const y = S.Kernel.call(
        .{ .xq = xq.z, .xd = xd.z, .q = q.z, .sc = sc.z },
        .{ .y = .init(.{ M, N }, .f32) },
        .{ .cfg = .{ .M = M, .N = N, .K = K }, .grid = .{ @intCast(@divExact(N, 64)), @intCast(@divTrunc(M + 63, 64)), 1 }, .threads = 128 },
    ).y;
    return Tensor.fromZml(y);
}

/// Sprint 12.3 decode GEMV: symmetric Q8_0 weights stay packed i8 [N,K];
/// exact in-register dequant (q*f16 scale in f32) dot f16 activations — NO
/// activation quantization (bit-quiet decode), NO f16 weight materialization.
/// 128 channels/CTA, 128 threads (1 channel/lane), 4 groups (128 K) per iter:
/// coalesced 16B cooperative staging to LDS [chan][132B] (pad 4 -> row stride
/// 33 dwords, gcd(33,32)=1 -> conflict-free lane reads; uniform store banks).
/// KSPLIT-way deterministic split-K over grid.y (small N would otherwise get
/// only N/128 CTAs): partials [KSPLIT,M,N] f32, reduced by XLA sumAxis(0) in
/// fixed order. MT comptime token tile (masked rows contribute 0).
/// Bandwidth-bound: 1.0625 B/wt vs 2 B/wt f16-resident.
pub fn gemvSym(comptime MT: i64, comptime KSPLIT: i64, M: i64, N: i64, K: i64, x: Tensor, q: Tensor, sc: Tensor) Tensor {
    const S = struct {
        const Cfg = struct { M: i64, N: i64, K: i64 };
        const Kernel = fly.Kernel(Cfg, .{
            .name = "q8_gemv_sym",
            .inputs = &.{ "x", "q", "sc" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            const nM = cfg.M;
            const nN = cfg.N;
            const nK = cfg.K;
            const nG = @divExact(nK, 32);
            const nGK = @divExact(nG, KSPLIT);
            const args = Kernel.args(b);
            const fzero = b.constant(.f32, 0.0);
            const tid = b.threadId(.x).to(.i64);
            const wave = tid.divUnsigned(32);
            const lane = tid.remUnsigned(32);
            const ks = b.blockId(.y).to(.i64);
            const chan_base = b.blockId(.x).to(.i64).mul(128);
            const chan = chan_base.add(wave.mul(32)).add(lane);
            const chan_local = wave.mul(32).add(lane);
            const lds_w = b.sharedArray(.i8, 128 * 132, 16);
            const lds_x = b.sharedArray(.f32, MT * 128, 16);
            const w_lc = tid.divUnsigned(8);
            const w_j = tid.remUnsigned(8);
            const g_lo = ks.mul(nGK);
            var loop = b.openFor(g_lo, g_lo.add(nGK), b.constant(.i64, 4), .{fzero.splat(MT)});
            {
                const g0 = loop.iv;
                // Weight staging: 128 channels x 128B (4 groups), 16B/thread,
                // 8 iters of 16 rows; consecutive threads -> consecutive 16B.
                inline for (0..8) |it| {
                    const lc = w_lc.add(it * 16);
                    const src = args.q.emitIter().addOffset(chan_base.add(lc).mul(nK).add(g0.mul(32)).add(w_j.mul(16)));
                    const dst = lds_w.emitIter().addOffset(lc.mul(132).add(w_j.mul(16)));
                    dst.view(fly.L(16, 1)).store(src.view(fly.L(16, 1)).load());
                }
                // Activation staging: MT x 128 f32 (masked rows -> 0).
                inline for (0..@divTrunc(MT * 128 + 127, 128)) |it| {
                    const idx = tid.add(it * 128);
                    const m = idx.divUnsigned(128);
                    const j = idx.remUnsigned(128);
                    const row = m.cmp(.lt, nM).select(m, b.constant(.i64, 0));
                    const xv = args.x.emitIter().addOffset(row.mul(nK).add(g0.mul(32)).add(j)).ptrLoad().to(.f32);
                    const val = m.cmp(.lt, nM).select(xv, fzero);
                    lds_x.emitIter().addOffset(idx).ptrStore(val);
                }
                b.barrier();
                var acc = loop.carried[0];
                inline for (0..4) |u| {
                    const wv = lds_w.emitIter().addOffset(chan_local.mul(132).add(u * 32)).view(fly.L(32, 1)).load().to(.f32);
                    const scv = args.sc.emitIter().addOffset(chan.mul(nG).add(g0).add(u)).ptrLoad().to(.f32);
                    inline for (0..MT) |m| {
                        const xv = lds_x.emitIter().addOffset(m * 128 + u * 32).view(fly.L(32, 1)).load();
                        const dot = wv.mul(xv).reduce(.add);
                        acc = acc.insert(m, acc.extract(m).add(scv.mul(dot)));
                    }
                }
                b.barrier();
                loop.yield(.{acc});
            }
            const acc = loop.results[0];
            inline for (0..MT) |m| {
                var guard = b.openIf(b.constant(.i64, m).cmp(.lt, nM));
                args.y.emitIter().addOffset(ks.mul(nM).add(m).mul(nN).add(chan)).ptrStore(acc.extract(m));
                guard.close();
            }
        }
    };
    const y = S.Kernel.call(
        .{ .x = x.z, .q = q.z, .sc = sc.z },
        .{ .y = .init(.{ KSPLIT, M, N }, .f32) },
        .{ .cfg = .{ .M = M, .N = N, .K = K }, .grid = .{ @intCast(@divExact(N, 128)), KSPLIT, 1 }, .threads = 128 },
    ).y;
    return Tensor.fromZml(y);
}

/// Sprint 12.8: small-N exact-dequant Q8_0 GEMV (decode M=1), single CTA.
/// N in {4,32} (inject_w, ssm b/a): too small for gemvSym's 128-channel grid.
/// 128 threads = N channels x (128/N) K-splits; each thread accumulates its
/// group range sequentially (exact f32 dequant dot, same group order as
/// gemvSym), LDS left-fold over splits. Weights stay packed i8+f16 sc.
pub fn gemvSymSmall(comptime N: i64, comptime K: i64, x: Tensor, q: Tensor, sc: Tensor) Tensor {
    comptime {
        if (@mod(128, N) != 0) @compileError("gemvSymSmall: N must divide 128");
        if (@mod(K, 128) != 0) @compileError("gemvSymSmall: K must be multiple of 128");
        if (@mod(@divExact(K, 32), @divExact(128, N)) != 0) @compileError("gemvSymSmall: groups must split evenly");
        if (@mod(@divExact(@divExact(K, 32), @divExact(128, N)), 4) != 0) @compileError("gemvSymSmall: groups/split must be multiple of 4");
    }
    const S = struct {
        const Cfg = struct {};
        const Kernel = fly.Kernel(Cfg, .{
            .name = "q8_gemv_small",
            .inputs = &.{ "x", "q", "sc" },
            .outputs = &.{"y"},
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            _ = cfg;
            const parts = @divExact(128, N);
            const nG = @divExact(K, 32);
            const gp = @divExact(nG, parts);
            const args = Kernel.args(b);
            const fzero = b.constant(.f32, 0.0);
            const tid = b.threadId(.x).to(.i64);
            const ch = tid.divUnsigned(parts);
            const part = tid.remUnsigned(parts);
            const lds_x = b.sharedArray(.f32, K, 16);
            const lds_p = b.sharedArray(.f32, 128, 16);
            inline for (0..@divExact(K, 128)) |it| {
                const idx = tid.add(it * 128);
                lds_x.emitIter().addOffset(idx).ptrStore(args.x.emitIter().addOffset(idx).ptrLoad());
            }
            b.barrier();
            var acc = fzero;
            const g_lo = part.mul(gp);
            inline for (0..@divExact(gp, 4)) |it| {
                const g0 = g_lo.add(it * 4);
                inline for (0..4) |u| {
                    const wv = args.q.emitIter().addOffset(ch.mul(K)).addOffset(g0.add(u).mul(32)).view(fly.L(32, 1)).load().to(.f32);
                    const scv = args.sc.emitIter().addOffset(ch.mul(nG)).addOffset(g0).addOffset(u).ptrLoad().to(.f32);
                    const xv = lds_x.emitIter().addOffset(g0.add(u).mul(32)).view(fly.L(32, 1)).load();
                    acc = acc.add(scv.mul(wv.mul(xv).reduce(.add)));
                }
            }
            lds_p.emitIter().addOffset(tid).ptrStore(acc);
            b.barrier();
            var emit = b.openIf(tid.cmp(.lt, N));
            {
                var sum = lds_p.emitIter().addOffset(tid.mul(parts)).ptrLoad();
                inline for (1..@intCast(parts)) |s| {
                    sum = sum.add(lds_p.emitIter().addOffset(tid.mul(parts)).addOffset(@as(i64, @intCast(s))).ptrLoad());
                }
                args.y.emitIter().addOffset(tid).ptrStore(sum);
                emit.close();
            }
        }
    };
    const y = S.Kernel.call(
        .{ .x = x.z, .q = q.z, .sc = sc.z },
        .{ .y = .init(.{ 1, N }, .f32) },
        .{ .cfg = .{}, .grid = .{ 1, 1, 1 }, .threads = 128 },
    ).y;
    return Tensor.fromZml(y);
}

