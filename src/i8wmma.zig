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
pub fn quantize(comptime E: i64, comptime M: i64, comptime K: i64, x: Tensor) struct { xq: Tensor, xd: Tensor, xs: Tensor } {
    const G = @divExact(K, 32);
    const S = struct {
        const Cfg = struct {};
        const Kernel = fly.Kernel(Cfg, .{
            .name = "q8_quantize",
            .inputs = &.{"x"},
            .outputs = &.{ "xq", "xd", "xs" },
            .run = run,
        });
        fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
            _ = cfg;
            const args = Kernel.args(b);
            const gid = b.blockId(.x).to(.i64).mul(256).add(b.threadId(.x).to(.i64));
            var guard = b.openIf(gid.cmpUnsigned(.lt, E * M * G));
            {
                const g = gid.remUnsigned(G);
                const row = gid.divUnsigned(G);
                const base = row.mul(K).add(g.mul(32));
                const xv = args.x.emitIter().addOffset(base).view(fly.L(32, 1)).load().to(.f32);
                const amax = xv.maximum(xv.neg()).reduce(.maxf);
                const d = amax.div(127.0);
                const d_safe = amax.cmpf(.gt, b.constant(.f32, 0.0)).select(d, b.constant(.f32, 1.0));
                const qf = xv.div(d_safe);
                const half32 = b.constant(.f32, 0.5).splat(32);
                const sign_half = qf.cmpf(.ge, b.constant(.f32, 0.0).splat(32)).select(half32, half32.neg());
                const qr = qf.add(sign_half).to(.i32);
                args.xq.emitIter().addOffset(base).view(fly.L(32, 1)).store(qr.to(.i8));
                const so = row.mul(G).add(g);
                args.xd.emitIter().addOffset(so).ptrStore(d);
                args.xs.emitIter().addOffset(so).ptrStore(qr.reduce(.add));
                guard.close();
            }
        }
    };
    const r = S.Kernel.call(
        .{ .x = x.z },
        .{ .xq = .init(.{ E, M, K }, .i8), .xd = .init(.{ E, M, G }, .f32), .xs = .init(.{ E, M, G }, .i32) },
        .{ .cfg = .{}, .grid = .{ @intCast(@divTrunc(E * M * G + 255, 256)), 1, 1 }, .threads = 256 },
    );
    return .{ .xq = Tensor.fromZml(r.xq), .xd = Tensor.fromZml(r.xd), .xs = Tensor.fromZml(r.xs) };
}

/// Q4_K gate_up expert GEMM with integer WMMA + affine correction.
/// xq[E,M,K] i8, xd[E,M,K/32] f32, xs[E,M,K/32] i32 (from `quantize`);
/// q[E,2I,K/2] i8 packed nibbles (low=even k), sc/mn[E,2I,K/32] f16.
/// fuse=false: y[E,M,2I] f16 (gate rows 0..I, up rows I..2I), drop-in for affine.batched.
/// fuse=true:  y[E,M,I] f16 = silu(gate)*up.
const interleave32 = blk: {
    var a: [32]i64 = undefined;
    for (0..16) |i| { a[2 * i] = i; a[2 * i + 1] = 16 + i; }
    break :blk a;
};
const split_lo = blk: { var a: [16]i64 = undefined; for (0..16) |i| a[i] = i; break :blk a; };
const split_hi = blk: { var a: [16]i64 = undefined; for (0..16) |i| a[i] = 16 + i; break :blk a; };
const interleave16 = blk: {
    var a: [16]i64 = undefined;
    for (0..8) |i| { a[2 * i] = i; a[2 * i + 1] = 8 + i; }
    break :blk a;
};
const concat8 = blk: { var a: [8]i64 = undefined; for (0..8) |i| a[i] = i; break :blk a; };
const GU_UNROLL = 8;

/// Combined gate+up accumulation, inkspren routed_q4 structure (BENCH §25):
/// A = weights (M = channel), B = activations (N = token). Activations staged
/// in LDS once per 256-K block by all 128 threads. Weight nibbles loaded as
/// plane-split dwords (lanes 0-15 / 16-31 read complementary 4B halves, joined
/// by ds_bpermute) and unpacked in the i8 domain. The affine correction needs
/// only ONE dx/qsum per lane (its own token); per-row scales come from shuffles.
fn accBoth(b: *fly.Builder, args: anytype, atom: fly.Value, lds_xq: fly.Value, lds_xd: fly.Value, lds_xs: fly.Value, q_row_g: fly.Value, q_row_u: fly.Value, sc_row_g: fly.Value, sc_row_u: fly.Value, token_base: fly.Value, lane16: fly.Value, half: fly.Value, e: fly.Value, comptime M: i64, comptime G: i64) struct { gate: fly.Value, up: fly.Value } {
    const fzero = b.constant(.f32, 0.0);
    const izero = b.constant(.i32, 0);
    const tid = b.threadId(.x).to(.i64);
    const st_gl = tid.divUnsigned(16);
    const st_tok = tid.remUnsigned(16);
    const plane0 = half.cmp(.eq, 0);
    var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, G), b.constant(.i64, GU_UNROLL), .{ fzero.splat(8), fzero.splat(8) });
    {
        const g0 = loop.iv;
        var gate = loop.carried[0];
        var up = loop.carried[1];
        // Stage: thread (gl, tok) loads group g0+gl of token token_base+tok.
        // LDS xq layout [gl][ks][tok][16B] so inner 16B lane reads are contiguous.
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
        inline for (0..GU_UNROLL) |u| {
            const g = g0.add(u);
            const dx = lds_xd.emitIter().addOffset(u * 16).addOffset(lane16).ptrLoad();
            const qs = lds_xs.emitIter().addOffset(u * 16).addOffset(lane16).ptrLoad().to(.f32);
            const scg_own = args.sc.emitIter().addOffset(sc_row_g.add(g)).ptrLoad().to(.f32);
            const mng_own = args.mn.emitIter().addOffset(sc_row_g.add(g)).ptrLoad().to(.f32);
            const scu_own = args.sc.emitIter().addOffset(sc_row_u.add(g)).ptrLoad().to(.f32);
            const mnu_own = args.mn.emitIter().addOffset(sc_row_u.add(g)).ptrLoad().to(.f32);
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
                const a_g = weightFrag(args, q_row_g, g, ks, half, plane0);
                const a_u = weightFrag(args, q_row_u, g, ks, half, plane0);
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

/// One 16-code i8 weight fragment (A operand, K-step ks of group g) for this
/// lane's channel. Plane-split dword load + ds_bpermute join + i8 nibble unpack.
fn weightFrag(args: anytype, q_row: fly.Value, g: fly.Value, comptime ks: i64, half: fly.Value, plane0: fly.Value) fly.Value {
    const off = q_row.add(g.mul(16)).add(ks * 8).add(half.mul(4));
    const w = args.q.emitIter().addOffset(off).view(fly.L(4, 1)).load().bitCast(.i32).extract(0);
    const o = w.shuffleXor(16, 32);
    const lo = plane0.select(w, o).splat(1).bitCast(.i8);
    const hi = plane0.select(o, w).splat(1).bitCast(.i8);
    const bytes8 = lo.shuffleVector(hi, &concat8);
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
            const chan_base = b.blockId(.x).to(.i64).mul(64).add(wave.mul(16));
            const chan = chan_base.add(lane16);
            const up_chan = chan.add(I);
            const token_base = b.blockId(.y).to(.i64).mul(16);
            // Per-lane row bases (flat addressing over row-major tensors).
            const q_row_g = e.mul(N).add(chan).mul(@divExact(K, 2));
            const q_row_u = e.mul(N).add(up_chan).mul(@divExact(K, 2));
            const sc_row = e.mul(N).add(chan).mul(G);
            const sc_row_u = e.mul(N).add(up_chan).mul(G);
            const atom = b.mmaAtom(fly.MmaFlavor.gfx11_wmma_i8.atomType(b.ctx));
            const lds_xq = b.sharedArray(.i8, 8 * 2 * 16 * 16, 16);
            const lds_xd = b.sharedArray(.f32, 8 * 16, 16);
            const lds_xs = b.sharedArray(.i32, 8 * 16, 16);
            const r2 = accBoth(b, args, atom, lds_xq, lds_xd, lds_xs, q_row_g, q_row_u, sc_row, sc_row_u, token_base, lane16, half, e, M, G);
            const gate = r2.gate;
            const up = r2.up;
            // acc[v] on lane l = channel chan_base + 2v + half, token token_base + l%16.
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
