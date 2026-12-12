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
const GU_UNROLL = 8;

/// One gate-or-up accumulation pass: a single f32 accumulator carried through
/// the group loop (halves peak register pressure vs interleaving gate+up).
fn accPass(b: *fly.Builder, args: anytype, atom: fly.Value, xq_row: fly.Value, q_row: fly.Value, sc_row: fly.Value, token_base: fly.Value, half: fly.Value, e: fly.Value, comptime M: i64, comptime G: i64) fly.Value {
    const fzero = b.constant(.f32, 0.0);
    const izero = b.constant(.i32, 0);
    var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, G), b.constant(.i64, GU_UNROLL), .{fzero.splat(8)});
    {
        const g0 = loop.iv;
        var acc = loop.carried[0];
        inline for (0..GU_UNROLL) |u| {
            const g = g0.add(u);
            const sc_g = args.sc.emitIter().addOffset(sc_row.add(g)).ptrLoad().to(.f32);
            const mn_g = args.mn.emitIter().addOffset(sc_row.add(g)).ptrLoad().to(.f32);
            var xd_vec = fzero.splat(8);
            var xs_vec = izero.splat(8);
            inline for (0..8) |v| {
                const tok = token_base.add(v * 2).add(half);
                const so = e.mul(M).add(tok).mul(G).add(g);
                xd_vec = xd_vec.insert(v, args.xd.emitIter().addOffset(so).ptrLoad());
                xs_vec = xs_vec.insert(v, args.xs.emitIter().addOffset(so).ptrLoad());
            }
            const bg32 = args.q.emitIter().addOffset(q_row.add(g.mul(16))).view(fly.L(16, 1)).load().toUnsigned(.i32);
            const cg32 = bg32.bitAnd(15).shuffleVector(bg32.shrU(4).bitAnd(15), &interleave32).to(.i8);
            var idot = izero.splat(8);
            inline for (0..2) |ks| {
                const a_frag = args.xq.emitIter().addOffset(xq_row.add(g.mul(32)).add(ks * 16)).view(fly.L(16, 1)).load();
                const b_frag = cg32.shuffleVector(cg32, if (ks == 0) &split_lo else &split_hi);
                idot = b.mmaAtomCall(atom, a_frag, b_frag, idot);
            }
            acc = acc.add(xd_vec.mul(sc_g.mul(idot.to(.f32)).sub(mn_g.mul(xs_vec.to(.f32)))));
        }
        loop.yield(.{acc});
    }
    return loop.results[0];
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
            const chan = b.blockId(.x).to(.i64).mul(64).add(wave.mul(16)).add(lane16);
            const up_chan = chan.add(I);
            const token_base = b.blockId(.y).to(.i64).mul(16);
            // Per-lane row bases (flat addressing over row-major tensors).
            const xq_row = e.mul(M).add(token_base).add(lane16).mul(K);
            const q_row_g = e.mul(N).add(chan).mul(@divExact(K, 2));
            const q_row_u = e.mul(N).add(up_chan).mul(@divExact(K, 2));
            const sc_row = e.mul(N).add(chan).mul(G);
            const sc_row_u = e.mul(N).add(up_chan).mul(G);
            const atom = b.mmaAtom(fly.MmaFlavor.gfx11_wmma_i8.atomType(b.ctx));
            const gate = accPass(b, args, atom, xq_row, q_row_g, sc_row, token_base, half, e, M, G);
            const up = accPass(b, args, atom, xq_row, q_row_u, sc_row_u, token_base, half, e, M, G);
            inline for (0..8) |v| {
                const tok = token_base.add(v * 2).add(half);
                const row = e.mul(M).add(tok);
                if (fuse) {
                    const gv = gate.extract(v);
                    const sig = b.constant(.f32, 1.0).div(b.constant(.f32, 1.0).add(b.exp(gv.neg())));
                    args.y.emitIter().addOffset(row.mul(I).add(chan)).ptrStore(gv.mul(sig).mul(up.extract(v)).to(.f16));
                } else {
                    args.y.emitIter().addOffset(row.mul(N).add(chan)).ptrStore(gate.extract(v).to(.f16));
                    args.y.emitIter().addOffset(row.mul(N).add(up_chan)).ptrStore(up.extract(v).to(.f16));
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
