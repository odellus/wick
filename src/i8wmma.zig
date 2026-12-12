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
            const fzero = b.constant(.f32, 0.0);
            const izero = b.constant(.i32, 0);
            const acc_g0 = fzero.splat(8);
            const acc_u0 = fzero.splat(8);
            var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, G), b.constant(.i64, 1), .{ acc_g0, acc_u0 });
            {
                const g = loop.iv;
                const sc_g = args.sc.emitIter().addOffset(sc_row.add(g)).ptrLoad().to(.f32);
                const mn_g = args.mn.emitIter().addOffset(sc_row.add(g)).ptrLoad().to(.f32);
                const sc_u = args.sc.emitIter().addOffset(sc_row_u.add(g)).ptrLoad().to(.f32);
                const mn_u = args.mn.emitIter().addOffset(sc_row_u.add(g)).ptrLoad().to(.f32);
                // Per-token activation scale/sum for this lane's 8 C rows (M=v*2+half).
                var xd_vec = fzero.splat(8);
                var xs_vec = izero.splat(8);
                inline for (0..8) |v| {
                    const tok = token_base.add(v * 2).add(half);
                    const so = e.mul(M).add(tok).mul(G).add(g);
                    xd_vec = xd_vec.insert(v, args.xd.emitIter().addOffset(so).ptrLoad());
                    xs_vec = xs_vec.insert(v, args.xs.emitIter().addOffset(so).ptrLoad());
                }
                var idot_g = izero.splat(8);
                var idot_u = izero.splat(8);
                inline for (0..2) |ks| {
                    const koff = g.mul(32).add(ks * 16);
                    const a_frag = args.xq.emitIter().addOffset(xq_row.add(koff)).view(fly.L(16, 1)).load();
                    const bg_bytes = args.q.emitIter().addOffset(q_row_g.add(g.mul(16)).add(ks * 8)).view(fly.L(8, 1)).load();
                    const bu_bytes = args.q.emitIter().addOffset(q_row_u.add(g.mul(16)).add(ks * 8)).view(fly.L(8, 1)).load();
                    var b_g = b.constant(.i8, 0).splat(16);
                    var b_u = b.constant(.i8, 0).splat(16);
                    inline for (0..16) |v| {
                        const cg = bg_bytes.extract(v / 2).to(.i32).shrU(4 * (v % 2)).bitAnd(15);
                        const cu = bu_bytes.extract(v / 2).to(.i32).shrU(4 * (v % 2)).bitAnd(15);
                        b_g = b_g.insert(v, cg.to(.i8));
                        b_u = b_u.insert(v, cu.to(.i8));
                    }
                    idot_g = b.mmaAtomCall(atom, a_frag, b_g, idot_g);
                    idot_u = b.mmaAtomCall(atom, a_frag, b_u, idot_u);
                }
                const xsf = xs_vec.to(.f32);
                const corr_g = xd_vec.mul(sc_g.mul(idot_g.to(.f32)).sub(mn_g.mul(xsf)));
                const corr_u = xd_vec.mul(sc_u.mul(idot_u.to(.f32)).sub(mn_u.mul(xsf)));
                loop.yield(.{ loop.carried[0].add(corr_g), loop.carried[1].add(corr_u) });
            }
            const gate = loop.results[0];
            const up = loop.results[1];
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
