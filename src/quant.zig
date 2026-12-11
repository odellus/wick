//! INT4 blockwise symmetric quantization, following ZML's quantization
//! conventions (block along the contraction axis, per-block scale = amax/max,
//! symmetric clamp + round-to-nearest, dequant = q * scale). Weights are stored
//! as logical int4 (values in [-7, 7]) packed two-per-byte, plus f32 scales.
const std = @import("std");
const zml = @import("zml");
const tape = @import("tape.zig");
const Tensor = @import("tensor.zig").Tensor;

/// Largest symmetric int4 magnitude (range [-7, 7], not [-8, 7]).
pub const int4_max: f32 = 7.0;

/// A blockwise-quantized 2-D weight: int4 values (held as i8) + per-block f32
/// scales. Blocks run along axis 0 (the contraction / input axis).
pub const Block = struct {
    q: Tensor, // i8 in [-7, 7], shape [K, N]
    scales: Tensor, // f32, shape [K/block, N]
};

/// Blockwise symmetric INT4 quantization of a [K, N] weight along axis 0.
pub fn quantize(w: Tensor, comptime block: usize) Block {
    std.debug.assert(w.rank() == 2);
    const K = w.dim(0);
    const N = w.dim(1);
    std.debug.assert(@mod(K, block) == 0);
    const KB = @divExact(K, block);
    const grouped = w.z.convert(.f32).reshape(.{ KB, block, N });
    const amax = grouped.abs().max(1); // [KB, 1, N] keepdims
    const scale = amax.maximum(zml.Tensor.scalar(1e-12, .f32)).scale(1.0 / int4_max);
    const qf = grouped.div(scale.broad(grouped.shape()))
        .roundNearestEven()
        .maximum(zml.Tensor.scalar(-int4_max, .f32))
        .minimum(zml.Tensor.scalar(int4_max, .f32));
    return .{
        .q = Tensor.fromZml(qf.convert(.i8).reshape(.{ K, N })),
        .scales = Tensor.fromZml(scale.reshape(.{ KB, N })),
    };
}

/// Reconstruct the f32 weight from its quantized blocks (composable Wick ops).
pub fn dequantize(qb: Block, comptime block: usize) Tensor {
    const K = qb.q.dim(0);
    const N = qb.q.dim(1);
    const KB = @divExact(K, block);
    const qf = qb.q.convert(.f32).reshape(.{ KB, block, N });
    const sc = qb.scales.reshape(.{ KB, 1, N });
    const deq = qf.mul(sc.broadcastTo(.init(.{ KB, block, N }, .f32)));
    return deq.reshape(.{ K, N });
}

/// Quantized linear forward: x @ dequant(qw) + bias.
pub fn quantLinear(x: Tensor, qb: Block, bias: Tensor, comptime block: usize) Tensor {
    return x.matmul(dequantize(qb, block)).add(bias);
}

/// Pack logical-int4 values (i8 in [-7,7]) two per byte along the last axis.
/// [K, N] (N even) -> u8 [K, N/2]. Low nibble = even index, high = odd.
pub fn packI4(q: Tensor) Tensor {
    std.debug.assert(q.rank() == 2);
    const K = q.dim(0);
    const N = q.dim(1);
    std.debug.assert(@mod(N, 2) == 0);
    const NH = @divExact(N, 2);
    const pairs = q.z.reshape(.{ K, NH, 2 });
    const lo = pairs.slice(2, .{ .start = 0, .len = 1 }).reshape(.{ K, NH });
    const hi = pairs.slice(2, .{ .start = 1, .len = 1 }).reshape(.{ K, NH });
    const mask = zml.Tensor.scalar(0x0F, .i8);
    const lo_u = lo.logical(.AND, mask).convert(.u8);
    const hi_u = hi.logical(.AND, mask).convert(.u8);
    return Tensor.fromZml(lo_u.add(hi_u.scale(16)));
}

fn signExtendNibble(n: zml.Tensor) zml.Tensor {
    const v = n.convert(.i8); // 0..15
    const ge8 = v.cmp(.GE, zml.Tensor.scalar(8, .i8));
    return zml.Tensor.select(ge8, v.sub(zml.Tensor.scalar(16, .i8)), v);
}

/// Unpack u8 [K, N/2] back to sign-extended i8 [K, N].
pub fn unpackI4(pq: Tensor, comptime N: usize) Tensor {
    const K = pq.dim(0);
    const z = pq.z;
    const lo = signExtendNibble(z.logical(.AND, zml.Tensor.scalar(0x0F, .u8)));
    const hi = signExtendNibble(z.shiftRightLogical(zml.Tensor.scalar(4, .u8)));
    const lo_r = lo.reshape(.{ K, N / 2, 1 });
    const hi_r = hi.reshape(.{ K, N / 2, 1 });
    const stacked = zml.Tensor.concatenate(&.{ lo_r, hi_r }, 2);
    return Tensor.fromZml(stacked.reshape(.{ K, N }));
}

/// Raw-zml quantize+dequantize (no tape recording), the STE forward.
fn quantDequantZ(z: zml.Tensor, comptime block: usize) zml.Tensor {
    const K = z.dims()[0];
    const N = z.dims()[1];
    const KB = @divExact(K, block);
    const grouped = z.convert(.f32).reshape(.{ KB, block, N });
    const amax = grouped.abs().max(1);
    const scale = amax.maximum(zml.Tensor.scalar(1e-12, .f32)).scale(1.0 / int4_max);
    const qf = grouped.div(scale.broad(grouped.shape()))
        .roundNearestEven()
        .maximum(zml.Tensor.scalar(-int4_max, .f32))
        .minimum(zml.Tensor.scalar(int4_max, .f32));
    return qf.mul(scale.broad(grouped.shape())).reshape(.{ K, N });
}

/// Straight-through quantize+dequantize: forward snaps to the INT4 grid, but
/// gradients pass through unchanged (STE), enabling quantization-aware training.
pub fn steQuantize(w: Tensor, comptime block: usize) Tensor {
    const out = Tensor.fromZml(quantDequantZ(w.z, block));
    for (tape.active()) |t| t.put(out, .{ .ste_quant = t.ref(w) });
    return out;
}
