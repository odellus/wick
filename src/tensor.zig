//! Wick Tensor: a thin tracing wrapper over `zml.Tensor`.
//!
//! Ops emit StableHLO through ZML immediately (ZML owns all MLIR values and
//! does all shape inference) and record into every active tape. NumPy-style
//! broadcasting is materialized explicitly so gradient reduction is exact.
const std = @import("std");
const zml = @import("zml");

const tape = @import("tape.zig");
const Tape = tape.Tape;

pub const Tensor = struct {
    z: zml.Tensor,

    pub fn init(dimz: anytype, dt: zml.DataType) Tensor {
        return .{ .z = .init(dimz, dt) };
    }

    pub fn fromZml(z: zml.Tensor) Tensor {
        return .{ .z = z };
    }

    pub fn shape(self: Tensor) zml.Shape {
        return self.z.shape();
    }
    pub fn dtype(self: Tensor) zml.DataType {
        return self.z.dtype();
    }
    pub fn dims(self: Tensor) []const i64 {
        return self.z.dims();
    }
    pub fn rank(self: Tensor) u4 {
        return self.z.rank();
    }
    pub fn dim(self: Tensor, ax: usize) i64 {
        return self.z.dims()[ax];
    }
    pub fn count(self: Tensor) usize {
        return self.z.count();
    }

    /// A constant scalar. Recorded as a constant (no gradient).
    pub fn scalar(val: anytype, dt: zml.DataType) Tensor {
        const out: Tensor = .{ .z = .scalar(val, dt) };
        for (tape.active()) |t| t.put(out, .constant);
        return out;
    }

    pub fn zerosLike(self: Tensor) Tensor {
        return scalar(0, self.dtype()).broadcastTo(self.shape());
    }
    pub fn onesLike(self: Tensor) Tensor {
        return scalar(1, self.dtype()).broadcastTo(self.shape());
    }

    /// Explicit NumPy-style broadcast to `out_shape` (same dtype).
    pub fn broadcastTo(self: Tensor, out_shape: zml.Shape) Tensor {
        if (std.mem.eql(i64, self.dims(), out_shape.dims())) return self;
        std.debug.assert(out_shape.rank() >= self.rank());
        const off = out_shape.rank() - self.rank();
        var axes: [tape.MAX_RANK]i64 = undefined;
        for (0..self.rank()) |i| axes[i] = @intCast(off + i);
        const out: Tensor = .{ .z = self.z.broadcast(out_shape, axes[0..self.rank()]) };
        for (tape.active()) |t| t.put(out, .{ .broadcast = t.ref(self) });
        return out;
    }

    fn broadcastShape(a: Tensor, b: Tensor) zml.Shape {
        std.debug.assert(a.dtype() == b.dtype());
        const r = @max(a.rank(), b.rank());
        var out_dims: [tape.MAX_RANK]i64 = undefined;
        for (0..r) |i| {
            const da = if (i >= r - a.rank()) a.dim(i - (r - a.rank())) else 1;
            const db = if (i >= r - b.rank()) b.dim(i - (r - b.rank())) else 1;
            std.debug.assert(da == db or da == 1 or db == 1);
            out_dims[i] = @max(da, db);
        }
        return .init(out_dims[0..r], a.dtype());
    }

    fn binary(a: Tensor, b: Tensor, comptime op: enum { add, sub, mul, div, maximum, minimum, pow }) Tensor {
        const out_shape = broadcastShape(a, b);
        const ab = a.broadcastTo(out_shape);
        const bb = b.broadcastTo(out_shape);
        const z = switch (op) {
            .add => ab.z.add(bb.z),
            .sub => ab.z.sub(bb.z),
            .mul => ab.z.mul(bb.z),
            .div => ab.z.div(bb.z),
            .maximum => ab.z.maximum(bb.z),
            .minimum => ab.z.minimum(bb.z),
            .pow => ab.z.pow(bb.z),
        };
        const out: Tensor = .{ .z = z };
        for (tape.active()) |t| {
            const ids: [2]tape.NodeId = .{ t.ref(a), t.ref(b) };
            t.put(out, switch (op) {
                .add => .{ .add = ids },
                .sub => .{ .sub = ids },
                .mul => .{ .mul = ids },
                .div => .{ .div = ids },
                .maximum => .{ .maximum = ids },
                .minimum => .{ .minimum = ids },
                .pow => .{ .pow = ids },
            });
        }
        return out;
    }

    pub fn add(a: Tensor, b: Tensor) Tensor {
        return binary(a, b, .add);
    }
    pub fn sub(a: Tensor, b: Tensor) Tensor {
        return binary(a, b, .sub);
    }
    pub fn mul(a: Tensor, b: Tensor) Tensor {
        return binary(a, b, .mul);
    }
    pub fn div(a: Tensor, b: Tensor) Tensor {
        return binary(a, b, .div);
    }
    pub fn maximum(a: Tensor, b: Tensor) Tensor {
        return binary(a, b, .maximum);
    }
    pub fn minimum(a: Tensor, b: Tensor) Tensor {
        return binary(a, b, .minimum);
    }
    pub fn pow(a: Tensor, b: Tensor) Tensor {
        return binary(a, b, .pow);
    }

    fn unary(a: Tensor, comptime op: tape.UnaryOp) Tensor {
        const z = switch (op) {
            .exp => a.z.exp(),
            .log => a.z.log(),
            .sqrt => a.z.sqrt(),
            .rsqrt => a.z.rsqrt(),
            .sin => a.z.sin(),
            .cos => a.z.cos(),
            .tanh => a.z.tanh(),
            .abs => a.z.abs(),
            .sigmoid => a.z.sigmoid(),
            .relu => a.z.relu(),
            .sign => a.z.sign(),
            .erf => zml.Tensor.erf(a.z),
        };
        const out: Tensor = .{ .z = z };
        for (tape.active()) |t| t.put(out, .{ .unary = .{ .op = op, .a = t.ref(a) } });
        return out;
    }

    pub fn exp(a: Tensor) Tensor { return unary(a, .exp); }
    pub fn log(a: Tensor) Tensor { return unary(a, .log); }
    pub fn sqrt(a: Tensor) Tensor { return unary(a, .sqrt); }
    pub fn rsqrt(a: Tensor) Tensor { return unary(a, .rsqrt); }
    pub fn sin(a: Tensor) Tensor { return unary(a, .sin); }
    pub fn cos(a: Tensor) Tensor { return unary(a, .cos); }
    pub fn tanh(a: Tensor) Tensor { return unary(a, .tanh); }
    pub fn abs(a: Tensor) Tensor { return unary(a, .abs); }
    pub fn sigmoid(a: Tensor) Tensor { return unary(a, .sigmoid); }
    pub fn relu(a: Tensor) Tensor { return unary(a, .relu); }
    pub fn sign(a: Tensor) Tensor { return unary(a, .sign); }
    pub fn erf(a: Tensor) Tensor { return unary(a, .erf); }

    /// Clamp to [lo, hi] (broadcast-compatible bounds).
    pub fn clamp(a: Tensor, lo: Tensor, hi: Tensor) Tensor {
        return a.maximum(lo).minimum(hi);
    }
    /// SiLU / swish: x * sigmoid(x).
    pub fn silu(a: Tensor) Tensor {
        return a.mul(a.sigmoid());
    }
    /// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
    pub fn gelu(a: Tensor) Tensor {
        const half = scalar(0.5, a.dtype());
        const inv_sqrt2 = scalar(0.7071067811865476, a.dtype());
        const one = scalar(1, a.dtype());
        return a.mul(half).mul(one.add(a.mul(inv_sqrt2).erf()));
    }

    /// Numerically stable softplus: log(1+exp(x)) = max(x,0) + log(1+exp(-|x|)).
    pub fn softplus(a: Tensor) Tensor {
        const zero = Tensor.scalar(0, a.dtype());
        const one = Tensor.scalar(1, a.dtype());
        return a.maximum(zero).add(a.abs().neg().exp().add(one).log());
    }

    /// L2-normalize along `ax` (keepdims), eps inside the rsqrt.
    pub fn l2norm(a: Tensor, comptime ax: u3, eps: f64) Tensor {
        const denom = a.square().sumAxis(ax).add(Tensor.scalar(eps, a.dtype())).rsqrt();
        return a.mul(denom.broadcastTo(a.shape()));
    }

    /// Repeat each element along `ax` `reps` times (torch.repeat_interleave).
    pub fn repeatInterleave(a: Tensor, ax: u3, reps: i64) Tensor {
        const r = a.rank();
        var mid: [tape.MAX_RANK]i64 = undefined;
        for (0..r) |i| mid[i] = a.dim(i);
        var i: usize = r;
        while (i > @as(usize, ax) + 1) : (i -= 1) mid[i] = mid[i - 1];
        mid[ax + 1] = 1;
        const mid_t = a.reshape(mid[0 .. r + 1]);
        var bshape = mid;
        bshape[ax + 1] = reps;
        const broad = mid_t.broadcastTo(.init(bshape[0 .. r + 1], a.dtype()));
        var fin: [tape.MAX_RANK]i64 = undefined;
        for (0..r) |j| fin[j] = a.dim(j);
        fin[ax] = a.dim(ax) * reps;
        return broad.reshape(fin[0..r]);
    }

    /// Tile `a` along `ax` `reps` times (torch.repeat): [h0..hN, h0..hN, ...].
    /// GQA head expansion for GDN maps v-head h to q/k-head h % nk (tile, not interleave).
    pub fn repeatTile(a: Tensor, ax: u3, reps: i64) Tensor {
        const r = a.rank();
        var mid: [tape.MAX_RANK]i64 = undefined;
        for (0..r) |i| mid[i] = a.dim(i);
        var i: usize = r;
        while (i > @as(usize, ax)) : (i -= 1) mid[i] = mid[i - 1];
        mid[ax] = 1;
        const mid_t = a.reshape(mid[0 .. r + 1]);
        var bshape = mid;
        bshape[ax] = reps;
        const broad = mid_t.broadcastTo(.init(bshape[0 .. r + 1], a.dtype()));
        var fin: [tape.MAX_RANK]i64 = undefined;
        for (0..r) |j| fin[j] = a.dim(j);
        fin[ax] = a.dim(ax) * reps;
        return broad.reshape(fin[0..r]);
    }

    pub fn square(a: Tensor) Tensor {
        return a.mul(a);
    }

    pub fn neg(a: Tensor) Tensor {
        const out: Tensor = .{ .z = a.z.negate() };
        for (tape.active()) |t| t.put(out, .{ .neg = t.ref(a) });
        return out;
    }

    /// Multiply by a constant scalar.
    pub fn scale(a: Tensor, k: anytype) Tensor {
        return a.mul(scalar(k, a.dtype()));
    }

    /// 2-D matrix multiply: a[m,k] @ b[k,n] -> [m,n].
    pub fn matmul(a: Tensor, b: Tensor) Tensor {
        std.debug.assert(a.rank() == 2 and b.rank() == 2);
        std.debug.assert(a.dim(1) == b.dim(0));
        const out: Tensor = .{ .z = a.z.dotGeneral(b.z, &.{.{ 1, 0 }}, &.{}) };
        for (tape.active()) |t| t.put(out, .{ .matmul = .{ t.ref(a), t.ref(b) } });
        return out;
    }

    /// Batched matmul: a[B,m,k] @ b[B,k,n] -> [B,m,n].
    pub fn bmm(a: Tensor, b: Tensor) Tensor {
        std.debug.assert(a.rank() == 3 and b.rank() == 3);
        std.debug.assert(a.dim(0) == b.dim(0) and a.dim(2) == b.dim(1));
        const out: Tensor = .{ .z = a.z.dotGeneral(b.z, &.{.{ 2, 1 }}, &.{.{ 0, 0 }}) };
        for (tape.active()) |t| t.put(out, .{ .bmm = .{ t.ref(a), t.ref(b) } });
        return out;
    }

    fn toAxes(perm: anytype) tape.Axes {
        const T = @TypeOf(perm);
        var axes: tape.Axes = .{};
        if (comptime @typeInfo(T) == .@"struct" and @typeInfo(T).@"struct".is_tuple) {
            inline for (perm) |p| {
                axes.buf[axes.len] = @intCast(p);
                axes.len += 1;
            }
        } else {
            for (perm) |p| {
                axes.buf[axes.len] = @intCast(p);
                axes.len += 1;
            }
        }
        return axes;
    }

    pub fn transpose(a: Tensor, perm: anytype) Tensor {
        const axes = toAxes(perm);
        const out: Tensor = .{ .z = a.z.transpose(axes.buf[0..axes.len]) };
        for (tape.active()) |t| t.put(out, .{ .transpose = .{ .a = t.ref(a), .perm = axes } });
        return out;
    }

    /// Sum over the given axes (comptime tuple), keepdims: reduced axes become 1.
    pub fn sum(a: Tensor, comptime axes: anytype) Tensor {
        var z = a.z;
        inline for (axes) |ax| z = z.sum(ax);
        const out: Tensor = .{ .z = z };
        const ax = toAxes(axes);
        for (tape.active()) |t| t.put(out, .{ .sum = .{ .a = t.ref(a), .axes = ax } });
        return out;
    }

    pub fn mean(a: Tensor, comptime axes: anytype) Tensor {
        var n: i64 = 1;
        inline for (axes) |ax| {
            n *= a.dim(ax);
        }
        var z = a.z;
        inline for (axes) |ax| z = z.sum(ax);
        const out: Tensor = .{ .z = z.divByConst(n) };
        const ax = toAxes(axes);
        for (tape.active()) |t| t.put(out, .{ .mean = .{ .a = t.ref(a), .axes = ax, .count = n } });
        return out;
    }

    /// Sum over a single runtime axis, keepdims.
    pub fn sumAxis(a: Tensor, ax: u3) Tensor {
        const out: Tensor = .{ .z = a.z.sum(ax) };
        var axes: tape.Axes = .{ .len = 1 };
        axes.buf[0] = ax;
        for (tape.active()) |t| t.put(out, .{ .sum = .{ .a = t.ref(a), .axes = axes } });
        return out;
    }

    /// Max over a single runtime axis, keepdims.
    pub fn maxAxis(a: Tensor, ax: u3) Tensor {
        const out: Tensor = .{ .z = a.z.max(ax) };
        var axes: tape.Axes = .{ .len = 1 };
        axes.buf[0] = ax;
        for (tape.active()) |t| t.put(out, .{ .max = .{ .a = t.ref(a), .axes = axes } });
        return out;
    }

    /// Min over a single runtime axis, keepdims.
    pub fn minAxis(a: Tensor, ax: u3) Tensor {
        const out: Tensor = .{ .z = a.z.min(ax) };
        var axes: tape.Axes = .{ .len = 1 };
        axes.buf[0] = ax;
        for (tape.active()) |t| t.put(out, .{ .min = .{ .a = t.ref(a), .axes = axes } });
        return out;
    }

    /// Numerically-stable softmax over a comptime axis (same shape).
    pub fn softmax(a: Tensor, comptime ax: u3) Tensor {
        const out: Tensor = .{ .z = a.z.softmax(ax) };
        for (tape.active()) |t| t.put(out, .{ .softmax = .{ .a = t.ref(a), .axis = ax } });
        return out;
    }

    fn shapeWithDim(a: Tensor, ax: u3, d: i64) zml.Shape {
        var dd: [tape.MAX_RANK]i64 = undefined;
        for (0..a.rank()) |i| dd[i] = a.dim(i);
        dd[ax] = d;
        return .init(dd[0..a.rank()], a.dtype());
    }

    /// Static slice on one axis: elements [start, start+len).
    pub fn slice1d(a: Tensor, ax: u3, start: i64, len: i64) Tensor {
        const out: Tensor = .{ .z = a.z.slice(ax, .{ .start = start, .len = len }) };
        for (tape.active()) |t| t.put(out, .{ .slice = .{ .a = t.ref(a), .ax = ax, .start = start, .len = len } });
        return out;
    }

    /// Dynamic-start slice on one axis: runtime scalar start, static len.
    /// Inference-only (no tape node).
    pub fn dynSlice1d(a: Tensor, ax: u3, start: Tensor, len: i64) Tensor {
        return .{ .z = a.z.slice(ax, zml.Tensor.Slice.dyn(start.z, len)) };
    }

    /// Dynamic-start update on one axis: replace [start, start+update.len)
    /// with `update` (runtime scalar start). Inference-only (no tape node).
    pub fn dynUpdate1d(a: Tensor, ax: u3, update: Tensor, start: Tensor) Tensor {
        return .{ .z = a.z.dynamicUpdateSlice1d(update.z, ax, start.z) };
    }

    /// Concatenate tensors along an axis (all other dims must match).
    pub fn concat(tensors: []const Tensor, ax: u3) Tensor {
        std.debug.assert(tensors.len > 0 and tensors.len <= 512);
        var zbuf: [512]zml.Tensor = undefined;
        for (tensors, 0..) |t, i| zbuf[i] = t.z;
        const out: Tensor = .{ .z = zml.Tensor.concatenate(zbuf[0..tensors.len], ax) };
        for (tape.active()) |t| {
            const ids = t.allocator().alloc(tape.NodeId, tensors.len) catch @panic("OOM");
            for (tensors, 0..) |tt, i| ids[i] = t.ref(tt);
            t.put(out, .{ .concat = .{ .inputs = ids, .ax = ax } });
        }
        return out;
    }

    /// Zero-pad a single axis by `low` before and `high` after (composition).
    pub fn padAxis(a: Tensor, ax: u3, low: i64, high: i64) Tensor {
        var pieces: [3]Tensor = undefined;
        var n: usize = 0;
        if (low > 0) {
            pieces[n] = Tensor.scalar(0, a.dtype()).broadcastTo(shapeWithDim(a, ax, low));
            n += 1;
        }
        pieces[n] = a;
        n += 1;
        if (high > 0) {
            pieces[n] = Tensor.scalar(0, a.dtype()).broadcastTo(shapeWithDim(a, ax, high));
            n += 1;
        }
        return concat(pieces[0..n], ax);
    }

    /// Embedding row gather: table[V,D] indexed by integer indices[N] -> [N,D].
    pub fn gatherRows(table: Tensor, indices: Tensor) Tensor {
        std.debug.assert(table.rank() == 2);
        std.debug.assert(indices.dtype().class() == .integer);
        const out: Tensor = .{ .z = zml.ops.gather(table.z, &.{0}, &.{indices.z}, .{}) };
        for (tape.active()) |t| t.put(out, .{ .gather = .{ .table = t.ref(table), .indices = t.ref(indices) } });
        return out;
    }

    /// Top-k along the LAST axis (descending). Returns values [..., k] and
    /// i32 indices [..., k]. Gradient flows through values only.
    pub fn topk(a: Tensor, k: u32) struct { values: Tensor, indices: Tensor } {
        const res = a.z.topK(-1, k, .{});
        const indices: Tensor = .{ .z = res.indices };
        const values: Tensor = .{ .z = res.values };
        for (tape.active()) |t| t.put(indices, .{ .topk_indices = .{ .a = t.ref(a), .k = k } });
        for (tape.active()) |t| t.put(values, .{ .topk_values = .{ .a = t.ref(a), .indices = t.ref(indices) } });
        return .{ .values = values, .indices = indices };
    }

    /// Constant integer range along `ax` of shape `sh` (no gradient).
    /// zml iota emits i32/i64; convert to the shape's dtype.
    pub fn iota(sh: zml.Shape, ax: u3) Tensor {
        const out: Tensor = .{ .z = zml.Tensor.iota(sh, ax).convert(sh.dtype()) };
        for (tape.active()) |t| t.put(out, .constant);
        return out;
    }

    /// Elementwise comparison -> bool tensor (no gradient). Broadcasts like
    /// the arithmetic ops (explicit NumPy broadcast).
    pub fn cmp(a: Tensor, b: Tensor, comptime dir: @typeInfo(@TypeOf(zml.Tensor.cmp)).@"fn".param_types[1].?) Tensor {
        const sh = broadcastShape(a, b);
        const ab = a.broadcastTo(sh);
        const bb = b.broadcastTo(sh);
        const out: Tensor = .{ .z = ab.z.cmp(dir, bb.z) };
        for (tape.active()) |t| t.put(out, .{ .cmp = .{ .a = t.ref(a), .b = t.ref(b), .dir = @intFromEnum(dir) } });
        return out;
    }

    /// Boolean select: pred ? on_true : on_false. Same shapes; pred is bool
    /// and carries no gradient.
    pub fn select(pred: Tensor, on_true: Tensor, on_false: Tensor) Tensor {
        const out: Tensor = .{ .z = zml.Tensor.select(pred.z, on_true.z, on_false.z) };
        for (tape.active()) |t| t.put(out, .{ .select = .{ .pred = t.ref(pred), .on_true = t.ref(on_true), .on_false = t.ref(on_false) } });
        return out;
    }

    /// Sum of all elements, returning a scalar.
    pub fn sumAll(a: Tensor) Tensor {
        var z = a.z;
        var axes: tape.Axes = .{ .len = @intCast(a.rank()) };
        for (0..a.rank()) |ax| {
            z = z.sum(ax);
            axes.buf[ax] = @intCast(ax);
        }
        const reduced: Tensor = .{ .z = z };
        for (tape.active()) |t| t.put(reduced, .{ .sum = .{ .a = t.ref(a), .axes = axes } });
        return reduced.reshape(.{});
    }

    /// Mean of all elements, returning a scalar.
    pub fn meanAll(a: Tensor) Tensor {
        const n: i64 = @intCast(a.count());
        var z = a.z;
        var axes: tape.Axes = .{ .len = @intCast(a.rank()) };
        for (0..a.rank()) |ax| {
            z = z.sum(ax);
            axes.buf[ax] = @intCast(ax);
        }
        const reduced: Tensor = .{ .z = z };
        for (tape.active()) |t| t.put(reduced, .{ .sum = .{ .a = t.ref(a), .axes = axes } });
        const out: Tensor = .{ .z = reduced.z.reshape(.{}).divByConst(n) };
        // Record as mean over all axes directly on the scalar result.
        for (tape.active()) |t| t.put(out, .{ .mean = .{ .a = t.ref(a), .axes = axes, .count = n } });
        return out;
    }

    pub fn reshape(a: Tensor, new_dims: anytype) Tensor {
        const out: Tensor = .{ .z = a.z.reshape(new_dims) };
        for (tape.active()) |t| t.put(out, .{ .reshape = t.ref(a) });
        return out;
    }

    pub fn convert(a: Tensor, dt: zml.DataType) Tensor {
        if (a.dtype() == dt) return a;
        const out: Tensor = .{ .z = a.z.convert(dt) };
        for (tape.active()) |t| t.put(out, .{ .convert = t.ref(a) });
        return out;
    }

    /// Donate the buffer of `origin` (an executable input) to this output.
    pub fn reuseBuffer(self: Tensor, origin: Tensor) Tensor {
        return .{ .z = self.z.reuseBuffer(origin.z) };
    }
};
