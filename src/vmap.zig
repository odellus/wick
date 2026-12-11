//! Forward-mode batching: `vmap(f)` maps `f` over a leading batch axis.
//!
//! Strategy: dry-trace `f` on example-0 slices to record its op structure into a
//! scratch tape, then walk that tape forward re-emitting *batched* Wick ops
//! seeded with the real batched inputs. Re-emitted ops are themselves recorded
//! by any outer active tape, so `grad(vmap(f))` and `vmap(grad(f))` compose.
const std = @import("std");
const zml = @import("zml");

const tape = @import("tape.zig");
const Tape = tape.Tape;
const NodeId = tape.NodeId;
const Tensor = @import("tensor.zig").Tensor;

const Map = std.AutoArrayHashMapUnmanaged(NodeId, Tensor);
const pa = std.heap.page_allocator;

fn batchedShape(s: zml.Shape, B: i64) zml.Shape {
    var dd: [tape.MAX_RANK]i64 = undefined;
    dd[0] = B;
    for (s.dims(), 0..) |d, i| dd[i + 1] = d;
    return .init(dd[0 .. s.rank() + 1], s.dtype());
}

fn isBatched(x: Tensor, per_example: Tensor) bool {
    return x.rank() == per_example.rank() + 1;
}

fn get(bmap: *const Map, id: NodeId) Tensor {
    if (id == tape.EXTERNAL) @panic("vmap: captured external tensor not supported");
    return bmap.get(id).?;
}

fn shiftedAxes(axes: tape.Axes, batched: bool) tape.Axes {
    var out = axes;
    if (batched) for (out.buf[0..out.len]) |*a| {
        a.* += 1;
    };
    return out;
}

/// Re-emit one recorded op in batched form. `node.tensor` is the per-example
/// (dry-trace) output; operands are looked up in `bmap`.
fn batchOp(t: *const Tape, node: tape.Node, bmap: *const Map, B: i64) Tensor {
    const y = node.tensor;
    switch (node.op) {
        .leaf => unreachable, // seeded by caller
        .constant => return y, // stays unbatched; binary broadcast handles it
        .add => |ids| return get(bmap, ids[0]).add(get(bmap, ids[1])),
        .sub => |ids| return get(bmap, ids[0]).sub(get(bmap, ids[1])),
        .mul => |ids| return get(bmap, ids[0]).mul(get(bmap, ids[1])),
        .div => |ids| return get(bmap, ids[0]).div(get(bmap, ids[1])),
        .maximum => |ids| return get(bmap, ids[0]).maximum(get(bmap, ids[1])),
        .minimum => |ids| return get(bmap, ids[0]).minimum(get(bmap, ids[1])),
        .pow => |ids| return get(bmap, ids[0]).pow(get(bmap, ids[1])),
        .neg => |id| return get(bmap, id).neg(),
        .unary => |u| {
            const a = get(bmap, u.a);
            return switch (u.op) {
                .exp => a.exp(),
                .log => a.log(),
                .sqrt => a.sqrt(),
                .rsqrt => a.rsqrt(),
                .sin => a.sin(),
                .cos => a.cos(),
                .tanh => a.tanh(),
                .abs => a.abs(),
                .sigmoid => a.sigmoid(),
                .relu => a.relu(),
                .sign => a.sign(),
                .erf => a.erf(),
            };
        },
        .matmul => |ids| {
            var a = get(bmap, ids[0]);
            var b = get(bmap, ids[1]);
            const pa0 = t.operand(ids[0]);
            const pb0 = t.operand(ids[1]);
            const aB = isBatched(a, pa0);
            const bB = isBatched(b, pb0);
            if (!aB and !bB) return a.matmul(b);
            if (!aB) a = a.broadcastTo(batchedShape(pa0.shape(), B));
            if (!bB) b = b.broadcastTo(batchedShape(pb0.shape(), B));
            return a.bmm(b);
        },
        .bmm => @panic("vmap: bmm under vmap not yet supported"),
        .topk_indices, .topk_values => @panic("vmap: topk under vmap not yet supported"),
        .cmp => @panic("vmap: cmp under vmap not yet supported"),
        .select => @panic("vmap: select under vmap not yet supported"),
        .transpose => |tr| {
            const a = get(bmap, tr.a);
            const aB = isBatched(a, t.operand(tr.a));
            var perm: [tape.MAX_RANK]u3 = undefined;
            var n: usize = 0;
            if (aB) {
                perm[0] = 0;
                n = 1;
            }
            for (tr.perm.buf[0..tr.perm.len]) |p| {
                perm[n] = p + @as(u3, if (aB) 1 else 0);
                n += 1;
            }
            return a.transpose(perm[0..n]);
        },
        .sum => |s| {
            const a = get(bmap, s.a);
            const aB = isBatched(a, t.operand(s.a));
            const ax = shiftedAxes(s.axes, aB);
            var r = a;
            for (ax.buf[0..ax.len]) |x| r = r.sumAxis(x);
            return fitShape(r, y, B, aB);
        },
        .mean => |m| {
            const a = get(bmap, m.a);
            const aB = isBatched(a, t.operand(m.a));
            const ax = shiftedAxes(m.axes, aB);
            var r = a;
            for (ax.buf[0..ax.len]) |x| r = r.sumAxis(x);
            r = r.scale(1.0 / @as(f64, @floatFromInt(m.count)));
            return fitShape(r, y, B, aB);
        },
        .max => |s| {
            const a = get(bmap, s.a);
            const aB = isBatched(a, t.operand(s.a));
            const ax = shiftedAxes(s.axes, aB);
            var r = a;
            for (ax.buf[0..ax.len]) |x| r = r.maxAxis(x);
            return fitShape(r, y, B, aB);
        },
        .min => |s| {
            const a = get(bmap, s.a);
            const aB = isBatched(a, t.operand(s.a));
            const ax = shiftedAxes(s.axes, aB);
            var r = a;
            for (ax.buf[0..ax.len]) |x| r = r.minAxis(x);
            return fitShape(r, y, B, aB);
        },
        .softmax => |s| {
            const a = get(bmap, s.a);
            const aB = isBatched(a, t.operand(s.a));
            const ax = s.axis + @as(u3, if (aB) 1 else 0);
            const out: Tensor = .{ .z = a.z.softmax(ax) };
            for (tape.active()) |tt| tt.put(out, .{ .softmax = .{ .a = tt.ref(a), .axis = ax } });
            return out;
        },
        .reshape => |id| {
            const a = get(bmap, id);
            const aB = isBatched(a, t.operand(id));
            const target = if (aB) batchedShape(y.shape(), B) else y.shape();
            return a.reshape(target.dims());
        },
        .broadcast => |id| {
            const a = get(bmap, id);
            const a0 = t.operand(id);
            if (!isBatched(a, a0)) return y; // unbatched: reuse dry result
            // Batched broadcast: keep batch axis 0, align remaining dims trailing.
            const target = batchedShape(y.shape(), B);
            const off = target.rank() - a.rank();
            var axes: [tape.MAX_RANK]i64 = undefined;
            axes[0] = 0;
            for (0..a0.rank()) |i| axes[i + 1] = @intCast(off + i + 1);
            const out: Tensor = .{ .z = a.z.broadcast(target, axes[0..a.rank()]) };
            for (tape.active()) |tt| tt.put(out, .{ .broadcast = tt.ref(a) });
            return out;
        },
        .convert => |id| return get(bmap, id).convert(y.dtype()),
        .slice, .concat, .gather => @panic("vmap: structural op not yet supported"),
        .ste_quant => @panic("vmap: ste_quant not yet supported"),
    }
}

/// Reshape `r` to the expected (batched) output shape if it differs.
fn fitShape(r: Tensor, y: Tensor, B: i64, batched: bool) Tensor {
    const target = if (batched) batchedShape(y.shape(), B) else y.shape();
    if (std.mem.eql(i64, r.dims(), target.dims())) return r;
    return r.reshape(target.dims());
}

/// `vmap(f)` maps `f` over the leading (axis-0) batch dimension of each argument.
/// All arguments must be `Tensor`s sharing the same batch size. `f` returns a
/// `Tensor`; the result gains a leading batch axis.
pub fn vmap(comptime f: anytype) type {
    const F = @TypeOf(f);
    const Args = std.meta.ArgsTuple(F);
    const Ret = @typeInfo(F).@"fn".return_type.?;
    comptime {
        std.debug.assert(Ret == Tensor);
        for (@typeInfo(Args).@"struct".field_types) |FT| std.debug.assert(FT == Tensor);
        std.debug.assert(@typeInfo(Args).@"struct".field_types.len >= 1);
    }
    return struct {
        pub fn call(args: Args) Tensor {
            const B = args[0].dim(0);
            inline for (args) |arg| std.debug.assert(arg.dim(0) == B);

            // Per-example leaves: slice example 0, drop the batch axis. Emitted
            // before the scratch tape is pushed (recorded by outer tapes, dead).
            var ex: Args = undefined;
            inline for (args, 0..) |arg, i| {
                ex[i] = arg.slice1d(0, 0, 1).reshape(arg.dims()[1..]);
            }

            var t = Tape.init(pa);
            defer t.deinit();
            t.push();
            inline for (ex) |e| t.put(e, .leaf);
            const value = @call(.auto, f, ex);
            Tape.pop();

            // Forward re-emission in batched form.
            var bmap: Map = .empty;
            defer bmap.deinit(pa);
            inline for (args, 0..) |arg, i| bmap.put(pa, @intCast(i), arg) catch @panic("OOM");
            for (t.nodes.items, 0..) |node, i| {
                if (node.op == .leaf) continue;
                const out = batchOp(&t, node, &bmap, B);
                bmap.put(pa, @intCast(i), out) catch @panic("OOM");
            }

            const rid = t.ref(value);
            std.debug.assert(rid != tape.EXTERNAL);
            var result = bmap.get(rid).?;
            if (!isBatched(result, value)) result = result.broadcastTo(batchedShape(value.shape(), B));
            return result;
        }
    };
}
