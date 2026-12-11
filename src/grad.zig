//! Function transformations: reverse-mode automatic differentiation.
//!
//! `grad(f)` / `valueAndGrad(f)` are comptime higher-order functions. When the
//! returned callable is traced inside a ZML compilation, it records a Wengert
//! tape of `f`, then walks it in reverse, emitting cotangent ops into the same
//! MLIR block. Backward ops are themselves recorded by any outer active tape,
//! so `grad(grad(f))` works by construction.
const std = @import("std");
const zml = @import("zml");

const tape = @import("tape.zig");
const Tape = tape.Tape;
const NodeId = tape.NodeId;
const Tensor = @import("tensor.zig").Tensor;

fn Arg0Of(comptime F: type) type {
    const Args = std.meta.ArgsTuple(F);
    return @typeInfo(Args).@"struct".field_types[0];
}

/// Returns a callable computing both `f(args)` and the gradient of the scalar
/// result with respect to `args[0]` (a Tensor or struct of Tensors).
pub fn valueAndGrad(comptime f: anytype) type {
    const F = @TypeOf(f);
    const Args = std.meta.ArgsTuple(F);
    const Ret = @typeInfo(F).@"fn".return_type.?;
    const Arg0 = Arg0Of(F);
    return struct {
        pub fn call(args: Args) struct { value: Ret, grads: Arg0 } {
            var t = Tape.init(std.heap.page_allocator);
            defer t.deinit();
            t.push();
            defer Tape.pop();

            inline for (args) |arg| registerLeaves(&t, arg);

            const value = @call(.auto, f, args);
            std.debug.assert(value.rank() == 0);
            std.debug.assert(value.dtype().class() == .float);

            const grads = backward(&t, args[0], value, Tensor.scalar(1, value.dtype()));
            return .{ .value = value, .grads = grads };
        }
    };
}

/// Gradient-only variant of `valueAndGrad`.
pub fn grad(comptime f: anytype) type {
    const F = @TypeOf(f);
    const Args = std.meta.ArgsTuple(F);
    const Arg0 = Arg0Of(F);
    const VG = valueAndGrad(f);
    return struct {
        pub fn call(args: Args) Arg0 {
            return VG.call(args).grads;
        }
    };
}

/// Reverse-mode VJP: `vjp(f).call(args)` returns `{ value, pullback }` where
/// `pullback.call(cotangent)` yields the gradient of `dot(value, cotangent)`
/// w.r.t. `args[0]`. `grad(f)` is `vjp(f)` seeded with 1. `f` must return a
/// Tensor. The caller owns the pullback and must `deinit` it.
pub fn vjp(comptime f: anytype) type {
    const F = @TypeOf(f);
    const Args = std.meta.ArgsTuple(F);
    const Ret = @typeInfo(F).@"fn".return_type.?;
    const Arg0 = Arg0Of(F);
    comptime {
        std.debug.assert(Ret == Tensor);
    }
    return struct {
        pub const Pullback = struct {
            t: Tape,
            arg0: Arg0,
            result: Tensor,

            pub fn call(self: *Pullback, cotangent: Tensor) Arg0 {
                self.t.push();
                defer Tape.pop();
                return backward(&self.t, self.arg0, self.result, cotangent);
            }
            pub fn deinit(self: *Pullback) void {
                self.t.deinit();
            }
        };

        pub fn call(args: Args) struct { value: Ret, pullback: Pullback } {
            var t = Tape.init(std.heap.page_allocator);
            t.push();
            inline for (args) |arg| registerLeaves(&t, arg);
            const value = @call(.auto, f, args);
            Tape.pop();
            return .{ .value = value, .pullback = .{ .t = t, .arg0 = args[0], .result = value } };
        }
    };
}

fn registerLeaves(t: *Tape, v: anytype) void {
    const T = @TypeOf(v);
    if (T == Tensor) {
        t.put(v, .leaf);
        return;
    }
    switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.field_names) |fname| {
            registerLeaves(t, @field(v, fname));
        },
        else => {},
    }
}

/// Rebuild a value of the same type, replacing each Tensor leaf via `f`.
fn mapTensors(v: anytype, ctx: anytype, comptime f: fn (@TypeOf(ctx), Tensor) Tensor) @TypeOf(v) {
    const T = @TypeOf(v);
    if (T == Tensor) return f(ctx, v);
    switch (@typeInfo(T)) {
        .@"struct" => |s| {
            var out: T = undefined;
            inline for (s.field_names) |fname| {
                @field(out, fname) = mapTensors(@field(v, fname), ctx, f);
            }
            return out;
        },
        else => return v,
    }
}

const Cotangents = std.AutoArrayHashMapUnmanaged(NodeId, Tensor);

fn accumulate(cot: *Cotangents, alloc: std.mem.Allocator, id: NodeId, contrib: Tensor) void {
    if (id == tape.EXTERNAL) return;
    if (cot.getPtr(id)) |slot| {
        slot.* = slot.*.add(contrib);
    } else {
        cot.put(alloc, id, contrib) catch @panic("OOM");
    }
}

/// Reduce a cotangent back to the shape of a (possibly broadcast) operand:
/// sum over leading extra axes and over axes that were size-1 in the operand.
fn unbroadcast(c: Tensor, target: zml.Shape) Tensor {
    var t = c;
    // sum is keepdims, so squeeze each summed leading axis via reshape.
    while (t.rank() > target.rank()) {
        t = t.sumAxis(0);
        t = t.reshape(t.dims()[1..]);
    }
    for (0..target.rank()) |ax| {
        if (target.dim(ax) == 1 and t.dim(ax) != 1) t = t.sumAxis(@intCast(ax));
    }
    if (!std.mem.eql(i64, t.dims(), target.dims())) t = t.reshape(target.dims());
    return t;
}

fn backward(t: *Tape, arg0: anytype, result: Tensor, seed: Tensor) @TypeOf(arg0) {
    const alloc = t.allocator();
    var cot: Cotangents = .empty;
    const result_id = t.ref(result);
    std.debug.assert(result_id != tape.EXTERNAL);
    cot.put(alloc, result_id, seed) catch @panic("OOM");

    // Snapshot: backward ops append to the same tape but are not re-processed.
    const n = t.nodes.items.len;
    var i = n;
    while (i > 0) {
        i -= 1;
        const c = cot.get(@intCast(i)) orelse continue;
        const node = t.nodes.items[i];
        switch (node.op) {
            .leaf, .constant => {},
            .add => |ids| {
                const a = t.operand(ids[0]);
                const b = t.operand(ids[1]);
                accumulate(&cot, alloc, ids[0], unbroadcast(c, a.shape()));
                accumulate(&cot, alloc, ids[1], unbroadcast(c, b.shape()));
            },
            .sub => |ids| {
                const a = t.operand(ids[0]);
                const b = t.operand(ids[1]);
                accumulate(&cot, alloc, ids[0], unbroadcast(c, a.shape()));
                accumulate(&cot, alloc, ids[1], unbroadcast(c.neg(), b.shape()));
            },
            .mul => |ids| {
                const a = t.operand(ids[0]);
                const b = t.operand(ids[1]);
                accumulate(&cot, alloc, ids[0], unbroadcast(c.mul(b), a.shape()));
                accumulate(&cot, alloc, ids[1], unbroadcast(c.mul(a), b.shape()));
            },
            .div => |ids| {
                const a = t.operand(ids[0]);
                const b = t.operand(ids[1]);
                accumulate(&cot, alloc, ids[0], unbroadcast(c.div(b), a.shape()));
                accumulate(&cot, alloc, ids[1], unbroadcast(c.mul(a).div(b.square()).neg(), b.shape()));
            },
            .neg => |id| {
                accumulate(&cot, alloc, id, c.neg());
            },
            .unary => |u| {
                const a = t.operand(u.a);
                const y = node.tensor;
                const g = switch (u.op) {
                    .exp => c.mul(y),
                    .log => c.div(a),
                    .sqrt => c.div(y).scale(0.5),
                    .rsqrt => c.mul(y).mul(y).mul(y).scale(-0.5),
                    .sin => c.mul(a.cos()),
                    .cos => c.mul(a.sin()).neg(),
                    .tanh => c.mul(y.onesLike().sub(y.square())),
                    .abs => c.mul(a.sign()),
                    .sigmoid => c.mul(y).mul(y.onesLike().sub(y)),
                    .relu => blk: {
                        // Non-differentiable routing mask (emitted, not taped).
                        const zero = Tensor.scalar(0, a.dtype());
                        const mask = a.z.cmp(.GT, zero.z);
                        break :blk Tensor.fromZml(zml.Tensor.select(mask, c.z, c.zerosLike().z));
                    },
                    .sign => a.zerosLike(),
                    .erf => c.scale(1.1283791670955126).mul(a.square().neg().exp()),
                };
                accumulate(&cot, alloc, u.a, g);
            },
            .maximum => |ids| {
                const a = t.operand(ids[0]);
                const b = t.operand(ids[1]);
                const ab = a.broadcastTo(c.shape());
                const bb = b.broadcastTo(c.shape());
                const mask = ab.z.cmp(.GE, bb.z); // ties -> a
                const zero = c.zerosLike();
                const ga = Tensor.fromZml(zml.Tensor.select(mask, c.z, zero.z));
                const gb = Tensor.fromZml(zml.Tensor.select(mask, zero.z, c.z));
                accumulate(&cot, alloc, ids[0], unbroadcast(ga, a.shape()));
                accumulate(&cot, alloc, ids[1], unbroadcast(gb, b.shape()));
            },
            .minimum => |ids| {
                const a = t.operand(ids[0]);
                const b = t.operand(ids[1]);
                const ab = a.broadcastTo(c.shape());
                const bb = b.broadcastTo(c.shape());
                const mask = ab.z.cmp(.LE, bb.z); // ties -> a
                const zero = c.zerosLike();
                const ga = Tensor.fromZml(zml.Tensor.select(mask, c.z, zero.z));
                const gb = Tensor.fromZml(zml.Tensor.select(mask, zero.z, c.z));
                accumulate(&cot, alloc, ids[0], unbroadcast(ga, a.shape()));
                accumulate(&cot, alloc, ids[1], unbroadcast(gb, b.shape()));
            },
            .pow => |ids| {
                const a = t.operand(ids[0]);
                const b = t.operand(ids[1]);
                const ab = a.broadcastTo(c.shape());
                const bb = b.broadcastTo(c.shape());
                const one = Tensor.scalar(1, a.dtype()).broadcastTo(c.shape());
                // d/da a^b = b*a^(b-1); d/db a^b = a^b*ln(a)
                const ga = c.mul(bb).mul(ab.pow(bb.sub(one)));
                const gb = c.mul(node.tensor).mul(ab.log());
                accumulate(&cot, alloc, ids[0], unbroadcast(ga, a.shape()));
                accumulate(&cot, alloc, ids[1], unbroadcast(gb, b.shape()));
            },
            .matmul => |ids| {
                const a = t.operand(ids[0]);
                const b = t.operand(ids[1]);
                // c[m,n]; ga = c @ b^T ; gb = a^T @ c
                accumulate(&cot, alloc, ids[0], c.matmul(b.transpose(.{ 1, 0 })));
                accumulate(&cot, alloc, ids[1], a.transpose(.{ 1, 0 }).matmul(c));
            },
            .transpose => |tr| {
                const a = t.operand(tr.a);
                var inv: [tape.MAX_RANK]u3 = undefined;
                for (tr.perm.buf[0..tr.perm.len], 0..) |p, ax| inv[p] = @intCast(ax);
                accumulate(&cot, alloc, tr.a, c.transpose(inv[0..tr.perm.len]));
                _ = a;
            },
            .sum => |s| {
                const a = t.operand(s.a);
                accumulate(&cot, alloc, s.a, c.broadcastTo(a.shape()));
            },
            .mean => |m| {
                const a = t.operand(m.a);
                const inv_n = 1.0 / @as(f64, @floatFromInt(m.count));
                accumulate(&cot, alloc, m.a, c.scale(inv_n).broadcastTo(a.shape()));
            },
            .max, .min => |s| {
                const a = t.operand(s.a);
                const y = node.tensor;
                const cb = c.broadcastTo(a.shape());
                const yb = y.broadcastTo(a.shape());
                // Route cotangent to the extremal elements; split equally on ties.
                const mask = Tensor.fromZml(a.z.cmp(.EQ, yb.z).convert(a.dtype()));
                const cnt = mask.sumAxis(s.axes.buf[0]).broadcastTo(a.shape());
                accumulate(&cot, alloc, s.a, cb.mul(mask).div(cnt));
            },
            .softmax => |s| {
                const y = node.tensor;
                // ga = y * (c - sum(c*y, axis))  (keepdims sum broadcast back)
                const cy = c.mul(y);
                const row = cy.sumAxis(s.axis).broadcastTo(c.shape());
                accumulate(&cot, alloc, s.a, y.mul(c.sub(row)));
            },
            .slice => |s| {
                const a = t.operand(s.a);
                const high = a.dim(s.ax) - s.start - s.len;
                accumulate(&cot, alloc, s.a, c.padAxis(s.ax, s.start, high));
            },
            .concat => |cc| {
                var off: i64 = 0;
                for (cc.inputs) |id| {
                    const inp = t.operand(id);
                    const d = inp.dim(cc.ax);
                    accumulate(&cot, alloc, id, c.slice1d(cc.ax, off, d));
                    off += d;
                }
            },
            .gather => |g| {
                const table = t.operand(g.table);
                const indices = t.operand(g.indices);
                const V = table.dim(0);
                const N = c.dim(0);
                // scatter-add via one-hot^T @ c (duplicates accumulate in the dot).
                const idx_b = indices.reshape(.{ N, 1 }).broadcastTo(.init(.{ N, V }, indices.dtype()));
                const vocab = Tensor.fromZml(zml.Tensor.iota(.init(.{ N, V }, indices.dtype()), 1));
                const onehot = Tensor.fromZml(idx_b.z.cmp(.EQ, vocab.z).convert(c.dtype()));
                accumulate(&cot, alloc, g.table, onehot.transpose(.{ 1, 0 }).matmul(c));
            },
            .reshape => |id| {
                const a = t.operand(id);
                accumulate(&cot, alloc, id, c.reshape(a.dims()));
            },
            .broadcast => |id| {
                const a = t.operand(id);
                accumulate(&cot, alloc, id, unbroadcast(c, a.shape()));
            },
            .convert => |id| {
                const a = t.operand(id);
                accumulate(&cot, alloc, id, c.convert(a.dtype()));
            },
        }
    }

    const Collect = struct {
        t: *Tape,
        cot: *Cotangents,
        fn leaf(ctx: @This(), leaf_t: Tensor) Tensor {
            const id = ctx.t.ref(leaf_t);
            return ctx.cot.get(id) orelse leaf_t.zerosLike();
        }
    };
    return mapTensors(arg0, Collect{ .t = t, .cot = &cot }, Collect.leaf);
}
