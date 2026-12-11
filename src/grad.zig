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
        .array => for (v) |elem| registerLeaves(t, elem),
        .@"union" => switch (v) {
            inline else => |payload| registerLeaves(t, payload),
        },
        .optional => if (v) |payload| registerLeaves(t, payload),
        .pointer => |p| if (p.size == .slice) {
            for (v) |elem| registerLeaves(t, elem);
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
        .array => {
            var out: T = undefined;
            for (v, 0..) |elem, i| out[i] = mapTensors(elem, ctx, f);
            return out;
        },
        .@"union" => return switch (v) {
            inline else => |payload, tag| @unionInit(T, @tagName(tag), mapTensors(payload, ctx, f)),
        },
        .optional => {
            if (v) |payload| return mapTensors(payload, ctx, f);
            return null;
        },
        .pointer => |p| {
            if (p.size == .slice) {
                const out = std.heap.page_allocator.alloc(p.child, v.len) catch @panic("OOM");
                for (v, 0..) |elem, i| out[i] = mapTensors(elem, ctx, f);
                return out;
            }
            return v;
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
            .bmm => |ids| {
                const a = t.operand(ids[0]);
                const b = t.operand(ids[1]);
                // c[B,m,n]; ga = c @ b^T ; gb = a^T @ c (batch preserved)
                accumulate(&cot, alloc, ids[0], c.bmm(b.transpose(.{ 0, 2, 1 })));
                accumulate(&cot, alloc, ids[1], a.transpose(.{ 0, 2, 1 }).bmm(c));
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
            .topk_indices, .cmp => {},
            .topk_values => |tk| {
                // Scatter c[..., k] back to a[..., E] through the selected indices:
                // ga = sum_k onehot(idx)[..., k, E] * c[..., k].
                const a = t.operand(tk.a);
                const indices = t.operand(tk.indices);
                const r = a.rank();
                const E = a.dim(r - 1);
                var d1: [tape.MAX_RANK]i64 = undefined;
                for (0..r) |j| d1[j] = c.dim(j);
                d1[r] = 1;
                var dE = d1;
                dE[r] = E;
                const shE = zml.Shape.init(dE[0 .. r + 1], indices.dtype());
                const idx_b = indices.reshape(d1[0 .. r + 1]).broadcastTo(shE);
                const vocab = Tensor.iota(shE, @intCast(r));
                const mask = idx_b.cmp(vocab, .EQ).convert(c.dtype());
                const c_exp = c.reshape(d1[0 .. r + 1]).broadcastTo(shE);
                const ga = mask.mul(c_exp).sumAxis(@intCast(r - 1)).reshape(a.dims());
                accumulate(&cot, alloc, tk.a, ga);
            },
            .select => |s| {
                const pred = t.operand(s.pred);
                const zero = c.zerosLike();
                accumulate(&cot, alloc, s.on_true, Tensor.select(pred, c, zero));
                accumulate(&cot, alloc, s.on_false, Tensor.select(pred, zero, c));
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
            .ste_quant => |id| {
                accumulate(&cot, alloc, id, c); // straight-through estimator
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


// ---- Forward-mode AD (jvp) ----

const TanMap = std.AutoArrayHashMapUnmanaged(NodeId, Tensor);

fn dT(t: *Tape, tan: *TanMap, id: NodeId) Tensor {
    if (tan.get(id)) |d| return d;
    return t.operand(id).zerosLike();
}

fn seedTangents(t: *Tape, p: anytype, d: anytype, tan: *TanMap) void {
    const T = @TypeOf(p);
    if (T == Tensor) {
        const id = t.ref(p);
        if (id != tape.EXTERNAL) tan.put(t.allocator(), id, d) catch @panic("OOM");
        return;
    }
    switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.field_names) |fname| {
            seedTangents(t, @field(p, fname), @field(d, fname), tan);
        },
        .array => for (p, d) |pe, de| seedTangents(t, pe, de, tan),
        .@"union" => switch (p) {
            inline else => |payload, tag| seedTangents(t, payload, @field(d, @tagName(tag)), tan),
        },
        .optional => if (p) |pp| {
            if (d) |dd| seedTangents(t, pp, dd, tan);
        },
        .pointer => |ptr| if (ptr.size == .slice) {
            for (p, d) |pe, de| seedTangents(t, pe, de, tan);
        },
        else => {},
    }
}

/// Forward-mode JVP: `jvp(f).call(primals, tangents)` returns
/// `{ value = f(primals), tangent = J_f(primals) . tangents }`. Reuses the
/// Wengert tape with a forward walk applying per-op JVP rules. `f` returns a
/// Tensor; `tangents` mirrors the structure of `primals`.
pub fn jvp(comptime f: anytype) type {
    const F = @TypeOf(f);
    const Args = std.meta.ArgsTuple(F);
    const Ret = @typeInfo(F).@"fn".return_type.?;
    comptime {
        std.debug.assert(Ret == Tensor);
    }
    return struct {
        pub fn call(primals: Args, tangents: Args) struct { value: Ret, tangent: Ret } {
            var t = Tape.init(std.heap.page_allocator);
            defer t.deinit();
            t.push();
            defer Tape.pop();
            inline for (primals) |p| registerLeaves(&t, p);
            const value = @call(.auto, f, primals);

            const alloc = t.allocator();
            var tan: TanMap = .empty;
            seedTangents(&t, primals, tangents, &tan);

            const n = t.nodes.items.len;
            for (0..n) |i| {
                const node = t.nodes.items[i];
                const d: ?Tensor = switch (node.op) {
                    .leaf, .constant => null,
                    .add => |ids| blk: {
                        const sh = node.tensor.shape();
                        break :blk dT(&t, &tan, ids[0]).broadcastTo(sh).add(dT(&t, &tan, ids[1]).broadcastTo(sh));
                    },
                    .sub => |ids| blk: {
                        const sh = node.tensor.shape();
                        break :blk dT(&t, &tan, ids[0]).broadcastTo(sh).sub(dT(&t, &tan, ids[1]).broadcastTo(sh));
                    },
                    .mul => |ids| blk: {
                        const sh = node.tensor.shape();
                        const a = t.operand(ids[0]).broadcastTo(sh);
                        const b = t.operand(ids[1]).broadcastTo(sh);
                        break :blk dT(&t, &tan, ids[0]).broadcastTo(sh).mul(b).add(a.mul(dT(&t, &tan, ids[1]).broadcastTo(sh)));
                    },
                    .div => |ids| blk: {
                        const sh = node.tensor.shape();
                        const a = t.operand(ids[0]).broadcastTo(sh);
                        const b = t.operand(ids[1]).broadcastTo(sh);
                        const da = dT(&t, &tan, ids[0]).broadcastTo(sh);
                        const db = dT(&t, &tan, ids[1]).broadcastTo(sh);
                        break :blk da.div(b).sub(a.mul(db).div(b.square()));
                    },
                    .neg => |id| dT(&t, &tan, id).neg(),
                    .unary => |u| blk: {
                        const a = t.operand(u.a);
                        const y = node.tensor;
                        const da = dT(&t, &tan, u.a);
                        break :blk switch (u.op) {
                            .exp => y.mul(da),
                            .log => da.div(a),
                            .sqrt => da.div(y).scale(0.5),
                            .rsqrt => da.mul(y).mul(y).mul(y).scale(-0.5),
                            .sin => a.cos().mul(da),
                            .cos => a.sin().mul(da).neg(),
                            .tanh => y.onesLike().sub(y.square()).mul(da),
                            .abs => a.sign().mul(da),
                            .sigmoid => y.mul(y.onesLike().sub(y)).mul(da),
                            .relu => r: {
                                const zero = Tensor.scalar(0, a.dtype());
                                const mask = a.z.cmp(.GT, zero.z);
                                break :r Tensor.fromZml(zml.Tensor.select(mask, da.z, da.zerosLike().z));
                            },
                            .sign => a.zerosLike(),
                            .erf => a.square().neg().exp().mul(da).scale(1.1283791670955126),
                        };
                    },
                    .maximum => |ids| blk: {
                        const sh = node.tensor.shape();
                        const a = t.operand(ids[0]).broadcastTo(sh);
                        const b = t.operand(ids[1]).broadcastTo(sh);
                        const mask = a.z.cmp(.GE, b.z);
                        break :blk Tensor.fromZml(zml.Tensor.select(mask, dT(&t, &tan, ids[0]).broadcastTo(sh).z, dT(&t, &tan, ids[1]).broadcastTo(sh).z));
                    },
                    .minimum => |ids| blk: {
                        const sh = node.tensor.shape();
                        const a = t.operand(ids[0]).broadcastTo(sh);
                        const b = t.operand(ids[1]).broadcastTo(sh);
                        const mask = a.z.cmp(.LE, b.z);
                        break :blk Tensor.fromZml(zml.Tensor.select(mask, dT(&t, &tan, ids[0]).broadcastTo(sh).z, dT(&t, &tan, ids[1]).broadcastTo(sh).z));
                    },
                    .pow => |ids| blk: {
                        const sh = node.tensor.shape();
                        const a = t.operand(ids[0]).broadcastTo(sh);
                        const b = t.operand(ids[1]).broadcastTo(sh);
                        const one = Tensor.scalar(1, a.dtype()).broadcastTo(sh);
                        const da = dT(&t, &tan, ids[0]).broadcastTo(sh);
                        const db = dT(&t, &tan, ids[1]).broadcastTo(sh);
                        break :blk b.mul(a.pow(b.sub(one))).mul(da).add(node.tensor.mul(a.log()).mul(db));
                    },
                    .matmul => |ids| blk: {
                        const a = t.operand(ids[0]);
                        const b = t.operand(ids[1]);
                        break :blk dT(&t, &tan, ids[0]).matmul(b).add(a.matmul(dT(&t, &tan, ids[1])));
                    },
                    .bmm => |ids| blk: {
                        const a = t.operand(ids[0]);
                        const b = t.operand(ids[1]);
                        break :blk dT(&t, &tan, ids[0]).bmm(b).add(a.bmm(dT(&t, &tan, ids[1])));
                    },
                    .transpose => |tr| dT(&t, &tan, tr.a).transpose(tr.perm.buf[0..tr.perm.len]),
                    .sum => |s| blk: {
                        var d = dT(&t, &tan, s.a);
                        for (s.axes.buf[0..s.axes.len]) |ax| d = d.sumAxis(@intCast(ax));
                        break :blk d;
                    },
                    .mean => |m| blk: {
                        var d = dT(&t, &tan, m.a);
                        for (m.axes.buf[0..m.axes.len]) |ax| d = d.sumAxis(@intCast(ax));
                        break :blk d.scale(1.0 / @as(f64, @floatFromInt(m.count)));
                    },
                    .max, .min => |s| blk: {
                        const a = t.operand(s.a);
                        const y = node.tensor.broadcastTo(a.shape());
                        const mask = Tensor.fromZml(a.z.cmp(.EQ, y.z).convert(a.dtype()));
                        const cnt = mask.sumAxis(s.axes.buf[0]).broadcastTo(a.shape());
                        break :blk dT(&t, &tan, s.a).mul(mask).div(cnt);
                    },
                    .softmax => |s| blk: {
                        const y = node.tensor;
                        const da = dT(&t, &tan, s.a);
                        const row = da.mul(y).sumAxis(s.axis).broadcastTo(y.shape());
                        break :blk y.mul(da.sub(row));
                    },
                    .topk_indices, .cmp => null,
                    .topk_values => |tk| blk: {
                        // tangent_out[..., k] = da[..., idx[..., k]] via one-hot mask.
                        const a = t.operand(tk.a);
                        const indices = t.operand(tk.indices);
                        const da = dT(&t, &tan, tk.a);
                        const r = a.rank();
                        const E = a.dim(r - 1);
                        var d1: [tape.MAX_RANK]i64 = undefined;
                        for (0..r) |j| d1[j] = indices.dim(j);
                        d1[r] = 1;
                        var dE = d1;
                        dE[r] = E;
                        const shE = zml.Shape.init(dE[0 .. r + 1], indices.dtype());
                        const idx_b = indices.reshape(d1[0 .. r + 1]).broadcastTo(shE);
                        const vocab = Tensor.iota(shE, @intCast(r));
                        const mask = idx_b.cmp(vocab, .EQ).convert(da.dtype());
                        // da[..., E] -> [..., 1, E] -> broadcast [..., k, E]
                        var da_dims: [tape.MAX_RANK]i64 = undefined;
                        for (0..r - 1) |j| da_dims[j] = da.dim(j);
                        da_dims[r - 1] = 1;
                        da_dims[r] = E;
                        const da_exp = da.reshape(da_dims[0 .. r + 1]).broadcastTo(shE);
                        break :blk mask.mul(da_exp).sumAxis(@intCast(r)).reshape(indices.dims());
                    },
                    .select => |s| Tensor.select(t.operand(s.pred), dT(&t, &tan, s.on_true), dT(&t, &tan, s.on_false)),
                    .reshape => |id| dT(&t, &tan, id).reshape(node.tensor.dims()),
                    .broadcast => |id| dT(&t, &tan, id).broadcastTo(node.tensor.shape()),
                    .convert => |id| dT(&t, &tan, id).convert(node.tensor.dtype()),
                    .ste_quant => |id| dT(&t, &tan, id),
                    .slice => |s| dT(&t, &tan, s.a).slice1d(s.ax, s.start, s.len),
                    .concat => |cc| blk: {
                        var buf: [512]Tensor = undefined;
                        for (cc.inputs, 0..) |id, k| buf[k] = dT(&t, &tan, id);
                        break :blk Tensor.concat(buf[0..cc.inputs.len], cc.ax);
                    },
                    .gather => |g| Tensor.gatherRows(dT(&t, &tan, g.table), t.operand(g.indices)),
                };
                if (d) |dd| tan.put(alloc, @intCast(i), dd) catch @panic("OOM");
            }
            const out_tan = tan.get(t.ref(value)) orelse value.zerosLike();
            return .{ .value = value, .tangent = out_tan };
        }
    };
}
