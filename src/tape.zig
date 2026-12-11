//! Wengert tape: a linear SSA record of Wick operations, used for reverse-mode AD.
//!
//! Tapes form a stack (supporting higher-order differentiation). Every Wick op
//! records into *all* active tapes. Node identity is keyed by `zml.Tensor.Id`
//! (ZML's globally unique SSA id), so Wick never stores MLIR pointers itself.
const std = @import("std");
const zml = @import("zml");

const Tensor = @import("tensor.zig").Tensor;

pub const NodeId = u32;
/// Input that has no gradient in this tape (created outside it, or a constant).
pub const EXTERNAL: NodeId = std.math.maxInt(NodeId);
pub const MAX_RANK = 8;
pub const MAX_TAPES = 8;

pub const Axes = struct { buf: [MAX_RANK]u3 = undefined, len: u3 = 0 };

/// Shared payload for single/multi-axis keepdims reductions (max/min).
pub const AxisReduce = struct { a: NodeId, axes: Axes };

/// Elementwise unary primitives with known VJPs.
pub const UnaryOp = enum { exp, log, sqrt, rsqrt, sin, cos, tanh, abs, sigmoid, relu, sign, erf };

pub const Op = union(enum) {
    leaf,
    constant,
    add: [2]NodeId,
    sub: [2]NodeId,
    mul: [2]NodeId,
    div: [2]NodeId,
    neg: NodeId,
    unary: struct { op: UnaryOp, a: NodeId },
    /// Elementwise max/min of two (broadcast-compatible) operands.
    maximum: [2]NodeId,
    minimum: [2]NodeId,
    /// Elementwise power a^b.
    pow: [2]NodeId,
    /// 2-D matmul: a[m,k] @ b[k,n].
    matmul: [2]NodeId,
    /// Batched matmul: a[B,m,k] @ b[B,k,n] -> [B,m,n].
    bmm: [2]NodeId,
    transpose: struct { a: NodeId, perm: Axes },
    /// Reduction over `axes`, keepdims (reduced axes become size 1).
    sum: struct { a: NodeId, axes: Axes },
    mean: struct { a: NodeId, axes: Axes, count: i64 },
    max: AxisReduce,
    min: AxisReduce,
    softmax: struct { a: NodeId, axis: u3 },
    /// Static slice on one axis: [start, start+len).
    slice: struct { a: NodeId, ax: u3, start: i64, len: i64 },
    concat: struct { inputs: []const NodeId, ax: u3 },
    /// Row gather (embedding): table[V,D] indexed by indices[N] -> [N,D].
    gather: struct { table: NodeId, indices: NodeId },
    /// Top-k along the LAST axis, descending. Indices are i32 (no gradient);
    /// values carry the gradient, scattered back through `indices`.
    topk_indices: struct { a: NodeId, k: u32 },
    topk_values: struct { a: NodeId, indices: NodeId },
    /// Elementwise comparison -> bool (no gradient). dir: stablehlo direction.
    cmp: struct { a: NodeId, b: NodeId, dir: u8 },
    /// pred ? on_true : on_false; pred is bool (no gradient), same shapes.
    select: struct { pred: NodeId, on_true: NodeId, on_false: NodeId },
    reshape: NodeId,
    /// Explicit broadcast_in_dim to the node's shape.
    broadcast: NodeId,
    convert: NodeId,
    /// Straight-through quantize+dequantize: forward rounds to an INT4 grid,
    /// backward/JVP pass the (co)tangent through unchanged (STE).
    ste_quant: NodeId,
};

pub const Node = struct {
    op: Op,
    /// The output tensor of this op (shape + ZML value), used to reconstruct
    /// operands during the backward pass.
    tensor: Tensor,
};

pub const Tape = struct {
    arena: std.heap.ArenaAllocator,
    nodes: std.ArrayList(Node) = .empty,
    index: std.AutoArrayHashMapUnmanaged(zml.Tensor.Id, NodeId) = .empty,

    pub fn init(alloc: std.mem.Allocator) Tape {
        return .{ .arena = .init(alloc) };
    }

    pub fn deinit(self: *Tape) void {
        self.arena.deinit();
    }

    pub fn allocator(self: *Tape) std.mem.Allocator {
        return self.arena.allocator();
    }

    pub fn push(self: *Tape) void {
        std.debug.assert(depth < MAX_TAPES);
        stack[depth] = self;
        depth += 1;
    }

    pub fn pop() void {
        std.debug.assert(depth > 0);
        depth -= 1;
    }

    pub fn ref(self: *const Tape, t: Tensor) NodeId {
        return self.index.get(t.z.id) orelse EXTERNAL;
    }

    pub fn put(self: *Tape, out: Tensor, op: Op) void {
        const id: NodeId = @intCast(self.nodes.items.len);
        self.nodes.append(self.allocator(), .{ .op = op, .tensor = out }) catch @panic("OOM");
        self.index.put(self.allocator(), out.z.id, id) catch @panic("OOM");
    }

    pub fn operand(self: *const Tape, id: NodeId) Tensor {
        std.debug.assert(id != EXTERNAL);
        return self.nodes.items[id].tensor;
    }
};

threadlocal var stack: [MAX_TAPES]*Tape = undefined;
threadlocal var depth: usize = 0;

pub fn active() []const *Tape {
    return stack[0..depth];
}
