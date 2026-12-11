//! Neural-network layers built from Wick tensors.
//!
//! Layers are plain structs of `Tensor` parameters with a `forward` method, so
//! they compose with `grad`/`valueAndGrad` (which recurse struct leaves) and
//! with the optimizers. Initialization is host-side (fill arrays, upload as
//! buffers); the traced forward pass is device-only.
const std = @import("std");
const zml = @import("zml");
const Tensor = @import("tensor.zig").Tensor;

pub const Activation = enum { identity, relu, gelu, silu, tanh, sigmoid };

pub fn applyActivation(x: Tensor, comptime act: Activation) Tensor {
    return switch (act) {
        .identity => x,
        .relu => x.relu(),
        .gelu => x.gelu(),
        .silu => x.silu(),
        .tanh => x.tanh(),
        .sigmoid => x.sigmoid(),
    };
}

/// Affine layer: `x @ w + b`, with `w: [in, out]`, `b: [out]`.
pub const Linear = struct {
    w: Tensor,
    b: Tensor,

    pub fn forward(self: Linear, x: Tensor) Tensor {
        return x.matmul(self.w).add(self.b);
    }
};

/// Multi-layer perceptron from a comptime list of layer sizes
/// (`[in, h1, ..., out]`). Holds one `Linear` per adjacent pair; `forward`
/// applies `act` between layers (the output layer stays linear). The layer
/// tuple is a struct of Tensors, so AD and optimizers recurse it.
pub fn MLP(comptime sizes: []const usize) type {
    const n = sizes.len - 1;
    const types: [n]type = @splat(Linear);
    const Layers = @Tuple(&types);
    return struct {
        const Self = @This();
        layers: Layers,

        pub fn forward(self: Self, x: Tensor, comptime act: Activation) Tensor {
            var h = x;
            inline for (0..n) |i| {
                h = self.layers[i].forward(h);
                if (i < n - 1) h = applyActivation(h, act);
            }
            return h;
        }
    };
}

/// He-normal initialization for a ReLU-ish linear layer: weights ~ N(0, 2/in),
/// biases zero. Fills host arrays ready for `zml.Buffer.fromSlice`.
pub fn initLinear(rnd: std.Random, comptime in: usize, comptime out: usize, w: *[in][out]f32, b: *[out]f32) void {
    const stddev = @sqrt(2.0 / @as(f32, @floatFromInt(in)));
    for (w) |*row| {
        for (row) |*v| v.* = rnd.floatNorm(f32) * stddev;
    }
    for (b) |*v| v.* = 0;
}
