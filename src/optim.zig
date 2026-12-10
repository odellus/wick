//! Optimizers as pure tensor functions, compilable into the training step.
const Tensor = @import("tensor.zig").Tensor;

/// SGD: params - lr * grads, donating each parameter's input buffer to its
/// updated output so training runs without host/device transfers.
pub fn sgd(params: anytype, grads: @TypeOf(params), comptime lr: f32) @TypeOf(params) {
    const P = @TypeOf(params);
    if (P == Tensor) {
        return params.sub(grads.scale(lr)).reuseBuffer(params);
    }
    var out: P = undefined;
    inline for (@typeInfo(P).@"struct".field_names) |fname| {
        const p = @field(params, fname);
        const g = @field(grads, fname);
        const F = @TypeOf(p);
        if (F == Tensor) {
            @field(out, fname) = p.sub(g.scale(lr)).reuseBuffer(p);
        } else if (@typeInfo(F) == .@"struct") {
            @field(out, fname) = sgd(p, g, lr);
        } else {
            @field(out, fname) = p;
        }
    }
    return out;
}
