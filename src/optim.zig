//! Optimizers as pure tensor functions, compilable into the training step.
const std = @import("std");
const Tensor = @import("tensor.zig").Tensor;

/// SGD: params - lr * grads, donating each parameter's input buffer to its
/// updated output so training runs without host/device transfers.
pub fn sgd(params: anytype, grads: @TypeOf(params), comptime lr: f32) @TypeOf(params) {
    const P = @TypeOf(params);
    if (P == Tensor) {
        return params.sub(grads.scale(lr)).reuseBuffer(params);
    }
    switch (@typeInfo(P)) {
        .@"struct" => |si| {
            var out: P = undefined;
            inline for (si.field_names) |fname| {
                @field(out, fname) = sgd(@field(params, fname), @field(grads, fname), lr);
            }
            return out;
        },
        .array => {
            var out: P = undefined;
            for (params, grads, 0..) |p, g, i| out[i] = sgd(p, g, lr);
            return out;
        },
        .@"union" => return switch (params) {
            inline else => |p, tag| @unionInit(P, @tagName(tag), sgd(p, @field(grads, @tagName(tag)), lr)),
        },
        .optional => {
            if (params) |p| return sgd(p, grads.?, lr);
            return null;
        },
        .pointer => |pi| {
            if (pi.size == .slice) {
                const out = std.heap.page_allocator.alloc(pi.child, params.len) catch @panic("OOM");
                for (params, grads, 0..) |p, g, i| out[i] = sgd(p, g, lr);
                return out;
            }
            return params;
        },
        else => return params,
    }
}

// ---- Adam / AdamW (bias-corrected, donated state) ----

const zml = @import("zml");

/// First/second moment estimates for one tensor parameter.
pub const Moment = struct { m: Tensor, v: Tensor };

/// Optimizer state mirroring a parameter struct, with each `Tensor` leaf
/// replaced by its `Moment` pair.
pub fn State(comptime P: type) type {
    return zml.meta.MapType(Tensor, Moment).map(P);
}

pub const AdamConfig = struct {
    lr: f32 = 1e-3,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    weight_decay: f32 = 0.0,
    /// true = AdamW (decoupled weight decay); false = Adam (L2 into the grad).
    decoupled: bool = true,
};

fn adamLeaf(p: Tensor, g: Tensor, s: Moment, t: Tensor, comptime cfg: AdamConfig) struct { Tensor, Moment } {
    const dt = p.dtype();
    var grad = g;
    if (!cfg.decoupled and cfg.weight_decay != 0) {
        grad = grad.add(p.scale(cfg.weight_decay));
    }
    const one = Tensor.scalar(1, dt);
    const m = s.m.scale(cfg.beta1).add(grad.scale(1 - cfg.beta1));
    const v = s.v.scale(cfg.beta2).add(grad.square().scale(1 - cfg.beta2));
    const bc1 = one.sub(Tensor.scalar(cfg.beta1, dt).pow(t));
    const bc2 = one.sub(Tensor.scalar(cfg.beta2, dt).pow(t));
    const m_hat = m.div(bc1);
    const v_hat = v.div(bc2);
    const denom = v_hat.sqrt().add(Tensor.scalar(cfg.eps, dt));
    var upd = m_hat.div(denom);
    if (cfg.decoupled and cfg.weight_decay != 0) {
        upd = upd.add(p.scale(cfg.weight_decay));
    }
    const new_p = p.sub(upd.scale(cfg.lr)).reuseBuffer(p);
    return .{ new_p, .{ .m = m.reuseBuffer(s.m), .v = v.reuseBuffer(s.v) } };
}

fn adamWalk(params: anytype, grads: @TypeOf(params), state: State(@TypeOf(params)), t: Tensor, comptime cfg: AdamConfig) struct { @TypeOf(params), State(@TypeOf(params)) } {
    const P = @TypeOf(params);
    const S = State(P);
    if (P == Tensor) {
        const r = adamLeaf(params, grads, state, t, cfg);
        return .{ r[0], r[1] };
    }
    switch (@typeInfo(P)) {
        .@"struct" => |si| {
            var out_p: P = undefined;
            var out_s: S = undefined;
            inline for (si.field_names) |fname| {
                const r = adamWalk(@field(params, fname), @field(grads, fname), @field(state, fname), t, cfg);
                @field(out_p, fname) = r[0];
                @field(out_s, fname) = r[1];
            }
            return .{ out_p, out_s };
        },
        .array => {
            var out_p: P = undefined;
            var out_s: S = undefined;
            for (params, grads, state, 0..) |p, g, s, i| {
                const r = adamWalk(p, g, s, t, cfg);
                out_p[i] = r[0];
                out_s[i] = r[1];
            }
            return .{ out_p, out_s };
        },
        .@"union" => return switch (params) {
            inline else => |p, tag| blk: {
                const r = adamWalk(p, @field(grads, @tagName(tag)), @field(state, @tagName(tag)), t, cfg);
                break :blk .{ @unionInit(P, @tagName(tag), r[0]), @unionInit(S, @tagName(tag), r[1]) };
            },
        },
        .optional => {
            if (params) |p| {
                const r = adamWalk(p, grads.?, state.?, t, cfg);
                return .{ r[0], r[1] };
            }
            return .{ null, null };
        },
        .pointer => |pi| {
            if (pi.size == .slice) {
                const out_p = std.heap.page_allocator.alloc(pi.child, params.len) catch @panic("OOM");
                const out_s = std.heap.page_allocator.alloc(@typeInfo(S).pointer.child, params.len) catch @panic("OOM");
                for (params, grads, state, 0..) |p, g, s, i| {
                    const r = adamWalk(p, g, s, t, cfg);
                    out_p[i] = r[0];
                    out_s[i] = r[1];
                }
                return .{ out_p, out_s };
            }
            return .{ params, state };
        },
        else => return .{ params, state },
    }
}

/// Adam/AdamW update. `step` is a scalar tensor counting updates already done
/// (starts at 0); bias correction uses `t = step + 1`. Returns updated params,
/// updated moment state, and `step + 1`. Parameter and moment input buffers are
/// donated to their outputs, so training runs without host round-trips.
pub fn adam(params: anytype, grads: @TypeOf(params), state: State(@TypeOf(params)), step: Tensor, comptime cfg: AdamConfig) struct { params: @TypeOf(params), state: State(@TypeOf(params)), step: Tensor } {
    const t = step.add(Tensor.scalar(1, step.dtype()));
    const r = adamWalk(params, grads, state, t, cfg);
    return .{ .params = r[0], .state = r[1], .step = t.reuseBuffer(step) };
}

/// AdamW with the given config (decoupled weight decay).
pub fn adamw(params: anytype, grads: @TypeOf(params), state: State(@TypeOf(params)), step: Tensor, comptime cfg: AdamConfig) @TypeOf(adam(params, grads, state, step, cfg)) {
    comptime var c = cfg;
    c.decoupled = true;
    return adam(params, grads, state, step, c);
}
