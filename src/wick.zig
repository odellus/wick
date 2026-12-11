//! Wick: JAX-inspired differentiable programming for Zig, on ZML.
//!
//! Three layers:
//!   * `Tensor` — tracing tensor API over ZML (ZML owns MLIR + execution).
//!   * `grad` / `valueAndGrad` — composable function transformations (AD).
//!   * `optim` — pure-tensor optimizers compilable into training steps.
const std = @import("std");

pub const zml = @import("zml");
pub const Tensor = @import("tensor.zig").Tensor;
pub const tape = @import("tape.zig");
const grad_mod = @import("grad.zig");
pub const grad = grad_mod.grad;
pub const valueAndGrad = grad_mod.valueAndGrad;
pub const vjp = grad_mod.vjp;
pub const jvp = grad_mod.jvp;
pub const optim = @import("optim.zig");

test {
    std.testing.refAllDecls(@This());
    _ = @import("tests.zig");
}

/// Struct type with `zml.Tensor` leaves replaced by Wick `Tensor`.
pub fn Lifted(comptime T: type) type {
    return zml.meta.MapType(zml.Tensor, Tensor).map(T);
}

/// Struct type with Wick `Tensor` leaves replaced by `zml.Tensor`.
pub fn Lowered(comptime T: type) type {
    return zml.meta.MapType(Tensor, zml.Tensor).map(T);
}

fn liftWalk(v: anytype) Lifted(@TypeOf(v)) {
    const T = @TypeOf(v);
    if (T == zml.Tensor) return .{ .z = v };
    switch (@typeInfo(T)) {
        .@"struct" => |s| {
            var out: Lifted(T) = undefined;
            inline for (s.field_names) |fname| {
                @field(out, fname) = liftWalk(@field(v, fname));
            }
            return out;
        },
        else => return v,
    }
}

fn lowerWalk(v: anytype) Lowered(@TypeOf(v)) {
    const T = @TypeOf(v);
    if (T == Tensor) return v.z;
    switch (@typeInfo(T)) {
        .@"struct" => |s| {
            var out: Lowered(T) = undefined;
            inline for (s.field_names) |fname| {
                @field(out, fname) = lowerWalk(@field(v, fname));
            }
            return out;
        },
        else => return v,
    }
}

/// Lift a ZML-facing value (struct of `zml.Tensor`) into Wick tensors.
pub fn lift(v: anytype) Lifted(@TypeOf(v)) {
    return liftWalk(v);
}

/// Lift into an exact target type (Zig structs are nominal, so `@call` needs
/// the declared parameter type, not a structurally-identical anonymous one).
fn liftTo(comptime Target: type, v: anytype) Target {
    if (Target == Tensor) return .{ .z = v };
    switch (@typeInfo(Target)) {
        .@"struct" => |s| {
            var out: Target = undefined;
            inline for (s.field_names, s.field_types) |fname, FType| {
                @field(out, fname) = liftTo(FType, @field(v, fname));
            }
            return out;
        },
        else => return v,
    }
}

/// Lower a Wick value back to ZML tensors (for executable boundaries).
pub fn lower(v: anytype) Lowered(@TypeOf(v)) {
    return lowerWalk(v);
}

/// Compile a Wick-native function. Arguments and results are described with
/// `zml.Tensor` shapes; the wrapper lifts them at the trace boundary.
/// This is the seed of `jit`: ZML already compiles once per shape signature.
pub fn jit(comptime f: anytype) type {
    const F = @TypeOf(f);
    const Args = std.meta.ArgsTuple(F);
    const Ret = @typeInfo(F).@"fn".return_type.?;
    const ZArgs = Lowered(Args);
    const ZRet = Lowered(Ret);
    return struct {
        pub fn compile(
            allocator: std.mem.Allocator,
            io: std.Io,
            platform: *const zml.Platform,
            args: ZArgs,
            opts: zml.Compiler.Options,
        ) !zml.Exe {
            return platform.compileFn(allocator, io, wrapper, .{args}, opts);
        }

        pub fn wrapper(args: ZArgs) ZRet {
            var wargs: Args = undefined;
            inline for (@typeInfo(Args).@"struct".field_types, 0..) |FType, i| {
                wargs[i] = liftTo(FType, args[i]);
            }
            const ret = @call(.auto, f, wargs);
            return lower(ret);
        }
    };
}
