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
pub const vmap = @import("vmap.zig").vmap;
pub const optim = @import("optim.zig");
pub const nn = @import("nn.zig");
pub const quant = @import("quant.zig");
pub const affine = @import("affine.zig");
pub const i8wmma = @import("i8wmma.zig");
pub const flash = @import("flash.zig");
pub const fused = @import("fused.zig");
pub const gguf = @import("gguf.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const models = struct {
    pub const qwen4 = @import("models/qwen4.zig");
};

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
        .array => {
            var out: Lifted(T) = undefined;
            for (v, 0..) |elem, i| out[i] = liftWalk(elem);
            return out;
        },
        .@"union" => return switch (v) {
            inline else => |payload, tag| @unionInit(Lifted(T), @tagName(tag), liftWalk(payload)),
        },
        .optional => {
            if (v) |payload| return liftWalk(payload);
            return null;
        },
        .pointer => |p| {
            if (p.size == .slice) {
                const out = std.heap.page_allocator.alloc(@typeInfo(Lifted(T)).pointer.child, v.len) catch @panic("OOM");
                for (v, 0..) |elem, i| out[i] = liftWalk(elem);
                return out;
            }
            return v;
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
        .array => {
            var out: Lowered(T) = undefined;
            for (v, 0..) |elem, i| out[i] = lowerWalk(elem);
            return out;
        },
        .@"union" => return switch (v) {
            inline else => |payload, tag| @unionInit(Lowered(T), @tagName(tag), lowerWalk(payload)),
        },
        .optional => {
            if (v) |payload| return lowerWalk(payload);
            return null;
        },
        .pointer => |p| {
            if (p.size == .slice) {
                const out = std.heap.page_allocator.alloc(@typeInfo(Lowered(T)).pointer.child, v.len) catch @panic("OOM");
                for (v, 0..) |elem, i| out[i] = lowerWalk(elem);
                return out;
            }
            return v;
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
        .array => |a| {
            var out: Target = undefined;
            for (v, 0..) |elem, i| out[i] = liftTo(a.child, elem);
            return out;
        },
        .@"union" => return switch (v) {
            inline else => |payload, tag| @unionInit(Target, @tagName(tag), liftTo(@FieldType(Target, @tagName(tag)), payload)),
        },
        .optional => |o| {
            if (v) |payload| return liftTo(o.child, payload);
            return null;
        },
        .pointer => |p| {
            if (p.size == .slice) {
                const out = std.heap.page_allocator.alloc(p.child, v.len) catch @panic("OOM");
                for (v, 0..) |elem, i| out[i] = liftTo(p.child, elem);
                return out;
            }
            return v;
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

        const CacheEntry = struct { key: u64, exe: *zml.Exe };
        threadlocal var cache: std.ArrayListUnmanaged(CacheEntry) = .empty;

        fn hashWalk(h: *std.hash.Wyhash, v: anytype) void {
            const T = @TypeOf(v);
            if (T == zml.Tensor) {
                const dt: u8 = @intFromEnum(v.dtype());
                const rk: u8 = v.rank();
                h.update(&.{dt});
                h.update(&.{rk});
                for (v.dims()) |d| h.update(std.mem.asBytes(&d));
                return;
            }
            switch (@typeInfo(T)) {
                .@"struct" => |s| inline for (s.field_names) |fname| {
                    hashWalk(h, @field(v, fname));
                },
                .array => for (v) |elem| hashWalk(h, elem),
                .@"union" => switch (v) {
                    inline else => |payload| hashWalk(h, payload),
                },
                .optional => if (v) |payload| hashWalk(h, payload),
                .pointer => |p| if (p.size == .slice) {
                    for (v) |elem| hashWalk(h, elem);
                },
                else => {},
            }
        }

        fn sigHash(args: ZArgs) u64 {
            var h = std.hash.Wyhash.init(0);
            hashWalk(&h, args);
            return h.final();
        }

        /// Shape-keyed caching compile. Returns a BORROWED executable owned by
        /// the cache (do not `deinit` it); a second call with the same shape
        /// signature is a cache hit and does not recompile.
        pub fn cached(
            allocator: std.mem.Allocator,
            io: std.Io,
            platform: *const zml.Platform,
            args: ZArgs,
            opts: zml.Compiler.Options,
        ) !*const zml.Exe {
            _ = allocator;
            const key = sigHash(args);
            for (cache.items) |entry| {
                if (entry.key == key) return entry.exe;
            }
            // Cached executables live for the program; use page_allocator so
            // they are independent of (and not leak-tracked by) the caller's
            // allocator.
            const exe = try platform.compileFn(std.heap.page_allocator, io, wrapper, .{args}, opts);
            const slot = try std.heap.page_allocator.create(zml.Exe);
            slot.* = exe;
            try cache.append(std.heap.page_allocator, .{ .key = key, .exe = slot });
            return slot;
        }
    };
}
