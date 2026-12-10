//! Numerical correctness tests for Wick AD.
//! Everything runs through the real ZML compiler (no eager mode, no mocks).
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick.zig");
const Tensor = wick.Tensor;

const alloc = std.testing.allocator;

fn io() std.Io {
    return std.testing.io;
}

fn bufFrom(comptime T: type, shape: zml.Shape, data: *const T, platform: *const zml.Platform) !zml.Buffer {
    return .fromSlice(io(), platform, zml.Slice.init(shape, std.mem.asBytes(data)));
}

test "grad of sum(x^2) is 2x" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(x: Tensor) Tensor {
            return x.square().sumAll();
        }
    }.f;
    const gf = struct {
        fn g(x: Tensor) Tensor {
            return wick.grad(f).call(.{x});
        }
    }.g;

    const x_spec: zml.Tensor = .init(.{4}, .f32);
    var exe = try wick.jit(gf).compile(alloc, io(), platform, .{x_spec}, .{});
    defer exe.deinit();

    const data = [4]f32{ 1, -2, 3, 0.5 };
    var x_buf = try bufFrom([4]f32, x_spec.shape(), &data, platform);
    defer x_buf.deinit();
    var g_buf = try exe.eval(alloc, io(), .{x_buf});
    defer g_buf.deinit();
    const g = try g_buf.getValue([4]f32, io());
    for (data, g) |x, gi| try std.testing.expectApproxEqAbs(2 * x, gi, 1e-5);
}

test "diamond: grad of sum(x*x + x) is 2x+1 (shared variable accumulation)" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(x: Tensor) Tensor {
            return x.square().add(x).sumAll();
        }
    }.f;
    const gf = struct {
        fn g(x: Tensor) Tensor {
            return wick.grad(f).call(.{x});
        }
    }.g;
    const x_spec: zml.Tensor = .init(.{3}, .f32);
    var exe = try wick.jit(gf).compile(alloc, io(), platform, .{x_spec}, .{});
    defer exe.deinit();
    const data = [3]f32{ 0.25, -1.5, 4 };
    var x_buf = try bufFrom([3]f32, x_spec.shape(), &data, platform);
    defer x_buf.deinit();
    var g_buf = try exe.eval(alloc, io(), .{x_buf});
    defer g_buf.deinit();
    const g = try g_buf.getValue([3]f32, io());
    for (data, g) |x, gi| try std.testing.expectApproxEqAbs(2 * x + 1, gi, 1e-5);
}

test "higher-order: grad(grad(sum(x^3))) is 6x" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(x: Tensor) Tensor {
            return x.mul(x).mul(x).sumAll();
        }
    }.f;
    const df = struct {
        fn df(x: Tensor) Tensor {
            // grad(f) is the vector 3x^2; sum it to a scalar so the outer
            // grad yields the Hessian diagonal 6x (JAX semantics).
            return wick.grad(f).call(.{x}).sumAll();
        }
    }.df;
    const ddf = struct {
        fn ddf(x: Tensor) Tensor {
            return wick.grad(df).call(.{x});
        }
    }.ddf;
    const x_spec: zml.Tensor = .init(.{3}, .f32);
    var exe = try wick.jit(ddf).compile(alloc, io(), platform, .{x_spec}, .{});
    defer exe.deinit();
    const data = [3]f32{ 0.5, -1, 2 };
    var x_buf = try bufFrom([3]f32, x_spec.shape(), &data, platform);
    defer x_buf.deinit();
    var g_buf = try exe.eval(alloc, io(), .{x_buf});
    defer g_buf.deinit();
    const g = try g_buf.getValue([3]f32, io());
    for (data, g) |x, gi| try std.testing.expectApproxEqAbs(6 * x, gi, 1e-4);
}

test "disconnected: gradient of unused variable is zero" {
    const platform = zml.testing.env();
    const P = struct { x: Tensor, y: Tensor };
    const f = struct {
        fn f(p: P) Tensor {
            return p.x.square().sumAll();
        }
    }.f;
    const gf = struct {
        fn g(p: P) P {
            return wick.grad(f).call(.{p});
        }
    }.g;
    const spec: wick.Lowered(P) = .{ .x = .init(.{2}, .f32), .y = .init(.{2}, .f32) };
    var exe = try wick.jit(gf).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    const xd = [2]f32{ 3, 4 };
    const yd = [2]f32{ 9, 9 };
    var xb = try bufFrom([2]f32, spec.x.shape(), &xd, platform);
    defer xb.deinit();
    var yb = try bufFrom([2]f32, spec.y.shape(), &yd, platform);
    defer yb.deinit();
    var runner = try exe.runner(alloc);
    defer runner.deinit(alloc);
    var gx: zml.Buffer = undefined;
    var gy: zml.Buffer = undefined;
    runner.run(io(), .{.{ xb, yb }}, .{ .{ &gx, &gy } }, .{ .wait = true });
    defer gx.deinit();
    defer gy.deinit();
    const gxv = try gx.getValue([2]f32, io());
    const gyv = try gy.getValue([2]f32, io());
    try std.testing.expectApproxEqAbs(@as(f32, 6), gxv[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 8), gxv[1], 1e-5);
    try std.testing.expectEqual(@as(f32, 0), gyv[0]);
    try std.testing.expectEqual(@as(f32, 0), gyv[1]);
}

test "matmul + broadcast MSE gradients match finite differences" {
    const platform = zml.testing.env();
    const P = struct { w: Tensor, b: Tensor };
    const loss = struct {
        fn loss(p: P, x: Tensor, y: Tensor) Tensor {
            const pred = x.matmul(p.w).add(p.b);
            const d = pred.sub(y);
            return d.square().meanAll();
        }
    }.loss;
    const vg_fn = struct {
        fn vg(p: P, x: Tensor, y: Tensor) struct { Tensor, P } {
            const r = wick.valueAndGrad(loss).call(.{ p, x, y });
            return .{ r.value, r.grads };
        }
    }.vg;

    const x_spec: zml.Tensor = .init(.{ 4, 3 }, .f32);
    const y_spec: zml.Tensor = .init(.{ 4, 2 }, .f32);
    const p_spec: wick.Lowered(P) = .{ .w = .init(.{ 3, 2 }, .f32), .b = .init(.{2}, .f32) };

    var loss_exe = try wick.jit(loss).compile(alloc, io(), platform, .{ p_spec, x_spec, y_spec }, .{});
    defer loss_exe.deinit();
    var vg_exe = try wick.jit(vg_fn).compile(alloc, io(), platform, .{ p_spec, x_spec, y_spec }, .{});
    defer vg_exe.deinit();

    var prng: std.Random.DefaultPrng = .init(42);
    const rnd = prng.random();
    var xd: [4][3]f32 = undefined;
    var yd: [4][2]f32 = undefined;
    var wd: [3][2]f32 = undefined;
    var bd: [2]f32 = undefined;
    for (&xd) |*row| {
        for (row) |*v| v.* = rnd.float(f32) - 0.5;
    }
    for (&yd) |*row| {
        for (row) |*v| v.* = rnd.float(f32) - 0.5;
    }
    for (&wd) |*row| {
        for (row) |*v| v.* = rnd.float(f32) - 0.5;
    }
    for (&bd) |*v| v.* = rnd.float(f32) - 0.5;

    var xb = try bufFrom([4][3]f32, x_spec.shape(), &xd, platform);
    defer xb.deinit();
    var yb = try bufFrom([4][2]f32, y_spec.shape(), &yd, platform);
    defer yb.deinit();
    var wb = try bufFrom([3][2]f32, p_spec.w.shape(), &wd, platform);
    defer wb.deinit();
    var bb = try bufFrom([2]f32, p_spec.b.shape(), &bd, platform);
    defer bb.deinit();

    // Analytic gradients via compiled valueAndGrad.
    var runner = try vg_exe.runner(alloc);
    defer runner.deinit(alloc);
    var loss_buf: zml.Buffer = undefined;
    var gw: zml.Buffer = undefined;
    var gb: zml.Buffer = undefined;
    runner.run(io(), .{ .{ wb, bb }, xb, yb }, .{ &loss_buf, .{ &gw, &gb } }, .{ .wait = true });
    defer loss_buf.deinit();
    defer gw.deinit();
    defer gb.deinit();
    const gwv = try gw.getValue([3][2]f32, io());
    const gbv = try gb.getValue([2]f32, io());

    // Finite differences on the compiled loss.
    const eps: f32 = 1e-3;
    var loss_runner = try loss_exe.runner(alloc);
    defer loss_runner.deinit(alloc);
    const evalLoss = struct {
        fn call(r: *zml.Exe.Runner, w: *const [3][2]f32, b: *const [2]f32, x: zml.Buffer, y: zml.Buffer, plat: *const zml.Platform) f32 {
            var wbuf = bufFrom([3][2]f32, .init(.{ 3, 2 }, .f32), w, plat) catch unreachable;
            defer wbuf.deinit();
            var bbuf = bufFrom([2]f32, .init(.{2}, .f32), b, plat) catch unreachable;
            defer bbuf.deinit();
            var out: zml.Buffer = undefined;
            r.run(io(), .{ .{ wbuf, bbuf }, x, y }, .{&out}, .{ .wait = true });
            defer out.deinit();
            return out.getValue(f32, io()) catch unreachable;
        }
    }.call;

    for (0..3) |i| {
        for (0..2) |j| {
            const orig = wd[i][j];
            wd[i][j] = orig + eps;
            const lp = evalLoss(&loss_runner, &wd, &bd, xb, yb, platform);
            wd[i][j] = orig - eps;
            const lm = evalLoss(&loss_runner, &wd, &bd, xb, yb, platform);
            wd[i][j] = orig;
            const fd = (lp - lm) / (2 * eps);
            try std.testing.expectApproxEqRel(fd, gwv[i][j], 2e-2);
        }
    }
    for (0..2) |j| {
        const orig = bd[j];
        bd[j] = orig + eps;
        const lp = evalLoss(&loss_runner, &wd, &bd, xb, yb, platform);
        bd[j] = orig - eps;
        const lm = evalLoss(&loss_runner, &wd, &bd, xb, yb, platform);
        bd[j] = orig;
        const fd = (lp - lm) / (2 * eps);
        try std.testing.expectApproxEqRel(fd, gbv[j], 2e-2);
    }
}
