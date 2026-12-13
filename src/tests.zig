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


// ---- Phase 4: expanded AD op coverage ----

fn eval1(exe: *const zml.Exe, pert: anytype, platform: *const zml.Platform) !f32 {
    const N = pert.len;
    var b = try bufFrom(@TypeOf(pert.*), .init(.{N}, .f32), pert, platform);
    defer b.deinit();
    var out = try exe.eval(alloc, io(), .{b});
    defer out.deinit();
    return out.getValue(f32, io());
}

/// Compile f and grad(f) for a 1-D input; compare analytic gradient to central
/// finite differences elementwise. f: [N]f32 -> scalar.
fn checkGrad1(comptime f: anytype, comptime N: usize, data: *const [N]f32, tol: f32) !void {
    const platform = zml.testing.env();
    const gf = struct {
        fn g(x: Tensor) Tensor {
            return wick.grad(f).call(.{x});
        }
    }.g;
    const x_spec: zml.Tensor = .init(.{N}, .f32);
    var gexe = try wick.jit(gf).compile(alloc, io(), platform, .{x_spec}, .{});
    defer gexe.deinit();
    var fexe = try wick.jit(f).compile(alloc, io(), platform, .{x_spec}, .{});
    defer fexe.deinit();

    var xb = try bufFrom([N]f32, x_spec.shape(), data, platform);
    defer xb.deinit();
    var gb = try gexe.eval(alloc, io(), .{xb});
    defer gb.deinit();
    const g = try gb.getValue([N]f32, io());

    const eps: f32 = 1e-3;
    var pert: [N]f32 = data.*;
    for (0..N) |i| {
        const orig = pert[i];
        pert[i] = orig + eps;
        const lp = try eval1(&fexe, &pert, platform);
        pert[i] = orig - eps;
        const lm = try eval1(&fexe, &pert, platform);
        pert[i] = orig;
        const fd = (lp - lm) / (2 * eps);
        try std.testing.expectApproxEqAbs(fd, g[i], tol);
    }
}

test "unary exp grad" {
    const f = struct { fn f(x: Tensor) Tensor { return x.exp().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -1, -0.25, 0.5, 1 }, 2e-3);
}
test "unary log grad" {
    const f = struct { fn f(x: Tensor) Tensor { return x.log().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ 0.5, 0.75, 1.5, 2 }, 2e-3);
}
test "unary sqrt grad" {
    const f = struct { fn f(x: Tensor) Tensor { return x.sqrt().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ 0.5, 1, 2, 3 }, 2e-3);
}
test "unary rsqrt grad" {
    const f = struct { fn f(x: Tensor) Tensor { return x.rsqrt().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ 0.5, 1, 2, 3 }, 2e-3);
}
test "unary sin grad" {
    const f = struct { fn f(x: Tensor) Tensor { return x.sin().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -2, -0.5, 0.75, 2 }, 2e-3);
}
test "unary cos grad" {
    const f = struct { fn f(x: Tensor) Tensor { return x.cos().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -2, -0.5, 0.75, 2 }, 2e-3);
}
test "unary tanh grad" {
    const f = struct { fn f(x: Tensor) Tensor { return x.tanh().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -2, -0.5, 0.75, 2 }, 2e-3);
}
test "unary abs grad (away from 0)" {
    const f = struct { fn f(x: Tensor) Tensor { return x.abs().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -2, -0.5, 0.5, 2 }, 2e-3);
}
test "unary sigmoid grad" {
    const f = struct { fn f(x: Tensor) Tensor { return x.sigmoid().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -3, -0.5, 0.5, 3 }, 2e-3);
}
test "unary relu grad (away from 0)" {
    const f = struct { fn f(x: Tensor) Tensor { return x.relu().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -2, -0.5, 0.5, 2 }, 2e-3);
}
test "unary erf grad" {
    const f = struct { fn f(x: Tensor) Tensor { return x.erf().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -2, -0.5, 0.5, 2 }, 2e-3);
}
test "silu grad" {
    const f = struct { fn f(x: Tensor) Tensor { return x.silu().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -3, -0.5, 0.5, 3 }, 2e-3);
}
test "gelu grad" {
    const f = struct { fn f(x: Tensor) Tensor { return x.gelu().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -3, -0.5, 0.5, 3 }, 2e-3);
}
test "maximum routes gradient to larger operand" {
    const f = struct { fn f(x: Tensor) Tensor { return x.maximum(Tensor.scalar(0.25, .f32)).sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -1, 0.1, 0.5, 2 }, 2e-3);
}
test "minimum routes gradient to smaller operand" {
    const f = struct { fn f(x: Tensor) Tensor { return x.minimum(Tensor.scalar(0.25, .f32)).sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -1, 0.1, 0.5, 2 }, 2e-3);
}
test "clamp grad" {
    const f = struct {
        fn f(x: Tensor) Tensor {
            return x.clamp(Tensor.scalar(-1, .f32), Tensor.scalar(1, .f32)).sumAll();
        }
    }.f;
    try checkGrad1(f, 5, &.{ -2, -0.5, 0, 0.5, 2 }, 2e-3);
}
test "pow(x,x) grad exercises both operand VJPs + accumulation" {
    const f = struct { fn f(x: Tensor) Tensor { return x.pow(x).sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ 0.5, 0.9, 1.4, 2 }, 3e-3);
}


// ---- Phase 4.4: axis reductions + softmax ----

fn eval2(exe: *const zml.Exe, pert: anytype, platform: *const zml.Platform) !f32 {
    const R = pert.len;
    const C = pert[0].len;
    var b = try bufFrom(@TypeOf(pert.*), .init(.{ R, C }, .f32), pert, platform);
    defer b.deinit();
    var out = try exe.eval(alloc, io(), .{b});
    defer out.deinit();
    return out.getValue(f32, io());
}

fn checkGrad2(comptime f: anytype, comptime R: usize, comptime C: usize, data: *const [R][C]f32, tol: f32) !void {
    const platform = zml.testing.env();
    const gf = struct {
        fn g(x: Tensor) Tensor {
            return wick.grad(f).call(.{x});
        }
    }.g;
    const x_spec: zml.Tensor = .init(.{ R, C }, .f32);
    var gexe = try wick.jit(gf).compile(alloc, io(), platform, .{x_spec}, .{});
    defer gexe.deinit();
    var fexe = try wick.jit(f).compile(alloc, io(), platform, .{x_spec}, .{});
    defer fexe.deinit();
    var xb = try bufFrom([R][C]f32, x_spec.shape(), data, platform);
    defer xb.deinit();
    var gb = try gexe.eval(alloc, io(), .{xb});
    defer gb.deinit();
    const g = try gb.getValue([R][C]f32, io());
    const eps: f32 = 1e-3;
    var pert: [R][C]f32 = data.*;
    for (0..R) |i| {
        for (0..C) |j| {
            const orig = pert[i][j];
            pert[i][j] = orig + eps;
            const lp = try eval2(&fexe, &pert, platform);
            pert[i][j] = orig - eps;
            const lm = try eval2(&fexe, &pert, platform);
            pert[i][j] = orig;
            const fd = (lp - lm) / (2 * eps);
            try std.testing.expectApproxEqAbs(fd, g[i][j], tol);
        }
    }
}

test "maxAxis grad routes to per-row argmax" {
    const f = struct { fn f(x: Tensor) Tensor { return x.maxAxis(1).sumAll(); } }.f;
    try checkGrad2(f, 2, 3, &.{ .{ 0.1, 0.9, 0.3 }, .{ 2.0, -1.0, 0.5 } }, 2e-3);
}
test "minAxis grad routes to per-row argmin" {
    const f = struct { fn f(x: Tensor) Tensor { return x.minAxis(1).sumAll(); } }.f;
    try checkGrad2(f, 2, 3, &.{ .{ 0.1, 0.9, 0.3 }, .{ 2.0, -1.0, 0.5 } }, 2e-3);
}
test "softmax grad (sum of squares)" {
    const f = struct { fn f(x: Tensor) Tensor { return x.softmax(1).square().sumAll(); } }.f;
    try checkGrad2(f, 2, 3, &.{ .{ 0.1, 0.9, 0.3 }, .{ 2.0, -1.0, 0.5 } }, 2e-3);
}
test "softmax forward rows sum to 1" {
    const platform = zml.testing.env();
    const f = struct { fn f(x: Tensor) Tensor { return x.softmax(1); } }.f;
    const x_spec: zml.Tensor = .init(.{ 2, 3 }, .f32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{x_spec}, .{});
    defer exe.deinit();
    const data = [2][3]f32{ .{ 0.1, 0.9, 0.3 }, .{ 2.0, -1.0, 0.5 } };
    var xb = try bufFrom([2][3]f32, x_spec.shape(), &data, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const s = try out.getValue([2][3]f32, io());
    for (s) |row| {
        var sum: f32 = 0;
        for (row) |v| {
            try std.testing.expect(v >= 0 and v <= 1);
            sum += v;
        }
        try std.testing.expectApproxEqAbs(@as(f32, 1), sum, 1e-5);
    }
}


// ---- Phase 4.5: structural ops ----

test "slice1d grad is zero outside the window" {
    const f = struct { fn f(x: Tensor) Tensor { return x.slice1d(0, 1, 3).sumAll(); } }.f;
    try checkGrad1(f, 5, &.{ 0.2, -0.4, 0.6, -0.8, 1.0 }, 2e-3);
}
test "concat grad accumulates across pieces" {
    const f = struct {
        fn f(x: Tensor) Tensor {
            return Tensor.concat(&.{ x, x.square() }, 0).sumAll();
        }
    }.f;
    try checkGrad1(f, 3, &.{ 0.5, -1.0, 1.5 }, 2e-3);
}
test "padAxis grad ignores padded zeros" {
    const f = struct { fn f(x: Tensor) Tensor { return x.padAxis(0, 1, 2).square().sumAll(); } }.f;
    try checkGrad1(f, 3, &.{ 0.5, -1.0, 1.5 }, 2e-3);
}

fn evalG(exe: *const zml.Exe, td: *const [4][2]f32, idx: *const [4]i32, platform: *const zml.Platform) !f32 {
    var tb = try bufFrom([4][2]f32, .init(.{ 4, 2 }, .f32), td, platform);
    defer tb.deinit();
    var ib = try bufFrom([4]i32, .init(.{4}, .i32), idx, platform);
    defer ib.deinit();
    var out = try exe.eval(alloc, io(), .{ tb, ib });
    defer out.deinit();
    return out.getValue(f32, io());
}

test "gatherRows grad scatter-add with repeated indices" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(table: Tensor, idx: Tensor) Tensor {
            return table.gatherRows(idx).square().sumAll();
        }
    }.f;
    const gf = struct {
        fn g(table: Tensor, idx: Tensor) Tensor {
            return wick.grad(f).call(.{ table, idx });
        }
    }.g;
    const t_spec: zml.Tensor = .init(.{ 4, 2 }, .f32);
    const i_spec: zml.Tensor = .init(.{4}, .i32);
    var exe = try wick.jit(gf).compile(alloc, io(), platform, .{ t_spec, i_spec }, .{});
    defer exe.deinit();
    var fexe = try wick.jit(f).compile(alloc, io(), platform, .{ t_spec, i_spec }, .{});
    defer fexe.deinit();
    const idx_data = [4]i32{ 0, 2, 2, 1 };
    var ib = try bufFrom([4]i32, i_spec.shape(), &idx_data, platform);
    defer ib.deinit();
    var td: [4][2]f32 = .{ .{ 0.3, -0.7 }, .{ 1.1, 0.2 }, .{ -0.5, 0.9 }, .{ 0.6, -1.2 } };
    var tb = try bufFrom([4][2]f32, t_spec.shape(), &td, platform);
    defer tb.deinit();
    var gb = try exe.eval(alloc, io(), .{ tb, ib });
    defer gb.deinit();
    const g = try gb.getValue([4][2]f32, io());
    const eps: f32 = 1e-3;
    for (0..4) |i| {
        for (0..2) |j| {
            const orig = td[i][j];
            td[i][j] = orig + eps;
            const lp = try evalG(&fexe, &td, &idx_data, platform);
            td[i][j] = orig - eps;
            const lm = try evalG(&fexe, &td, &idx_data, platform);
            td[i][j] = orig;
            const fd = (lp - lm) / (2 * eps);
            try std.testing.expectApproxEqAbs(fd, g[i][j], 2e-3);
        }
    }
}


// ---- Phase 5.1: vjp / pullback ----

test "vjp pullback seeded with 1 equals grad" {
    const platform = zml.testing.env();
    const sq = struct { fn f(x: Tensor) Tensor { return x.square(); } }.f;
    const pb1 = struct {
        fn g(x: Tensor) Tensor {
            var r = wick.vjp(sq).call(.{x});
            defer r.pullback.deinit();
            return r.pullback.call(x.onesLike());
        }
    }.g;
    const gf = struct {
        fn g(x: Tensor) Tensor {
            const sumsq = struct { fn f(y: Tensor) Tensor { return y.square().sumAll(); } }.f;
            return wick.grad(sumsq).call(.{x});
        }
    }.g;
    const x_spec: zml.Tensor = .init(.{4}, .f32);
    var e1 = try wick.jit(pb1).compile(alloc, io(), platform, .{x_spec}, .{});
    defer e1.deinit();
    var e2 = try wick.jit(gf).compile(alloc, io(), platform, .{x_spec}, .{});
    defer e2.deinit();
    const data = [4]f32{ 0.5, -1.0, 1.5, 2.0 };
    var xb = try bufFrom([4]f32, x_spec.shape(), &data, platform);
    defer xb.deinit();
    var o1 = try e1.eval(alloc, io(), .{xb});
    defer o1.deinit();
    var o2 = try e2.eval(alloc, io(), .{xb});
    defer o2.deinit();
    const g1 = try o1.getValue([4]f32, io());
    const g2 = try o2.getValue([4]f32, io());
    for (g1, g2) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
}

test "vjp pullback scales by an arbitrary cotangent" {
    const platform = zml.testing.env();
    const sq = struct { fn f(x: Tensor) Tensor { return x.square(); } }.f;
    const vjp_x = struct {
        fn g(x: Tensor) Tensor {
            var r = wick.vjp(sq).call(.{x});
            defer r.pullback.deinit();
            return r.pullback.call(x); // cotangent = x -> 2x^2
        }
    }.g;
    const x_spec: zml.Tensor = .init(.{4}, .f32);
    var exe = try wick.jit(vjp_x).compile(alloc, io(), platform, .{x_spec}, .{});
    defer exe.deinit();
    const data = [4]f32{ 0.5, -1.0, 1.5, 2.0 };
    var xb = try bufFrom([4]f32, x_spec.shape(), &data, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const g = try out.getValue([4]f32, io());
    for (data, g) |x, gi| try std.testing.expectApproxEqAbs(2 * x * x, gi, 1e-4);
}


// ---- Phase 5.2: jvp (forward mode) ----

fn checkJvp1(comptime f: anytype, comptime N: usize, xd: *const [N]f32, td: *const [N]f32, tol: f32) !void {
    const platform = zml.testing.env();
    const jf = struct {
        fn g(x: Tensor, t: Tensor) Tensor {
            return wick.jvp(f).call(.{x}, .{t}).tangent;
        }
    }.g;
    const x_spec: zml.Tensor = .init(.{N}, .f32);
    const t_spec: zml.Tensor = .init(.{N}, .f32);
    var jexe = try wick.jit(jf).compile(alloc, io(), platform, .{ x_spec, t_spec }, .{});
    defer jexe.deinit();
    var fexe = try wick.jit(f).compile(alloc, io(), platform, .{x_spec}, .{});
    defer fexe.deinit();
    var xb = try bufFrom([N]f32, x_spec.shape(), xd, platform);
    defer xb.deinit();
    var tb = try bufFrom([N]f32, x_spec.shape(), td, platform);
    defer tb.deinit();
    var out = try jexe.eval(alloc, io(), .{ xb, tb });
    defer out.deinit();
    const tangent = try out.getValue(f32, io());
    const eps: f32 = 1e-3;
    var pert: [N]f32 = undefined;
    for (0..N) |i| pert[i] = xd[i] + eps * td[i];
    const lp = try eval1(&fexe, &pert, platform);
    for (0..N) |i| pert[i] = xd[i] - eps * td[i];
    const lm = try eval1(&fexe, &pert, platform);
    const fd = (lp - lm) / (2 * eps);
    try std.testing.expectApproxEqAbs(fd, tangent, tol);
}

test "jvp directional derivative of sum(x^3)" {
    const f = struct { fn f(x: Tensor) Tensor { return x.mul(x).mul(x).sumAll(); } }.f;
    try checkJvp1(f, 4, &.{ 0.5, -1, 1.5, 2 }, &.{ 1, 0.5, -1, 2 }, 2e-3);
}
test "jvp of matmul + broadcast loss direction" {
    const f = struct {
        fn f(x: Tensor) Tensor {
            const w = Tensor.scalar(2, .f32);
            return x.mul(w).add(x.square()).sumAll();
        }
    }.f;
    try checkJvp1(f, 3, &.{ 0.5, -1, 1.5 }, &.{ 1, -1, 0.5 }, 2e-3);
}
test "jvp vector output scales elementwise" {
    const platform = zml.testing.env();
    const f = struct { fn f(x: Tensor) Tensor { return x.square(); } }.f;
    const jf = struct {
        fn g(x: Tensor, t: Tensor) Tensor {
            return wick.jvp(f).call(.{x}, .{t}).tangent;
        }
    }.g;
    const x_spec: zml.Tensor = .init(.{4}, .f32);
    const t_spec: zml.Tensor = .init(.{4}, .f32);
    var exe = try wick.jit(jf).compile(alloc, io(), platform, .{ x_spec, t_spec }, .{});
    defer exe.deinit();
    const xd = [4]f32{ 0.5, -1, 1.5, 2 };
    const td = [4]f32{ 1, 2, -1, 0.5 };
    var xb = try bufFrom([4]f32, x_spec.shape(), &xd, platform);
    defer xb.deinit();
    var tb = try bufFrom([4]f32, x_spec.shape(), &td, platform);
    defer tb.deinit();
    var out = try exe.eval(alloc, io(), .{ xb, tb });
    defer out.deinit();
    const tan = try out.getValue([4]f32, io());
    for (xd, td, tan) |x, t, g| try std.testing.expectApproxEqAbs(2 * x * t, g, 1e-4);
}


// ---- Phase 5.3: jit shape-keyed caching ----

test "jit cached hits on same shape, misses on different shape" {
    const platform = zml.testing.env();
    const f = struct { fn f(x: Tensor) Tensor { return x.square().sumAll(); } }.f;
    const J = wick.jit(f);
    const spec: zml.Tensor = .init(.{4}, .f32);
    const e1 = try J.cached(alloc, io(), platform, .{spec}, .{});
    const spec2: zml.Tensor = .init(.{4}, .f32);
    const e2 = try J.cached(alloc, io(), platform, .{spec2}, .{});
    try std.testing.expect(e1 == e2); // hit: same shape signature
    const spec3: zml.Tensor = .init(.{5}, .f32);
    const e3 = try J.cached(alloc, io(), platform, .{spec3}, .{});
    try std.testing.expect(e1 != e3); // miss: different shape
    const data = [4]f32{ 1, 2, 3, 4 };
    var xb = try bufFrom([4]f32, spec.shape(), &data, platform);
    defer xb.deinit();
    var out = try e1.eval(alloc, io(), .{xb});
    defer out.deinit();
    const v = try out.getValue(f32, io());
    try std.testing.expectApproxEqAbs(@as(f32, 30), v, 1e-4);
}


// ---- Phase 5.4 prereq: batched matmul (bmm) ----

test "bmm forward matches per-batch matmul" {
    const platform = zml.testing.env();
    const f = struct { fn f(a: Tensor, b: Tensor) Tensor { return a.bmm(b); } }.f;
    const a_spec: zml.Tensor = .init(.{ 2, 2, 3 }, .f32);
    const b_spec: zml.Tensor = .init(.{ 2, 3, 2 }, .f32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{ a_spec, b_spec }, .{});
    defer exe.deinit();
    const ad = [2][2][3]f32{ .{ .{ 1, 2, 3 }, .{ -1, 0.5, 2 } }, .{ .{ 0.25, -2, 1 }, .{ 3, 1, -0.5 } } };
    const bd = [2][3][2]f32{ .{ .{ 1, 0 }, .{ 0.5, -1 }, .{ 2, 1 } }, .{ .{ -1, 2 }, .{ 0, 1 }, .{ 1, 0.5 } } };
    var ab = try bufFrom([2][2][3]f32, a_spec.shape(), &ad, platform);
    defer ab.deinit();
    var bb = try bufFrom([2][3][2]f32, b_spec.shape(), &bd, platform);
    defer bb.deinit();
    var out = try exe.eval(alloc, io(), .{ ab, bb });
    defer out.deinit();
    const got = try out.getValue([2][2][2]f32, io());
    for (0..2) |bi| {
        for (0..2) |i| {
            for (0..2) |j| {
                var want: f32 = 0;
                for (0..3) |k| want += ad[bi][i][k] * bd[bi][k][j];
                try std.testing.expectApproxEqAbs(want, got[bi][i][j], 1e-4);
            }
        }
    }
}

test "bmm grad matches finite differences (both operands via transpose)" {
    const platform = zml.testing.env();
    // f(a) = sum(a @ a^T) exercises both bmm VJP slots plus transpose.
    const f = struct {
        fn f(a: Tensor) Tensor {
            return a.bmm(a.transpose(.{ 0, 2, 1 })).sumAll();
        }
    }.f;
    const gf = struct { fn g(x: Tensor) Tensor { return wick.grad(f).call(.{x}); } }.g;
    const spec: zml.Tensor = .init(.{ 2, 2, 3 }, .f32);
    var gexe = try wick.jit(gf).compile(alloc, io(), platform, .{spec}, .{});
    defer gexe.deinit();
    var fexe = try wick.jit(f).compile(alloc, io(), platform, .{spec}, .{});
    defer fexe.deinit();
    const data = [2][2][3]f32{ .{ .{ 0.5, -1, 1.5 }, .{ 2, 0.25, -0.5 } }, .{ .{ -1, 1, 0.5 }, .{ 0.75, -2, 1 } } };
    var xb = try bufFrom([2][2][3]f32, spec.shape(), &data, platform);
    defer xb.deinit();
    var gb = try gexe.eval(alloc, io(), .{xb});
    defer gb.deinit();
    const g = try gb.getValue([2][2][3]f32, io());
    const eps: f32 = 1e-3;
    var pert = data;
    for (0..2) |bi| {
        for (0..2) |i| {
            for (0..3) |k| {
                const orig = pert[bi][i][k];
                pert[bi][i][k] = orig + eps;
                var pb = try bufFrom([2][2][3]f32, spec.shape(), &pert, platform);
                var lp_buf = try fexe.eval(alloc, io(), .{pb});
                const lp = try lp_buf.getValue(f32, io());
                lp_buf.deinit();
                pb.deinit();
                pert[bi][i][k] = orig - eps;
                pb = try bufFrom([2][2][3]f32, spec.shape(), &pert, platform);
                var lm_buf = try fexe.eval(alloc, io(), .{pb});
                const lm = try lm_buf.getValue(f32, io());
                lm_buf.deinit();
                pb.deinit();
                pert[bi][i][k] = orig;
                const fd = (lp - lm) / (2 * eps);
                try std.testing.expectApproxEqAbs(fd, g[bi][i][k], 2e-3);
            }
        }
    }
}

test "bmm jvp matches finite-diff directional derivative" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(a: Tensor) Tensor {
            return a.bmm(a.transpose(.{ 0, 2, 1 })).sumAll();
        }
    }.f;
    const jf = struct {
        fn g(x: Tensor, t: Tensor) Tensor {
            return wick.jvp(f).call(.{x}, .{t}).tangent;
        }
    }.g;
    const x_spec: zml.Tensor = .init(.{ 2, 2, 3 }, .f32);
    const t_spec: zml.Tensor = .init(.{ 2, 2, 3 }, .f32);
    var jexe = try wick.jit(jf).compile(alloc, io(), platform, .{ x_spec, t_spec }, .{});
    defer jexe.deinit();
    var fexe = try wick.jit(f).compile(alloc, io(), platform, .{x_spec}, .{});
    defer fexe.deinit();
    const xd = [2][2][3]f32{ .{ .{ 0.5, -1, 1.5 }, .{ 2, 0.25, -0.5 } }, .{ .{ -1, 1, 0.5 }, .{ 0.75, -2, 1 } } };
    const td = [2][2][3]f32{ .{ .{ 1, 0.5, -1 }, .{ -0.5, 1, 0.25 } }, .{ .{ 0.5, -1, 1 }, .{ 1, 0.5, -0.5 } } };
    var xb = try bufFrom([2][2][3]f32, x_spec.shape(), &xd, platform);
    defer xb.deinit();
    var tb = try bufFrom([2][2][3]f32, t_spec.shape(), &td, platform);
    defer tb.deinit();
    var out = try jexe.eval(alloc, io(), .{ xb, tb });
    defer out.deinit();
    const tan = try out.getValue(f32, io());
    const eps: f32 = 1e-3;
    var pert: [2][2][3]f32 = undefined;
    for (0..2) |bi| for (0..2) |i| for (0..3) |k| {
        pert[bi][i][k] = xd[bi][i][k] + eps * td[bi][i][k];
    };
    var pb = try bufFrom([2][2][3]f32, x_spec.shape(), &pert, platform);
    var lp_buf = try fexe.eval(alloc, io(), .{pb});
    const lp = try lp_buf.getValue(f32, io());
    lp_buf.deinit();
    pb.deinit();
    for (0..2) |bi| for (0..2) |i| for (0..3) |k| {
        pert[bi][i][k] = xd[bi][i][k] - eps * td[bi][i][k];
    };
    pb = try bufFrom([2][2][3]f32, x_spec.shape(), &pert, platform);
    var lm_buf = try fexe.eval(alloc, io(), .{pb});
    const lm = try lm_buf.getValue(f32, io());
    lm_buf.deinit();
    pb.deinit();
    const fd = (lp - lm) / (2 * eps);
    try std.testing.expectApproxEqAbs(fd, tan, 2e-3);
}


// ---- Phase 5.4: vmap ----

test "vmap elementwise relu matches loop" {
    const platform = zml.testing.env();
    const f = struct { fn f(x: Tensor) Tensor { return x.relu(); } }.f;
    const vf = struct { fn g(x: Tensor) Tensor { return wick.vmap(f).call(.{x}); } }.g;
    const spec: zml.Tensor = .init(.{ 3, 4 }, .f32);
    var exe = try wick.jit(vf).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    const data = [3][4]f32{ .{ -1, 0.5, 2, -0.25 }, .{ 3, -2, 0, 1 }, .{ -0.5, -1, 4, 0.1 } };
    var xb = try bufFrom([3][4]f32, spec.shape(), &data, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([3][4]f32, io());
    for (0..3) |b| for (0..4) |i| {
        const want = @max(data[b][i], 0);
        try std.testing.expectApproxEqAbs(want, got[b][i], 1e-5);
    };
}

test "vmap matmul (both batched) matches per-batch loop" {
    const platform = zml.testing.env();
    const f = struct { fn f(a: Tensor, b: Tensor) Tensor { return a.matmul(b); } }.f;
    const vf = struct { fn g(a: Tensor, b: Tensor) Tensor { return wick.vmap(f).call(.{ a, b }); } }.g;
    const a_spec: zml.Tensor = .init(.{ 2, 2, 3 }, .f32);
    const b_spec: zml.Tensor = .init(.{ 2, 3, 2 }, .f32);
    var exe = try wick.jit(vf).compile(alloc, io(), platform, .{ a_spec, b_spec }, .{});
    defer exe.deinit();
    const ad = [2][2][3]f32{ .{ .{ 1, 2, 3 }, .{ -1, 0.5, 2 } }, .{ .{ 0.25, -2, 1 }, .{ 3, 1, -0.5 } } };
    const bd = [2][3][2]f32{ .{ .{ 1, 0 }, .{ 0.5, -1 }, .{ 2, 1 } }, .{ .{ -1, 2 }, .{ 0, 1 }, .{ 1, 0.5 } } };
    var ab = try bufFrom([2][2][3]f32, a_spec.shape(), &ad, platform);
    defer ab.deinit();
    var bb = try bufFrom([2][3][2]f32, b_spec.shape(), &bd, platform);
    defer bb.deinit();
    var out = try exe.eval(alloc, io(), .{ ab, bb });
    defer out.deinit();
    const got = try out.getValue([2][2][2]f32, io());
    for (0..2) |bi| for (0..2) |i| for (0..2) |j| {
        var want: f32 = 0;
        for (0..3) |k| want += ad[bi][i][k] * bd[bi][k][j];
        try std.testing.expectApproxEqAbs(want, got[bi][i][j], 1e-4);
    };
}

test "vmap matmul with shared constant weight" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(x: Tensor) Tensor {
            const w = Tensor.scalar(0.5, .f32).broadcastTo(.init(.{ 3, 2 }, .f32));
            return x.matmul(w);
        }
    }.f;
    const vf = struct { fn g(x: Tensor) Tensor { return wick.vmap(f).call(.{x}); } }.g;
    const spec: zml.Tensor = .init(.{ 2, 1, 3 }, .f32);
    var exe = try wick.jit(vf).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    const data = [2][1][3]f32{ .{.{ 1, 2, 3 }}, .{.{ -1, 0.5, 2 }} };
    var xb = try bufFrom([2][1][3]f32, spec.shape(), &data, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([2][1][2]f32, io());
    for (0..2) |bi| for (0..2) |j| {
        var want: f32 = 0;
        for (0..3) |k| want += data[bi][0][k] * 0.5;
        try std.testing.expectApproxEqAbs(want, got[bi][0][j], 1e-4);
    };
}

test "vmap sumAll gives per-example scalars" {
    const platform = zml.testing.env();
    const f = struct { fn f(x: Tensor) Tensor { return x.square().sumAll(); } }.f;
    const vf = struct { fn g(x: Tensor) Tensor { return wick.vmap(f).call(.{x}); } }.g;
    const spec: zml.Tensor = .init(.{ 2, 3 }, .f32);
    var exe = try wick.jit(vf).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    const data = [2][3]f32{ .{ 1, -2, 3 }, .{ 0.5, 2, -1 } };
    var xb = try bufFrom([2][3]f32, spec.shape(), &data, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([2]f32, io());
    for (0..2) |bi| {
        var want: f32 = 0;
        for (0..3) |i| want += data[bi][i] * data[bi][i];
        try std.testing.expectApproxEqAbs(want, got[bi], 1e-4);
    }
}

test "grad through vmap composes (d/dx sum_b sum x^2 = 2x)" {
    const platform = zml.testing.env();
    const f = struct { fn f(x: Tensor) Tensor { return x.square().sumAll(); } }.f;
    const gf = struct {
        fn g(x: Tensor) Tensor {
            return wick.grad(struct {
                fn loss(y: Tensor) Tensor {
                    return wick.vmap(f).call(.{y}).sumAll();
                }
            }.loss).call(.{x});
        }
    }.g;
    const spec: zml.Tensor = .init(.{ 2, 3 }, .f32);
    var exe = try wick.jit(gf).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    const data = [2][3]f32{ .{ 1, -2, 3 }, .{ 0.5, 2, -1 } };
    var xb = try bufFrom([2][3]f32, spec.shape(), &data, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([2][3]f32, io());
    for (0..2) |bi| for (0..3) |i| {
        try std.testing.expectApproxEqAbs(2 * data[bi][i], got[bi][i], 1e-4);
    };
}

test "vmap softmax rows sum to 1" {
    const platform = zml.testing.env();
    const f = struct { fn f(x: Tensor) Tensor { return x.softmax(0); } }.f;
    const vf = struct { fn g(x: Tensor) Tensor { return wick.vmap(f).call(.{x}); } }.g;
    const spec: zml.Tensor = .init(.{ 2, 3 }, .f32);
    var exe = try wick.jit(vf).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    const data = [2][3]f32{ .{ 0.1, 0.9, 0.3 }, .{ 2, -1, 0.5 } };
    var xb = try bufFrom([2][3]f32, spec.shape(), &data, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([2][3]f32, io());
    for (0..2) |bi| {
        var s: f32 = 0;
        for (0..3) |i| s += got[bi][i];
        try std.testing.expectApproxEqAbs(@as(f32, 1), s, 1e-4);
    }
}

// ---- Phase 6: NN layers + Adam/AdamW ----

fn sqLoss(x: Tensor) Tensor {
    return x.square().sumAll();
}

test "nn.Linear forward computes x@w+b" {
    const platform = zml.testing.env();
    const L = wick.nn.Linear;
    const f = struct { fn f(l: L, x: Tensor) Tensor { return l.forward(x); } }.f;
    const l_spec: wick.Lowered(L) = .{ .w = .init(.{ 2, 3 }, .f32), .b = .init(.{3}, .f32) };
    const x_spec: zml.Tensor = .init(.{ 4, 2 }, .f32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{ l_spec, x_spec }, .{});
    defer exe.deinit();
    const wd = [2][3]f32{ .{ 1, 2, 3 }, .{ -1, 0.5, 2 } };
    const bd = [3]f32{ 0.5, -1, 2 };
    const xd = [4][2]f32{ .{ 1, 2 }, .{ -1, 0.5 }, .{ 0.25, 3 }, .{ 2, -2 } };
    var wb = try bufFrom([2][3]f32, l_spec.w.shape(), &wd, platform);
    defer wb.deinit();
    var bb = try bufFrom([3]f32, l_spec.b.shape(), &bd, platform);
    defer bb.deinit();
    var xb = try bufFrom([4][2]f32, x_spec.shape(), &xd, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{ .{ wb, bb }, xb });
    defer out.deinit();
    const got = try out.getValue([4][3]f32, io());
    for (0..4) |n| for (0..3) |j| {
        var want = bd[j];
        for (0..2) |k| want += xd[n][k] * wd[k][j];
        try std.testing.expectApproxEqAbs(want, got[n][j], 1e-4);
    };
}

test "nn.MLP forward shape and value (relu hidden)" {
    const platform = zml.testing.env();
    const M = wick.nn.MLP(&.{ 2, 3, 1 });
    const f = struct { fn f(m: M, x: Tensor) Tensor { return m.forward(x, .relu); } }.f;
    const m_spec: wick.Lowered(M) = .{ .layers = .{
        .{ .w = .init(.{ 2, 3 }, .f32), .b = .init(.{3}, .f32) },
        .{ .w = .init(.{ 3, 1 }, .f32), .b = .init(.{1}, .f32) },
    } };
    const x_spec: zml.Tensor = .init(.{ 4, 2 }, .f32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{ m_spec, x_spec }, .{});
    defer exe.deinit();
    const w0 = [2][3]f32{ .{ 1, 2, 3 }, .{ -1, 0.5, 2 } };
    const b0 = [3]f32{ 0.5, -1, 2 };
    const w1 = [3][1]f32{ .{1}, .{0.5}, .{-2} };
    const b1 = [1]f32{0.25};
    const xd = [4][2]f32{ .{ 1, 2 }, .{ -1, 0.5 }, .{ 0.25, 3 }, .{ 2, -2 } };
    var w0b = try bufFrom([2][3]f32, .init(.{ 2, 3 }, .f32), &w0, platform);
    defer w0b.deinit();
    var b0b = try bufFrom([3]f32, .init(.{3}, .f32), &b0, platform);
    defer b0b.deinit();
    var w1b = try bufFrom([3][1]f32, .init(.{ 3, 1 }, .f32), &w1, platform);
    defer w1b.deinit();
    var b1b = try bufFrom([1]f32, .init(.{1}, .f32), &b1, platform);
    defer b1b.deinit();
    var xb = try bufFrom([4][2]f32, x_spec.shape(), &xd, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{ .{ .{ .{ w0b, b0b }, .{ w1b, b1b } } }, xb });
    defer out.deinit();
    const got = try out.getValue([4][1]f32, io());
    for (0..4) |n| {
        var h: [3]f32 = undefined;
        for (0..3) |j| {
            var acc = b0[j];
            for (0..2) |k| acc += xd[n][k] * w0[k][j];
            h[j] = @max(acc, 0);
        }
        var want = b1[0];
        for (0..3) |j| want += h[j] * w1[j][0];
        try std.testing.expectApproxEqAbs(want, got[n][0], 1e-4);
    }
}

test "nn.MLP gradients match finite differences (all params)" {
    const platform = zml.testing.env();
    const M = wick.nn.MLP(&.{ 2, 3, 1 });
    const loss = struct {
        fn loss(m: M, x: Tensor, y: Tensor) Tensor {
            const d = m.forward(x, .relu).sub(y);
            return d.square().meanAll();
        }
    }.loss;
    const vg_fn = struct {
        fn vg(m: M, x: Tensor, y: Tensor) struct { Tensor, M } {
            const r = wick.valueAndGrad(loss).call(.{ m, x, y });
            return .{ r.value, r.grads };
        }
    }.vg;
    const m_spec: wick.Lowered(M) = .{ .layers = .{
        .{ .w = .init(.{ 2, 3 }, .f32), .b = .init(.{3}, .f32) },
        .{ .w = .init(.{ 3, 1 }, .f32), .b = .init(.{1}, .f32) },
    } };
    const x_spec: zml.Tensor = .init(.{ 4, 2 }, .f32);
    const y_spec: zml.Tensor = .init(.{ 4, 1 }, .f32);
    var loss_exe = try wick.jit(loss).compile(alloc, io(), platform, .{ m_spec, x_spec, y_spec }, .{});
    defer loss_exe.deinit();
    var vg_exe = try wick.jit(vg_fn).compile(alloc, io(), platform, .{ m_spec, x_spec, y_spec }, .{});
    defer vg_exe.deinit();

    var prng: std.Random.DefaultPrng = .init(3);
    const rnd = prng.random();
    var w0: [2][3]f32 = undefined;
    var b0: [3]f32 = undefined;
    var w1: [3][1]f32 = undefined;
    var b1: [1]f32 = undefined;
    var xd: [4][2]f32 = undefined;
    var yd: [4][1]f32 = undefined;
    for (&w0) |*row| for (row) |*v| { v.* = rnd.float(f32) - 0.5; };
    for (&b0) |*v| v.* = rnd.float(f32) - 0.5;
    for (&w1) |*row| for (row) |*v| { v.* = rnd.float(f32) - 0.5; };
    for (&b1) |*v| v.* = rnd.float(f32) - 0.5;
    for (&xd) |*row| for (row) |*v| { v.* = rnd.float(f32) - 0.5; };
    for (&yd) |*row| for (row) |*v| { v.* = rnd.float(f32) - 0.5; };

    var w0b = try bufFrom([2][3]f32, .init(.{ 2, 3 }, .f32), &w0, platform);
    defer w0b.deinit();
    var b0b = try bufFrom([3]f32, .init(.{3}, .f32), &b0, platform);
    defer b0b.deinit();
    var w1b = try bufFrom([3][1]f32, .init(.{ 3, 1 }, .f32), &w1, platform);
    defer w1b.deinit();
    var b1b = try bufFrom([1]f32, .init(.{1}, .f32), &b1, platform);
    defer b1b.deinit();
    var xb = try bufFrom([4][2]f32, x_spec.shape(), &xd, platform);
    defer xb.deinit();
    var yb = try bufFrom([4][1]f32, y_spec.shape(), &yd, platform);
    defer yb.deinit();

    var runner = try vg_exe.runner(alloc);
    defer runner.deinit(alloc);
    var loss_buf: zml.Buffer = undefined;
    var gw0: zml.Buffer = undefined;
    var gb0: zml.Buffer = undefined;
    var gw1: zml.Buffer = undefined;
    var gb1: zml.Buffer = undefined;
    runner.run(io(), .{ .{ .{ .{ w0b, b0b }, .{ w1b, b1b } } }, xb, yb }, .{ &loss_buf, .{ .{ .{ &gw0, &gb0 }, .{ &gw1, &gb1 } } } }, .{ .wait = true });
    defer loss_buf.deinit();
    defer gw0.deinit();
    defer gb0.deinit();
    defer gw1.deinit();
    defer gb1.deinit();
    const gw0v = try gw0.getValue([2][3]f32, io());
    const gb0v = try gb0.getValue([3]f32, io());
    const gw1v = try gw1.getValue([3][1]f32, io());
    const gb1v = try gb1.getValue([1]f32, io());

    var loss_runner = try loss_exe.runner(alloc);
    defer loss_runner.deinit(alloc);
    const evalLoss = struct {
        fn call(r: *zml.Exe.Runner, a: *const [2][3]f32, c: *const [3]f32, d: *const [3][1]f32, e: *const [1]f32, x: zml.Buffer, y: zml.Buffer, plat: *const zml.Platform) f32 {
            var ab = bufFrom([2][3]f32, .init(.{ 2, 3 }, .f32), a, plat) catch unreachable;
            defer ab.deinit();
            var cb = bufFrom([3]f32, .init(.{3}, .f32), c, plat) catch unreachable;
            defer cb.deinit();
            var db = bufFrom([3][1]f32, .init(.{ 3, 1 }, .f32), d, plat) catch unreachable;
            defer db.deinit();
            var eb = bufFrom([1]f32, .init(.{1}, .f32), e, plat) catch unreachable;
            defer eb.deinit();
            var out: zml.Buffer = undefined;
            r.run(io(), .{ .{ .{ .{ ab, cb }, .{ db, eb } } }, x, y }, .{&out}, .{ .wait = true });
            defer out.deinit();
            return out.getValue(f32, io()) catch unreachable;
        }
    }.call;

    const eps: f32 = 1e-3;
    for (0..2) |i| for (0..3) |j| {
        const orig = w0[i][j];
        w0[i][j] = orig + eps;
        const lp = evalLoss(&loss_runner, &w0, &b0, &w1, &b1, xb, yb, platform);
        w0[i][j] = orig - eps;
        const lm = evalLoss(&loss_runner, &w0, &b0, &w1, &b1, xb, yb, platform);
        w0[i][j] = orig;
        try std.testing.expectApproxEqRel((lp - lm) / (2 * eps), gw0v[i][j], 2e-2);
    };
    for (0..3) |j| {
        const orig = b0[j];
        b0[j] = orig + eps;
        const lp = evalLoss(&loss_runner, &w0, &b0, &w1, &b1, xb, yb, platform);
        b0[j] = orig - eps;
        const lm = evalLoss(&loss_runner, &w0, &b0, &w1, &b1, xb, yb, platform);
        b0[j] = orig;
        try std.testing.expectApproxEqRel((lp - lm) / (2 * eps), gb0v[j], 2e-2);
    }
    for (0..3) |i| {
        const orig = w1[i][0];
        w1[i][0] = orig + eps;
        const lp = evalLoss(&loss_runner, &w0, &b0, &w1, &b1, xb, yb, platform);
        w1[i][0] = orig - eps;
        const lm = evalLoss(&loss_runner, &w0, &b0, &w1, &b1, xb, yb, platform);
        w1[i][0] = orig;
        try std.testing.expectApproxEqRel((lp - lm) / (2 * eps), gw1v[i][0], 2e-2);
    }
    {
        const orig = b1[0];
        b1[0] = orig + eps;
        const lp = evalLoss(&loss_runner, &w0, &b0, &w1, &b1, xb, yb, platform);
        b1[0] = orig - eps;
        const lm = evalLoss(&loss_runner, &w0, &b0, &w1, &b1, xb, yb, platform);
        b1[0] = orig;
        try std.testing.expectApproxEqRel((lp - lm) / (2 * eps), gb1v[0], 2e-2);
    }
}

test "adam first step matches hand-computed bias-corrected update" {
    const platform = zml.testing.env();
    const step_fn = struct {
        fn f(x: Tensor, m: Tensor, v: Tensor, step: Tensor) struct { Tensor, Tensor, Tensor, Tensor } {
            const g = wick.grad(sqLoss).call(.{x});
            const r = wick.optim.adam(x, g, .{ .m = m, .v = v }, step, .{ .lr = 0.1 });
            return .{ r.params, r.state.m, r.state.v, r.step };
        }
    }.f;
    const x_spec: zml.Tensor = .init(.{2}, .f32);
    const m_spec: zml.Tensor = .init(.{2}, .f32);
    const v_spec: zml.Tensor = .init(.{2}, .f32);
    const s_spec: zml.Tensor = .init(.{}, .f32);
    var exe = try wick.jit(step_fn).compile(alloc, io(), platform, .{ x_spec, m_spec, v_spec, s_spec }, .{});
    defer exe.deinit();
    const xd = [2]f32{ 2, -3 };
    const zero = [2]f32{ 0, 0 };
    var xb = try bufFrom([2]f32, x_spec.shape(), &xd, platform);
    defer xb.deinit();
    var mb = try bufFrom([2]f32, m_spec.shape(), &zero, platform);
    defer mb.deinit();
    var vb = try bufFrom([2]f32, v_spec.shape(), &zero, platform);
    defer vb.deinit();
    var sb = try zml.Buffer.scalar(io(), platform, @as(f32, 0), .f32);
    defer sb.deinit();
    var runner = try exe.runner(alloc);
    defer runner.deinit(alloc);
    runner.run(io(), .{ xb, mb, vb, sb }, .{ &xb, &mb, &vb, &sb }, .{ .wait = true });
    // First Adam step: m_hat=g, v_hat=g^2 -> update ~ sign(g); x1 = x0 - lr*sign(x0).
    const got = try xb.getValue([2]f32, io());
    try std.testing.expectApproxEqAbs(@as(f32, 1.9), got[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, -2.9), got[1], 1e-3);
}

test "adam converges on a quadratic (donated state, no recompilation)" {
    const platform = zml.testing.env();
    const step_fn = struct {
        fn f(x: Tensor, m: Tensor, v: Tensor, step: Tensor) struct { Tensor, Tensor, Tensor, Tensor, Tensor } {
            const g = wick.grad(sqLoss).call(.{x});
            const r = wick.optim.adam(x, g, .{ .m = m, .v = v }, step, .{ .lr = 0.1 });
            return .{ r.params, r.state.m, r.state.v, r.step, sqLoss(x) };
        }
    }.f;
    const x_spec: zml.Tensor = .init(.{2}, .f32);
    const m_spec: zml.Tensor = .init(.{2}, .f32);
    const v_spec: zml.Tensor = .init(.{2}, .f32);
    const s_spec: zml.Tensor = .init(.{}, .f32);
    var exe = try wick.jit(step_fn).compile(alloc, io(), platform, .{ x_spec, m_spec, v_spec, s_spec }, .{});
    defer exe.deinit();
    const xd = [2]f32{ 5, -3 };
    const zero = [2]f32{ 0, 0 };
    var xb = try bufFrom([2]f32, x_spec.shape(), &xd, platform);
    var mb = try bufFrom([2]f32, x_spec.shape(), &zero, platform);
    var vb = try bufFrom([2]f32, x_spec.shape(), &zero, platform);
    var sb = try zml.Buffer.scalar(io(), platform, @as(f32, 0), .f32);
    var runner = try exe.runner(alloc);
    defer runner.deinit(alloc);
    var first_loss: f32 = 0;
    var last_loss: f32 = 0;
    for (0..300) |it| {
        var loss_buf: zml.Buffer = undefined;
        runner.run(io(), .{ xb, mb, vb, sb }, .{ &xb, &mb, &vb, &sb, &loss_buf }, .{ .wait = true });
        const l = try loss_buf.getValue(f32, io());
        loss_buf.deinit();
        if (it == 0) first_loss = l;
        last_loss = l;
    }
    const xv = try xb.getValue([2]f32, io());
    xb.deinit();
    mb.deinit();
    vb.deinit();
    sb.deinit();
    try std.testing.expect(last_loss < first_loss * 1e-3);
    try std.testing.expect(@abs(xv[0]) < 0.1);
    try std.testing.expect(@abs(xv[1]) < 0.1);
}

// ---- Phase 7: INT4 blockwise symmetric quantization ----

/// Host reference: blockwise symmetric int4 dequantization along axis 0.
fn hostDeq(comptime K: usize, comptime N: usize, comptime block: usize, w: *const [K][N]f32, out: *[K][N]f32, scales: *[K / block][N]f32) void {
    for (0..K / block) |kb| {
        for (0..N) |n| {
            var amax: f32 = 0;
            for (0..block) |i| amax = @max(amax, @abs(w[kb * block + i][n]));
            const scale = @max(amax, 1e-12) / 7.0;
            scales[kb][n] = scale;
            for (0..block) |i| {
                const q = std.math.clamp(@round(w[kb * block + i][n] / scale), -7, 7);
                out[kb * block + i][n] = q * scale;
            }
        }
    }
}

test "quantize/dequantize roundtrip matches host and respects error bound" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(w: Tensor) Tensor {
            return wick.quant.dequantize(wick.quant.quantize(w, 4), 4);
        }
    }.f;
    const spec: zml.Tensor = .init(.{ 8, 4 }, .f32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    var prng: std.Random.DefaultPrng = .init(5);
    const rnd = prng.random();
    var wd: [8][4]f32 = undefined;
    for (&wd) |*row| for (row) |*v| { v.* = (rnd.float(f32) - 0.5) * 6; };
    var xb = try bufFrom([8][4]f32, spec.shape(), &wd, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([8][4]f32, io());
    var ref: [8][4]f32 = undefined;
    var scales: [2][4]f32 = undefined;
    hostDeq(8, 4, 4, &wd, &ref, &scales);
    for (0..8) |i| for (0..4) |j| {
        try std.testing.expectApproxEqAbs(ref[i][j], got[i][j], 1e-4);
        const bound = 0.5 * scales[i / 4][j] + 1e-4;
        try std.testing.expect(@abs(wd[i][j] - got[i][j]) <= bound);
    };
}

test "pack/unpack int4 roundtrips exactly" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(q: Tensor) Tensor {
            return wick.quant.unpackI4(wick.quant.packI4(q), 4).convert(.f32);
        }
    }.f;
    const spec: zml.Tensor = .init(.{ 2, 4 }, .i8);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    const qd = [2][4]i8{ .{ -7, -3, 0, 7 }, .{ -1, 2, 5, -6 } };
    var qb = try bufFrom([2][4]i8, spec.shape(), &qd, platform);
    defer qb.deinit();
    var out = try exe.eval(alloc, io(), .{qb});
    defer out.deinit();
    const got = try out.getValue([2][4]f32, io());
    for (0..2) |i| for (0..4) |j| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(qd[i][j])), got[i][j], 1e-5);
    };
}

test "quantized linear forward matches dequantized reference" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(x: Tensor, w: Tensor, b: Tensor) Tensor {
            return wick.quant.quantLinear(x, wick.quant.quantize(w, 4), b, 4);
        }
    }.f;
    const x_spec: zml.Tensor = .init(.{ 3, 8 }, .f32);
    const w_spec: zml.Tensor = .init(.{ 8, 4 }, .f32);
    const b_spec: zml.Tensor = .init(.{4}, .f32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{ x_spec, w_spec, b_spec }, .{});
    defer exe.deinit();
    var prng: std.Random.DefaultPrng = .init(9);
    const rnd = prng.random();
    var xd: [3][8]f32 = undefined;
    var wd: [8][4]f32 = undefined;
    var bd: [4]f32 = undefined;
    for (&xd) |*row| for (row) |*v| { v.* = rnd.float(f32) - 0.5; };
    for (&wd) |*row| for (row) |*v| { v.* = (rnd.float(f32) - 0.5) * 4; };
    for (&bd) |*v| v.* = rnd.float(f32) - 0.5;
    var xb = try bufFrom([3][8]f32, x_spec.shape(), &xd, platform);
    defer xb.deinit();
    var wb = try bufFrom([8][4]f32, w_spec.shape(), &wd, platform);
    defer wb.deinit();
    var bb = try bufFrom([4]f32, b_spec.shape(), &bd, platform);
    defer bb.deinit();
    var out = try exe.eval(alloc, io(), .{ xb, wb, bb });
    defer out.deinit();
    const got = try out.getValue([3][4]f32, io());
    var deq: [8][4]f32 = undefined;
    var scales: [2][4]f32 = undefined;
    hostDeq(8, 4, 4, &wd, &deq, &scales);
    for (0..3) |n| for (0..4) |j| {
        var want = bd[j];
        for (0..8) |k| want += xd[n][k] * deq[k][j];
        try std.testing.expectApproxEqAbs(want, got[n][j], 1e-3);
    };
}

test "ste quantize forward snaps to the int4 grid" {
    const platform = zml.testing.env();
    const f = struct { fn f(w: Tensor) Tensor { return wick.quant.steQuantize(w, 4); } }.f;
    const spec: zml.Tensor = .init(.{ 8, 4 }, .f32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    var prng: std.Random.DefaultPrng = .init(5);
    const rnd = prng.random();
    var wd: [8][4]f32 = undefined;
    for (&wd) |*row| for (row) |*v| { v.* = (rnd.float(f32) - 0.5) * 6; };
    var xb = try bufFrom([8][4]f32, spec.shape(), &wd, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([8][4]f32, io());
    var ref: [8][4]f32 = undefined;
    var scales: [2][4]f32 = undefined;
    hostDeq(8, 4, 4, &wd, &ref, &scales);
    var differs = false;
    for (0..8) |i| for (0..4) |j| {
        try std.testing.expectApproxEqAbs(ref[i][j], got[i][j], 1e-4);
        if (@abs(wd[i][j] - got[i][j]) > 1e-6) differs = true;
    };
    try std.testing.expect(differs); // forward really quantized
}

test "ste quantize gradient is straight-through (ones for sum)" {
    const platform = zml.testing.env();
    const f = struct { fn f(w: Tensor) Tensor { return wick.quant.steQuantize(w, 4).sumAll(); } }.f;
    const gf = struct { fn g(w: Tensor) Tensor { return wick.grad(f).call(.{w}); } }.g;
    const spec: zml.Tensor = .init(.{ 8, 4 }, .f32);
    var exe = try wick.jit(gf).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    var prng: std.Random.DefaultPrng = .init(5);
    const rnd = prng.random();
    var wd: [8][4]f32 = undefined;
    for (&wd) |*row| for (row) |*v| { v.* = (rnd.float(f32) - 0.5) * 6; };
    var xb = try bufFrom([8][4]f32, spec.shape(), &wd, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([8][4]f32, io());
    for (0..8) |i| for (0..4) |j| try std.testing.expectApproxEqAbs(@as(f32, 1), got[i][j], 1e-5);
}

test "ste grad flows through the quantized value in a loss" {
    const platform = zml.testing.env();
    const loss = struct {
        fn loss(w: Tensor) Tensor {
            const q = wick.quant.steQuantize(w, 4);
            const t = Tensor.scalar(0.5, .f32).broadcastTo(.init(.{ 8, 4 }, .f32));
            return q.sub(t).square().sumAll();
        }
    }.loss;
    const gf = struct { fn g(w: Tensor) Tensor { return wick.grad(loss).call(.{w}); } }.g;
    const spec: zml.Tensor = .init(.{ 8, 4 }, .f32);
    var exe = try wick.jit(gf).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    var prng: std.Random.DefaultPrng = .init(5);
    const rnd = prng.random();
    var wd: [8][4]f32 = undefined;
    for (&wd) |*row| for (row) |*v| { v.* = (rnd.float(f32) - 0.5) * 6; };
    var xb = try bufFrom([8][4]f32, spec.shape(), &wd, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([8][4]f32, io());
    var ref: [8][4]f32 = undefined;
    var scales: [2][4]f32 = undefined;
    hostDeq(8, 4, 4, &wd, &ref, &scales);
    for (0..8) |i| for (0..4) |j| {
        try std.testing.expectApproxEqAbs(2 * (ref[i][j] - 0.5), got[i][j], 1e-3);
    };
}

// ---- Sprint 2 (8.5): topk / iota / cmp / select + composites ----

test "topk forward values and indices (last axis, descending)" {
    const platform = zml.testing.env();
    const fv = struct { fn f(x: Tensor) Tensor { return x.topk(2).values; } }.f;
    const fi = struct { fn f(x: Tensor) Tensor { return x.topk(2).indices; } }.f;
    const spec: zml.Tensor = .init(.{ 2, 5 }, .f32);
    var vexe = try wick.jit(fv).compile(alloc, io(), platform, .{spec}, .{});
    defer vexe.deinit();
    var iexe = try wick.jit(fi).compile(alloc, io(), platform, .{spec}, .{});
    defer iexe.deinit();
    const xd = [2][5]f32{ .{ 0.1, 0.9, -0.3, 0.5, 0.2 }, .{ 3, 1, 4, 1.5, 2 } };
    var xb = try bufFrom([2][5]f32, spec.shape(), &xd, platform);
    defer xb.deinit();
    var vb = try vexe.eval(alloc, io(), .{xb});
    defer vb.deinit();
    const v = try vb.getValue([2][2]f32, io());
    try std.testing.expectApproxEqAbs(0.9, v[0][0], 1e-6);
    try std.testing.expectApproxEqAbs(0.5, v[0][1], 1e-6);
    try std.testing.expectApproxEqAbs(4, v[1][0], 1e-6);
    try std.testing.expectApproxEqAbs(3, v[1][1], 1e-6);
    var ib = try iexe.eval(alloc, io(), .{xb});
    defer ib.deinit();
    const idx = try ib.getValue([2][2]i32, io());
    try std.testing.expectEqualSlices(i32, &.{ 1, 3 }, &idx[0]);
    try std.testing.expectEqualSlices(i32, &.{ 2, 0 }, &idx[1]);
}

test "topk grad scatters to selected positions" {
    const f = struct { fn f(x: Tensor) Tensor { return x.topk(2).values.square().sumAll(); } }.f;
    try checkGrad2(f, 2, 4, &.{ .{ 0.3, -0.7, 1.1, 0.2 }, .{ -0.5, 0.9, 0.6, -1.2 } }, 2e-3);
}

test "topk jvp picks tangent at selected positions" {
    const f = struct { fn f(x: Tensor) Tensor { return x.topk(2).values.sumAll(); } }.f;
    try checkJvp1(f, 5, &.{ 0.1, 0.9, -0.3, 0.5, 0.2 }, &.{ 1, 2, 3, 4, 5 }, 2e-3);
}

test "cmp forward GT/EQ" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(x: Tensor) Tensor {
            const zero = Tensor.scalar(0, .f32);
            return x.cmp(zero, .GT).convert(.f32);
        }
    }.f;
    const spec: zml.Tensor = .init(.{4}, .f32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    const xd = [4]f32{ -1, 0, 0.5, 2 };
    var xb = try bufFrom([4]f32, spec.shape(), &xd, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([4]f32, io());
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, 1, 1 }, &got);
}

test "select routes gradient by predicate" {
    const f = struct {
        fn f(x: Tensor) Tensor {
            const zero = Tensor.scalar(0, .f32);
            return Tensor.select(x.cmp(zero, .GT), x, x.scale(0.5)).sumAll();
        }
    }.f;
    try checkGrad1(f, 4, &.{ -2, -0.5, 0.75, 3 }, 2e-3);
}

test "select grad with external predicate tensor" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(x: Tensor, y: Tensor) Tensor {
            const zero = Tensor.scalar(0, .f32);
            return Tensor.select(y.cmp(zero, .GT), x, x.zerosLike()).sumAll();
        }
    }.f;
    const gf = struct { fn g(x: Tensor, y: Tensor) Tensor { return wick.grad(f).call(.{ x, y }); } }.g;
    const spec: zml.Tensor = .init(.{4}, .f32);
    const spec2: zml.Tensor = .init(.{4}, .f32);
    var exe = try wick.jit(gf).compile(alloc, io(), platform, .{ spec, spec2 }, .{});
    defer exe.deinit();
    const xd = [4]f32{ 1, 2, 3, 4 };
    const yd = [4]f32{ -1, 1, -1, 1 };
    var xb = try bufFrom([4]f32, spec.shape(), &xd, platform);
    defer xb.deinit();
    var yb = try bufFrom([4]f32, spec.shape(), &yd, platform);
    defer yb.deinit();
    var out = try exe.eval(alloc, io(), .{ xb, yb });
    defer out.deinit();
    const got = try out.getValue([4]f32, io());
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 0, 1 }, &got);
}

test "iota forward" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(x: Tensor) Tensor {
            return Tensor.iota(.init(.{ 2, 3 }, .f32), 1).add(x);
        }
    }.f;
    const spec: zml.Tensor = .init(.{ 2, 3 }, .f32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    const xd = [2][3]f32{ .{ 10, 10, 10 }, .{ 20, 20, 20 } };
    var xb = try bufFrom([2][3]f32, spec.shape(), &xd, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([2][3]f32, io());
    try std.testing.expectEqualSlices(f32, &.{ 10, 11, 12 }, &got[0]);
    try std.testing.expectEqualSlices(f32, &.{ 20, 21, 22 }, &got[1]);
}

test "softplus grad matches finite differences" {
    const f = struct { fn f(x: Tensor) Tensor { return x.softplus().sumAll(); } }.f;
    try checkGrad1(f, 4, &.{ -2, -0.5, 0.75, 3 }, 2e-3);
}

test "l2norm rows have unit norm" {
    const platform = zml.testing.env();
    const f = struct { fn f(x: Tensor) Tensor { return x.l2norm(1, 1e-6); } }.f;
    const spec: zml.Tensor = .init(.{ 2, 3 }, .f32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    const xd = [2][3]f32{ .{ 3, 4, 0 }, .{ 1, 2, 2 } };
    var xb = try bufFrom([2][3]f32, spec.shape(), &xd, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([2][3]f32, io());
    try std.testing.expectApproxEqAbs(0.6, got[0][0], 1e-5);
    try std.testing.expectApproxEqAbs(0.8, got[0][1], 1e-5);
    try std.testing.expectApproxEqAbs(1.0 / 3.0, got[1][0], 1e-5);
}

test "repeatInterleave forward" {
    const platform = zml.testing.env();
    const f = struct { fn f(x: Tensor) Tensor { return x.repeatInterleave(1, 2); } }.f;
    const spec: zml.Tensor = .init(.{ 2, 3 }, .f32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    const xd = [2][3]f32{ .{ 1, 2, 3 }, .{ 4, 5, 6 } };
    var xb = try bufFrom([2][3]f32, spec.shape(), &xd, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const got = try out.getValue([2][6]f32, io());
    try std.testing.expectEqualSlices(f32, &.{ 1, 1, 2, 2, 3, 3 }, &got[0]);
    try std.testing.expectEqualSlices(f32, &.{ 4, 4, 5, 5, 6, 6 }, &got[1]);
}

// ---- Sprint 2 (8.6): Qwen4-35B-A3B architecture ----

const q4 = wick.models.qwen4;

fn tinyQ4() q4.Config {
    return .{
        .vocab_size = 32,
        .hidden_size = 16,
        .num_layers = 4,
        .full_attention_interval = 4,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 8,
        .linear_value_head_dim = 8,
        .linear_conv_kernel_dim = 4,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 8,
        .partial_rotary_factor = 0.5,
        .indexer_n_heads = 2,
        .indexer_kv_heads = 1,
        .indexer_head_dim = 8,
        .indexer_budget = 8,
        .indexer_compress_ratio = 4,
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 8,
        .shared_expert_intermediate_size = 8,
        .hc_count = 4,
        .hc_lowrank = 8,
    };
}

test "qwen4 tiny full forward produces finite logits" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(ids: Tensor) Tensor {
            var prng: std.Random.DefaultPrng = .init(42);
            const m = q4.init(std.heap.page_allocator, tinyQ4(), prng.random());
            defer q4.deinit(m, std.heap.page_allocator);
            return m.forward(ids);
        }
    }.f;
    const ids_spec: zml.Tensor = .init(.{8}, .i32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{ids_spec}, .{});
    defer exe.deinit();
    const ids = [8]i32{ 1, 5, 3, 29, 0, 17, 8, 2 };
    var ib = try bufFrom([8]i32, ids_spec.shape(), &ids, platform);
    defer ib.deinit();
    var out = try exe.eval(alloc, io(), .{ib});
    defer out.deinit();
    const logits = try out.getValue([8][32]f32, io());
    for (logits) |row| for (row) |v| {
        try std.testing.expect(std.math.isFinite(v));
    };
}

test "qwen4 tiny forward at non-multiple-of-ratio length" {
    const platform = zml.testing.env();
    const f = struct {
        fn f(ids: Tensor) Tensor {
            var prng: std.Random.DefaultPrng = .init(42);
            const m = q4.init(std.heap.page_allocator, tinyQ4(), prng.random());
            defer q4.deinit(m, std.heap.page_allocator);
            return m.forward(ids);
        }
    }.f;
    const ids_spec: zml.Tensor = .init(.{10}, .i32);
    var exe = try wick.jit(f).compile(alloc, io(), platform, .{ids_spec}, .{});
    defer exe.deinit();
    const ids = [10]i32{ 1, 5, 3, 29, 0, 17, 8, 2, 6, 11 };
    var ib = try bufFrom([10]i32, ids_spec.shape(), &ids, platform);
    defer ib.deinit();
    var out = try exe.eval(alloc, io(), .{ib});
    defer out.deinit();
    const logits = try out.getValue([10][32]f32, io());
    for (logits) |row| for (row) |v| {
        try std.testing.expect(std.math.isFinite(v));
    };
}

test "qwen4 MoE grad flows to input" {
    const platform = zml.testing.env();
    const loss = struct {
        fn loss(x: Tensor) Tensor {
            var prng: std.Random.DefaultPrng = .init(7);
            const moe = q4.initMoE(prng.random(), tinyQ4());
            return moe.forward(x, tinyQ4()).square().sumAll();
        }
    }.loss;
    const gf = struct { fn g(x: Tensor) Tensor { return wick.grad(loss).call(.{x}); } }.g;
    const spec: zml.Tensor = .init(.{ 1, 8, 16 }, .f32);
    var exe = try wick.jit(gf).compile(alloc, io(), platform, .{spec}, .{});
    defer exe.deinit();
    var data_prng: std.Random.DefaultPrng = .init(9);
    var xd: [1][8][16]f32 = undefined;
    for (&xd) |*b| for (b) |*row| for (row) |*v| { v.* = (data_prng.random().float(f32) - 0.5); };
    var xb = try bufFrom([1][8][16]f32, spec.shape(), &xd, platform);
    defer xb.deinit();
    var out = try exe.eval(alloc, io(), .{xb});
    defer out.deinit();
    const g = try out.getValue([1][8][16]f32, io());
    var nonzero: usize = 0;
    for (g) |b| for (b) |row| for (row) |v| {
        try std.testing.expect(std.math.isFinite(v));
        if (v != 0) nonzero += 1;
    };
    try std.testing.expect(nonzero > 0);
}

// ---- Sprint 3: param-tree reflection over arrays / unions / optionals ----

test "adam trains params with array/union/optional leaves (reflection)" {
    const platform = zml.testing.env();
    const P = struct {
        arr: [2]Tensor,
        sel: union(enum) { x: Tensor, y: Tensor },
        opt: ?Tensor,
    };
    const S = wick.optim.State(P);
    const lossFn = struct {
        fn f(p: P) Tensor {
            var acc = p.arr[0].square().sumAll().add(p.arr[1].square().sumAll());
            acc = acc.add(switch (p.sel) {
                inline else => |t| t.square().sumAll(),
            });
            if (p.opt) |t| acc = acc.add(t.square().sumAll());
            return acc;
        }
    }.f;
    const step_fn = struct {
        fn f(p: P, s: S, step: Tensor) struct { P, S, Tensor, Tensor } {
            const r = wick.valueAndGrad(lossFn).call(.{p});
            const a = wick.optim.adam(p, r.grads, s, step, .{ .lr = 0.1 });
            return .{ a.params, a.state, a.step, r.value };
        }
    }.f;
    const sp = struct { fn s() zml.Tensor { return .init(.{3}, .f32); } }.s;
    const ss: zml.Tensor = .init(.{}, .f32);
    const sh: zml.Shape = .init(.{3}, .f32);
    const p_spec: wick.Lowered(P) = .{
        .arr = .{ sp(), sp() },
        .sel = .{ .x = sp() },
        .opt = sp(),
    };
    const s_spec: wick.Lowered(S) = .{
        .arr = .{ .{ .m = sp(), .v = sp() }, .{ .m = sp(), .v = sp() } },
        .sel = .{ .x = .{ .m = sp(), .v = sp() } },
        .opt = .{ .m = sp(), .v = sp() },
    };
    var exe = try wick.jit(step_fn).compile(alloc, io(), platform, .{ p_spec, s_spec, ss }, .{});
    defer exe.deinit();
    const d = [3]f32{ 2, -1, 3 };
    const z = [3]f32{ 0, 0, 0 };
    var a0 = try bufFrom([3]f32, sh, &d, platform);
    var a1 = try bufFrom([3]f32, sh, &d, platform);
    var sx = try bufFrom([3]f32, sh, &d, platform);
    var op = try bufFrom([3]f32, sh, &d, platform);
    var ma0 = try bufFrom([3]f32, sh, &z, platform);
    var va0 = try bufFrom([3]f32, sh, &z, platform);
    var ma1 = try bufFrom([3]f32, sh, &z, platform);
    var va1 = try bufFrom([3]f32, sh, &z, platform);
    var msx = try bufFrom([3]f32, sh, &z, platform);
    var vsx = try bufFrom([3]f32, sh, &z, platform);
    var mop = try bufFrom([3]f32, sh, &z, platform);
    var vop = try bufFrom([3]f32, sh, &z, platform);
    var sb = try zml.Buffer.scalar(io(), platform, @as(f32, 0), .f32);
    var runner = try exe.runner(alloc);
    defer runner.deinit(alloc);
    var first_loss: f32 = 0;
    var last_loss: f32 = 0;
    for (0..200) |it| {
        var loss_buf: zml.Buffer = undefined;
        runner.run(
            io(),
            .{ .{ .{ a0, a1 }, .{ .x = sx }, op }, .{ .{ .{ ma0, va0 }, .{ ma1, va1 } }, .{ .x = .{ .m = msx, .v = vsx } }, .{ .m = mop, .v = vop } }, sb },
            .{ .{ .{ &a0, &a1 }, .{ .x = &sx }, &op }, .{ .{ .{ &ma0, &va0 }, .{ &ma1, &va1 } }, .{ .x = .{ .m = &msx, .v = &vsx } }, .{ .m = &mop, .v = &vop } }, &sb, &loss_buf },
            .{ .wait = true },
        );
        const l = try loss_buf.getValue(f32, io());
        loss_buf.deinit();
        if (it == 0) first_loss = l;
        last_loss = l;
    }
    const av = try a0.getValue([3]f32, io());
    const ov = try op.getValue([3]f32, io());
    inline for (.{ &a0, &a1, &sx, &op, &ma0, &va0, &ma1, &va1, &msx, &vsx, &mop, &vop, &sb }) |b| b.deinit();
    try std.testing.expect(last_loss < first_loss * 1e-3);
    for (av) |v| try std.testing.expect(@abs(v) < 0.1);
    for (ov) |v| try std.testing.expect(@abs(v) < 0.1);
}


test "q5kAffine reconstructs Q5_K dequant (synthetic blocks)" {
    const gguf = @import("gguf.zig");
    const n = 512;
    const raw = try alloc.alloc(u8, n / 256 * 176);
    defer alloc.free(raw);
    var prng: std.Random.DefaultPrng = .init(42);
    const rnd = prng.random();
    for (raw) |*b| b.* = rnd.int(u8);
    for (0..n / 256) |b| {
        const blk = raw[b * 176 ..][0..176];
        std.mem.writeInt(u16, blk[0..2], @bitCast(@as(f16, 0.5)), .little);
        std.mem.writeInt(u16, blk[2..4], @bitCast(@as(f16, 0.25)), .little);
    }
    const info: gguf.Info = .{ .name = "t", .dims = &.{n}, .dtype = .q5_K, .offset = 0 };
    const ref = try alloc.alloc(f32, n);
    defer alloc.free(ref);
    gguf.dequantRange(info, raw, ref, 0, n);
    const q = try alloc.alloc(u8, n);
    defer alloc.free(q);
    const sc = try alloc.alloc(f16, n / 32);
    defer alloc.free(sc);
    const mn = try alloc.alloc(f16, n / 32);
    defer alloc.free(mn);
    gguf.q5kAffine(raw, q, sc, mn);
    var max_rel: f32 = 0;
    for (0..n) |e| {
        const w = @as(f32, @floatFromInt(q[e])) * @as(f32, @floatCast(sc[e / 32])) - @as(f32, @floatCast(mn[e / 32]));
        const d = @abs(w - ref[e]);
        const rel = d / @max(@abs(ref[e]), 1e-6);
        max_rel = @max(max_rel, rel);
    }
    // f16 scale/min rounding only; codes exact.
    try std.testing.expect(max_rel < 0.002);
}
