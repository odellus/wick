//! End-to-end MLP regression with Wick AD + Adam on ZML.
//! Fits y = sin(x) on [-3, 3] with a 1->16->1 tanh MLP. The whole training step
//! (forward, MSE loss, gradients, Adam update with donated moment state) is
//! compiled once; iterations run on device with no recompilation.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = wick.Tensor;

const log = std.log.scoped(.mlp);

const N = 128;
const H = 16;
const ITERS = 600;
const CFG = wick.optim.AdamConfig{ .lr = 0.01 };

const M = wick.nn.MLP(&.{ 1, H, 1 });
const S = wick.optim.State(M);

fn lossFn(m: M, x: Tensor, y: Tensor) Tensor {
    const d = m.forward(x, .tanh).sub(y);
    return d.square().meanAll();
}

fn trainStep(m: M, s: S, step: Tensor, x: Tensor, y: Tensor) struct { M, S, Tensor, Tensor } {
    const r = wick.valueAndGrad(lossFn).call(.{ m, x, y });
    const a = wick.optim.adam(m, r.grads, s, step, CFG);
    return .{ a.params, a.state, a.step, r.value };
}

fn buf(comptime T: type, io: std.Io, plat: *const zml.Platform, shape: zml.Shape, data: *const T) !zml.Buffer {
    return zml.Buffer.fromSlice(io, plat, zml.Slice.init(shape, std.mem.asBytes(data)));
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);

    var prng: std.Random.DefaultPrng = .init(11);
    const rnd = prng.random();

    // Data: y = sin(x), x uniform in [-3, 3].
    var xd: [N][1]f32 = undefined;
    var yd: [N][1]f32 = undefined;
    for (&xd, &yd) |*xr, *yr| {
        xr[0] = rnd.float(f32) * 6 - 3;
        yr[0] = @sin(xr[0]);
    }

    // He-init weights, zero biases and moments.
    var w0: [1][H]f32 = undefined;
    var b0: [H]f32 = undefined;
    var w1: [H][1]f32 = undefined;
    var b1: [1]f32 = undefined;
    wick.nn.initLinear(rnd, 1, H, &w0, &b0);
    wick.nn.initLinear(rnd, H, 1, &w1, &b1);
    var mw0: [1][H]f32 = @splat(@splat(0));
    var vw0: [1][H]f32 = @splat(@splat(0));
    var mb0: [H]f32 = @splat(0);
    var vb0: [H]f32 = @splat(0);
    var mw1: [H][1]f32 = @splat(@splat(0));
    var vw1: [H][1]f32 = @splat(@splat(0));
    var mb1: [1]f32 = @splat(0);
    var vb1: [1]f32 = @splat(0);

    const sh_w0: zml.Shape = .init(.{ 1, H }, .f32);
    const sh_b0: zml.Shape = .init(.{H}, .f32);
    const sh_w1: zml.Shape = .init(.{ H, 1 }, .f32);
    const sh_b1: zml.Shape = .init(.{1}, .f32);
    const x_spec: zml.Tensor = .init(.{ N, 1 }, .f32);
    const y_spec: zml.Tensor = .init(.{ N, 1 }, .f32);
    const s_spec: zml.Tensor = .init(.{}, .f32);
    const m_spec: wick.Lowered(M) = .{ .layers = .{
        .{ .w = .init(.{ 1, H }, .f32), .b = .init(.{H}, .f32) },
        .{ .w = .init(.{ H, 1 }, .f32), .b = .init(.{1}, .f32) },
    } };
    const st_spec: wick.Lowered(S) = .{ .layers = .{
        .{ .w = .{ .m = .init(.{ 1, H }, .f32), .v = .init(.{ 1, H }, .f32) }, .b = .{ .m = .init(.{H}, .f32), .v = .init(.{H}, .f32) } },
        .{ .w = .{ .m = .init(.{ H, 1 }, .f32), .v = .init(.{ H, 1 }, .f32) }, .b = .{ .m = .init(.{1}, .f32), .v = .init(.{1}, .f32) } },
    } };

    log.info("compiling MLP training step...", .{});
    var exe = try wick.jit(trainStep).compile(allocator, io, platform, .{ m_spec, st_spec, s_spec, x_spec, y_spec }, .{});
    defer exe.deinit();
    log.info("compiled.", .{});

    var w0b = try buf([1][H]f32, io, platform, sh_w0, &w0);
    var b0b = try buf([H]f32, io, platform, sh_b0, &b0);
    var w1b = try buf([H][1]f32, io, platform, sh_w1, &w1);
    var b1b = try buf([1]f32, io, platform, sh_b1, &b1);
    var mw0b = try buf([1][H]f32, io, platform, sh_w0, &mw0);
    var vw0b = try buf([1][H]f32, io, platform, sh_w0, &vw0);
    var mb0b = try buf([H]f32, io, platform, sh_b0, &mb0);
    var vb0b = try buf([H]f32, io, platform, sh_b0, &vb0);
    var mw1b = try buf([H][1]f32, io, platform, sh_w1, &mw1);
    var vw1b = try buf([H][1]f32, io, platform, sh_w1, &vw1);
    var mb1b = try buf([1]f32, io, platform, sh_b1, &mb1);
    var vb1b = try buf([1]f32, io, platform, sh_b1, &vb1);
    var xb = try buf([N][1]f32, io, platform, x_spec.shape(), &xd);
    defer xb.deinit();
    var yb = try buf([N][1]f32, io, platform, y_spec.shape(), &yd);
    defer yb.deinit();
    var sb = try zml.Buffer.scalar(io, platform, @as(f32, 0), .f32);

    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);

    var first_loss: f32 = 0;
    var last_loss: f32 = 0;
    for (0..ITERS) |it| {
        var loss_buf: zml.Buffer = undefined;
        runner.run(
            io,
            .{
                .{ .{ .{ w0b, b0b }, .{ w1b, b1b } } },
                .{ .{ .{ .{ mw0b, vw0b }, .{ mb0b, vb0b } }, .{ .{ mw1b, vw1b }, .{ mb1b, vb1b } } } },
                sb, xb, yb,
            },
            .{
                .{ .{ .{ &w0b, &b0b }, .{ &w1b, &b1b } } },
                .{ .{ .{ .{ &mw0b, &vw0b }, .{ &mb0b, &vb0b } }, .{ .{ &mw1b, &vw1b }, .{ &mb1b, &vb1b } } } },
                &sb, &loss_buf,
            },
            .{ .wait = true },
        );
        const l = try loss_buf.getValue(f32, io);
        loss_buf.deinit();
        if (it == 0) first_loss = l;
        last_loss = l;
        if (it % 100 == 0 or it == ITERS - 1) log.info("iter {d:3}: loss = {d:.6}", .{ it, l });
    }

    w0b.deinit();
    b0b.deinit();
    w1b.deinit();
    b1b.deinit();
    mw0b.deinit();
    vw0b.deinit();
    mb0b.deinit();
    vb0b.deinit();
    mw1b.deinit();
    vw1b.deinit();
    mb1b.deinit();
    vb1b.deinit();
    sb.deinit();

    if (!(last_loss < first_loss * 0.05)) {
        log.err("loss did not decrease enough: {d} -> {d}", .{ first_loss, last_loss });
        return error.LossDidNotDecrease;
    }
    log.info("OK: MLP fit sin(x), loss {d:.6} -> {d:.6}", .{ first_loss, last_loss });
}
