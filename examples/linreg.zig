//! Vertical slice: train linear regression with Wick AD on ZML.
//! The whole training step (forward, loss, gradients, SGD update) is compiled
//! once; parameter buffers are donated in-place, so iterations run entirely
//! on device with no recompilation and no host round-trips for weights.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = wick.Tensor;

const log = std.log.scoped(.linreg);

const D = 4;
const N = 64;
const ITERS = 200;
const LR = 0.05;

const WParams = struct { w: Tensor, b: Tensor };
const ZParams = wick.Lowered(WParams);

fn lossFn(p: WParams, x: Tensor, y: Tensor) Tensor {
    const pred = x.matmul(p.w).add(p.b);
    const d = pred.sub(y);
    return d.square().meanAll();
}

fn trainStep(p: WParams, x: Tensor, y: Tensor) struct { WParams, Tensor } {
    const r = wick.valueAndGrad(lossFn).call(.{ p, x, y });
    const p2 = wick.optim.sgd(p, r.grads, LR);
    return .{ p2, r.value };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    log.info("platform: {s}", .{@tagName(platform.target)});

    // Synthetic data: y = X w_true + b_true + tiny noise.
    var prng: std.Random.DefaultPrng = .init(7);
    const rnd = prng.random();
    const w_true = [D]f32{ 1.5, -2.0, 0.7, 3.0 };
    const b_true: f32 = 0.5;
    var xd: [N][D]f32 = undefined;
    var yd: [N][1]f32 = undefined;
    for (&xd, &yd) |*xrow, *yrow| {
        var acc: f32 = b_true;
        for (xrow, w_true) |*v, w| {
            v.* = rnd.float(f32) * 2 - 1;
            acc += v.* * w;
        }
        yrow[0] = acc + (rnd.float(f32) - 0.5) * 0.01;
    }

    const x_spec: zml.Tensor = .init(.{ N, D }, .f32);
    const y_spec: zml.Tensor = .init(.{ N, 1 }, .f32);
    const p_spec: ZParams = .{ .w = .init(.{ D, 1 }, .f32), .b = .init(.{1}, .f32) };

    log.info("compiling training step...", .{});
    var exe = try wick.jit(trainStep).compile(allocator, io, platform, .{ p_spec, x_spec, y_spec }, .{});
    defer exe.deinit();
    log.info("compiled.", .{});

    var wd: [D][1]f32 = @splat(.{0});
    var bd: [1]f32 = .{0};
    var wb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(p_spec.w.shape(), std.mem.asBytes(&wd)));
    var bb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(p_spec.b.shape(), std.mem.asBytes(&bd)));
    var xb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(x_spec.shape(), std.mem.asBytes(&xd)));
    defer xb.deinit();
    var yb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(y_spec.shape(), std.mem.asBytes(&yd)));
    defer yb.deinit();

    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);

    var first_loss: f32 = 0;
    var last_loss: f32 = 0;
    for (0..ITERS) |it| {
        var loss_buf: zml.Buffer = undefined;
        runner.run(io, .{ .{ wb, bb }, xb, yb }, .{ .{ &wb, &bb }, &loss_buf }, .{ .wait = true });
        const l = try loss_buf.getValue(f32, io);
        loss_buf.deinit();
        if (it == 0) first_loss = l;
        last_loss = l;
        if (it % 40 == 0 or it == ITERS - 1) log.info("iter {d:3}: loss = {d:.6}", .{ it, l });
    }

    const wv = try wb.getValue([D][1]f32, io);
    const bv = try bb.getValue([1]f32, io);
    wb.deinit();
    bb.deinit();
    log.info("learned w = {any} (true {any})", .{ wv, w_true });
    log.info("learned b = {d:.4} (true {d:.4})", .{ bv[0], b_true });

    if (!(last_loss < first_loss * 0.01)) {
        log.err("loss did not decrease enough: {d} -> {d}", .{ first_loss, last_loss });
        return error.LossDidNotDecrease;
    }
    for (wv, w_true) |w, wt| {
        if (@abs(w[0] - wt) > 0.05) return error.WeightsNotRecovered;
    }
    if (@abs(bv[0] - b_true) > 0.05) return error.BiasNotRecovered;
    log.info("OK: loss {d:.6} -> {d:.6}, parameters recovered.", .{ first_loss, last_loss });
}
