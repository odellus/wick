//! Sprint 12.10 diagnostic (Astra Step 0): standalone exact-shape prefill GEMM
//! timing. gemmSym vs gemmSymW vs quantize-only at the GDN projection shapes,
//! repeated synced invocations, reports us/iter + effective TOPS.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = zml.Tensor;
const WT = wick.Tensor;

pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.gemm_time);

fn Sym(comptime M: i64, comptime N: i64, comptime K: i64, comptime wide: bool) type {
    return struct {
        fn f(x: Tensor, q: Tensor, sc: Tensor) Tensor {
            const q8 = wick.i8wmma.quantize(1, M, K, WT.fromZml(x));
            const y = if (wide) wick.i8wmma.gemmSymW(M, N, K, q8.xq, q8.xd, WT.fromZml(q), WT.fromZml(sc))
                else wick.i8wmma.gemmSym(M, N, K, q8.xq, q8.xd, WT.fromZml(q), WT.fromZml(sc));
            return y.z;
        }
    };
}
fn Quant(comptime M: i64, comptime K: i64) type {
    return struct {
        fn f(x: Tensor) Tensor {
            const q8 = wick.i8wmma.quantize(1, M, K, WT.fromZml(x));
            return q8.xq.z;
        }
    };
}

fn Small(comptime M: i64, comptime K: i64) type {
    return struct {
        fn f(x: Tensor, q: Tensor, sc: Tensor) Tensor {
            const wq = WT.fromZml(q);
            const sf = WT.fromZml(sc).repeatInterleave(1, 32);
            const wf = wq.convert(.f16).mul(sf.broadcastTo(wq.shape()));
            const y = WT.fromZml(x).reshape(.{ M, K }).matmul(wf.transpose(.{ 1, 0 }));
            return y.z;
        }
    };
}

fn benchShape(alloc: std.mem.Allocator, io: std.Io, platform: *zml.Platform, comptime M: i64, comptime N: i64, comptime K: i64) !void {
    const G = K / 32;
    var prng: std.Random.DefaultPrng = .init(7);
    const rnd = prng.random();
    const q = try alloc.alloc(i8, N * K);
    defer alloc.free(q);
    for (q) |*v| v.* = @intFromFloat(@round((rnd.float(f32) - 0.5) * 200));
    const sc = try alloc.alloc(f16, N * G);
    defer alloc.free(sc);
    for (sc) |*v| v.* = @floatCast(0.001 + rnd.float(f32) * 0.01);
    const x = try alloc.alloc(f16, M * K);
    defer alloc.free(x);
    for (x) |*v| v.* = @floatCast(rnd.float(f32) - 0.5);
    const xs: Tensor = .init(.{ M, K }, .f16);
    const qs: Tensor = .init(.{ N, K }, .i8);
    const ss: Tensor = .init(.{ N, G }, .f16);
    var xb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xs.shape(), std.mem.sliceAsBytes(x)));
    defer xb.deinit();
    var qb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(qs.shape(), std.mem.sliceAsBytes(q)));
    defer qb.deinit();
    var sb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ss.shape(), std.mem.sliceAsBytes(sc)));
    defer sb.deinit();
    const R = 50;
    const flop = 2.0 * @as(f64, @floatFromInt(M * N * K));
    // quantize-only
    {
        var exe = try platform.compileFn(alloc, io, Quant(M, K).f, .{xs}, .{});
        defer exe.deinit();
        var runner = try exe.runner(alloc);
        defer runner.deinit(alloc);
        var yb: zml.Buffer = undefined;
        runner.run(io, .{xb}, .{&yb}, .{ .wait = true });
        yb.deinit();
        const t0: std.Io.Timestamp = .now(io, .awake);
        for (0..R) |_| { runner.run(io, .{xb}, .{&yb}, .{ .wait = true }); yb.deinit(); }
        const us = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e3 / R;
        log.info("M{d} N{d} K{d} quantize: {d:.1} us", .{ M, N, K, us });
    }
    if (N < 64) {
        // denseSym small-N path: dequant the tiny weight to f16 + f16 matmul
        // (gemmSym needs N>=64 tiles; b/a N32 never reaches it in the model).
        var exe = try platform.compileFn(alloc, io, Small(M, K).f, .{ xs, qs, ss }, .{});
        defer exe.deinit();
        var runner = try exe.runner(alloc);
        defer runner.deinit(alloc);
        var yb: zml.Buffer = undefined;
        runner.run(io, .{ xb, qb, sb }, .{&yb}, .{ .wait = true });
        yb.deinit();
        const t0: std.Io.Timestamp = .now(io, .awake);
        for (0..R) |_| { runner.run(io, .{ xb, qb, sb }, .{&yb}, .{ .wait = true }); yb.deinit(); }
        const us = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e3 / R;
        const tops = flop / (us * 1e-6) / 1e12;
        log.info("M{d} N{d} K{d} f16-dequant: {d:.1} us = {d:.2} TOPS", .{ M, N, K, us, tops });
    } else inline for (.{ false, true }) |wide| {
        var exe = try platform.compileFn(alloc, io, Sym(M, N, K, wide).f, .{ xs, qs, ss }, .{});
        defer exe.deinit();
        var runner = try exe.runner(alloc);
        defer runner.deinit(alloc);
        var yb: zml.Buffer = undefined;
        runner.run(io, .{ xb, qb, sb }, .{&yb}, .{ .wait = true });
        yb.deinit();
        const t0: std.Io.Timestamp = .now(io, .awake);
        for (0..R) |_| { runner.run(io, .{ xb, qb, sb }, .{&yb}, .{ .wait = true }); yb.deinit(); }
        const us = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e3 / R;
        const tops = flop / (us * 1e-6) / 1e12;
        log.info("M{d} N{d} K{d} {s}: {d:.1} us = {d:.2} TOPS", .{ M, N, K, if (wide) "gemmSymW" else "gemmSym ", us, tops });
    }
}

pub fn main(init: std.process.Init) !void {
    _ = &zml.bazel.runfiles;
    const alloc = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(alloc, io, .{});
    defer platform.deinit(alloc, io);
    if (platform.target != .rocm) return error.NotRocm;
    try benchShape(alloc, io, platform, 256, 8192, 2048); // qkv
    try benchShape(alloc, io, platform, 256, 4096, 2048); // z
    try benchShape(alloc, io, platform, 256, 2048, 4096); // out_proj
    try benchShape(alloc, io, platform, 256, 32, 2048);   // b/a
    try benchShape(alloc, io, platform, 256, 256, 8192);  // hc mix_down
    try benchShape(alloc, io, platform, 256, 8192, 256);  // hc mix_up
    try benchShape(alloc, io, platform, 256, 4, 8192);    // hc inject_w
}
