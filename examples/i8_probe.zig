//! i8 weight-traffic probe: f16 vs i8 gemv at lm_head shape on ROCm.
//! Variant A: f16 x f16 dot (baseline, ~1 GB weight read).
//! Variant B: i8 x i8 dot (output i8 -- SPEED ONLY, accumulation wraps).
//! Variant C: i8 weights converted to f16 in-graph, then f16 dot
//!            (tests whether XLA fuses the convert into the gemm load).
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = wick.Tensor;

const log = std.log.scoped(.i8_probe);

const K: i64 = 2048;
const N: i64 = 248320;
const ITERS = 50;

fn mmF16(a: Tensor, b: Tensor) Tensor {
    return a.matmul(b);
}
fn mmI8(a: Tensor, b: Tensor) Tensor {
    return a.matmul(b);
}
fn mmCvt(a: Tensor, b: Tensor) Tensor {
    return a.matmul(b.convert(.f16));
}
fn mmDeq(a: Tensor, b: Tensor, s: Tensor) Tensor {
    const w = b.convert(.f16).mul(s.broadcastTo(b.shape()));
    return a.matmul(w);
}
// Group-32 scales [K/32, N] applied via batched-gemm decomposition:
// y = sum_G bmm(x_g, q_g * s_g). The scale broadcast is inside the bmm
// operand (same pattern as per-channel dot fusion), no repeatInterleave.
fn mmGrouped(a: Tensor, b: Tensor, s: Tensor) Tensor {
    const G: i64 = 64;
    const g: i64 = 32;
    const at = a.reshape(.{ 1, G, g }).transpose(.{ 1, 0, 2 });
    const w = b.reshape(.{ G, g, N }).convert(.f16).mul(s.reshape(.{ G, 1, N }).broadcastTo(.init(.{ G, g, N }, .f16)));
    return at.bmm(w).sumAxis(0).reshape(.{ 1, N });
}
// Group-32 via repeatInterleave (control: known to break dot-operand fusion).
fn mmGroupRI(a: Tensor, b: Tensor, s: Tensor) Tensor {
    const w = b.convert(.f16).mul(s.repeatInterleave(0, 32));
    return a.matmul(w);
}

fn elapsedMs(start: std.Io.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(start.untilNow(io, .awake).toNanoseconds())) / 1e6;
}

fn bench(comptime f: anytype, allocator: std.mem.Allocator, io: std.Io, platform: *zml.Platform, a_dt: zml.DataType, b_dt: zml.DataType, label: []const u8, weight_bytes: f64) !void {
    const sa: zml.Tensor = .init(.{ 1, K }, a_dt);
    const sb: zml.Tensor = .init(.{ K, N }, b_dt);
    var exe = try wick.jit(f).compile(allocator, io, platform, .{ sa, sb }, .{});
    defer exe.deinit();

    var prng: std.Random.DefaultPrng = .init(7);
    const rnd = prng.random();
    const ak: usize = @intCast(K);
    const bk: usize = @intCast(K * N);
    var ab = blk: {
        if (a_dt == .i8) {
            const d = try allocator.alloc(i8, ak);
            defer allocator.free(d);
            for (d) |*v| v.* = rnd.int(i8);
            break :blk try zml.Buffer.fromSlice(io, platform, zml.Slice.init(sa.shape(), std.mem.sliceAsBytes(d)));
        }
        const d = try allocator.alloc(f16, ak);
        defer allocator.free(d);
        for (d) |*v| v.* = @floatCast(rnd.float(f32) - 0.5);
        break :blk try zml.Buffer.fromSlice(io, platform, zml.Slice.init(sa.shape(), std.mem.sliceAsBytes(d)));
    };
    defer ab.deinit();
    var bb = blk: {
        if (b_dt == .i8) {
            const d = try allocator.alloc(i8, bk);
            defer allocator.free(d);
            for (d) |*v| v.* = rnd.int(i8);
            break :blk try zml.Buffer.fromSlice(io, platform, zml.Slice.init(sb.shape(), std.mem.sliceAsBytes(d)));
        }
        const d = try allocator.alloc(f16, bk);
        defer allocator.free(d);
        for (d) |*v| v.* = @floatCast(rnd.float(f32) - 0.5);
        break :blk try zml.Buffer.fromSlice(io, platform, zml.Slice.init(sb.shape(), std.mem.sliceAsBytes(d)));
    };
    defer bb.deinit();

    {
        var w = try exe.eval(allocator, io, .{ ab, bb });
        w.deinit();
    }
    const t0: std.Io.Timestamp = .now(io, .awake);
    for (0..ITERS) |_| {
        var out = try exe.eval(allocator, io, .{ ab, bb });
        defer out.deinit();
        const sl = try out.toSliceAlloc(allocator, io);
        defer sl.free(allocator);
        std.mem.doNotOptimizeAway(sl.data()[0]);
    }
    const ms = elapsedMs(t0, io) / ITERS;
    log.info("{s}: {d:.3} ms/gemv, {d:.1} GB/s effective weight traffic", .{ label, ms, weight_bytes / (ms / 1000) / 1e9 });
}

fn bench3(comptime f: anytype, allocator: std.mem.Allocator, io: std.Io, platform: *zml.Platform, label: []const u8) !void {
    const sa: zml.Tensor = .init(.{ 1, K }, .f16);
    const sb: zml.Tensor = .init(.{ K, N }, .i8);
    const ss: zml.Tensor = .init(.{ K / 32, N }, .f16);
    var exe = try wick.jit(f).compile(allocator, io, platform, .{ sa, sb, ss }, .{});
    defer exe.deinit();
    var prng: std.Random.DefaultPrng = .init(9);
    const rnd = prng.random();
    const ak: usize = @intCast(K);
    const bk: usize = @intCast(K * N);
    const sk: usize = @intCast(K / 32 * N);
    const ad = try allocator.alloc(f16, ak);
    defer allocator.free(ad);
    for (ad) |*v| v.* = @floatCast(rnd.float(f32) - 0.5);
    const bd = try allocator.alloc(i8, bk);
    defer allocator.free(bd);
    for (bd) |*v| v.* = rnd.int(i8);
    const sd = try allocator.alloc(f16, sk);
    defer allocator.free(sd);
    for (sd) |*v| v.* = @floatCast(rnd.float(f32) * 0.01);
    var ab = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(sa.shape(), std.mem.sliceAsBytes(ad)));
    defer ab.deinit();
    var bb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(sb.shape(), std.mem.sliceAsBytes(bd)));
    defer bb.deinit();
    var sb2 = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ss.shape(), std.mem.sliceAsBytes(sd)));
    defer sb2.deinit();
    {
        var w = try exe.eval(allocator, io, .{ ab, bb, sb2 });
        w.deinit();
    }
    const t0: std.Io.Timestamp = .now(io, .awake);
    for (0..ITERS) |_| {
        var out = try exe.eval(allocator, io, .{ ab, bb, sb2 });
        defer out.deinit();
        const sl = try out.toSliceAlloc(allocator, io);
        defer sl.free(allocator);
        std.mem.doNotOptimizeAway(sl.data()[0]);
    }
    const ms = elapsedMs(t0, io) / ITERS;
    const i8_bytes = @as(f64, @floatFromInt(K * N));
    log.info("{s}: {d:.3} ms/gemv, {d:.1} GB/s effective", .{ label, ms, i8_bytes / (ms / 1000) / 1e9 });
}

pub fn main(init: std.process.Init) !void {
    _ = &zml.bazel.runfiles;
    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    log.info("platform target = {s}", .{@tagName(platform.target)});

    const f16_bytes = @as(f64, @floatFromInt(K * N)) * 2;
    const i8_bytes = @as(f64, @floatFromInt(K * N));
    try bench(mmF16, allocator, io, platform, .f16, .f16, "A f16xf16", f16_bytes);
    try bench(mmI8, allocator, io, platform, .i8, .i8, "B i8xi8 (speed only)", i8_bytes);
    try bench(mmCvt, allocator, io, platform, .f16, .i8, "C i8->f16 convert+f16 dot", i8_bytes);
    {
        const sa: zml.Tensor = .init(.{ 1, K }, .f16);
        const sb: zml.Tensor = .init(.{ K, N }, .i8);
        const ss: zml.Tensor = .init(.{ 1, N }, .f16);
        var exe = try wick.jit(mmDeq).compile(allocator, io, platform, .{ sa, sb, ss }, .{});
        defer exe.deinit();
        var prng: std.Random.DefaultPrng = .init(9);
        const rnd = prng.random();
        const ak: usize = @intCast(K);
        const bk: usize = @intCast(K * N);
        const nk: usize = @intCast(N);
        const ad = try allocator.alloc(f16, ak);
        defer allocator.free(ad);
        for (ad) |*v| v.* = @floatCast(rnd.float(f32) - 0.5);
        const bd = try allocator.alloc(i8, bk);
        defer allocator.free(bd);
        for (bd) |*v| v.* = rnd.int(i8);
        const sd = try allocator.alloc(f16, nk);
        defer allocator.free(sd);
        for (sd) |*v| v.* = @floatCast(rnd.float(f32) * 0.01);
        var ab = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(sa.shape(), std.mem.sliceAsBytes(ad)));
        defer ab.deinit();
        var bb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(sb.shape(), std.mem.sliceAsBytes(bd)));
        defer bb.deinit();
        var sb2 = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ss.shape(), std.mem.sliceAsBytes(sd)));
        defer sb2.deinit();
        {
            var w = try exe.eval(allocator, io, .{ ab, bb, sb2 });
            w.deinit();
        }
        const t0: std.Io.Timestamp = .now(io, .awake);
        for (0..ITERS) |_| {
            var out = try exe.eval(allocator, io, .{ ab, bb, sb2 });
            defer out.deinit();
            const sl = try out.toSliceAlloc(allocator, io);
            defer sl.free(allocator);
            std.mem.doNotOptimizeAway(sl.data()[0]);
        }
        const ms = elapsedMs(t0, io) / ITERS;
        log.info("D i8 dequant(convert+mul)+f16 dot: {d:.3} ms/gemv, {d:.1} GB/s effective", .{ ms, i8_bytes / (ms / 1000) / 1e9 });
    }
    try bench3(mmGrouped, allocator, io, platform, "E group-32 bmm-decomp");
    try bench3(mmGroupRI, allocator, io, platform, "F group-32 repeatInterleave");
    log.info("OK", .{});
    std.process.exit(0);
}
