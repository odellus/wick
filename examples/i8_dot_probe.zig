//! Diagnostic: raw i8 dot throughput in the tiled batched structure (no dequant,
//! no per-group correction). Isolates whether i8 WMMA is fast on gfx1151.
//! y[E,M,N] = x_i8[E,M,K] @ w_i8[E,K,N], single i32 acc, BK=128 tiles.
const std = @import("std");
const zml = @import("zml");
const tri = zml.kernel.triton;
const Tensor = zml.Tensor;
pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.i8_dot);
const E: i64 = 256; const M: i64 = 16; const N: i64 = 1024; const K: i64 = 2048;

pub const I8Dot = struct {
    pub const Cfg = struct { BM: i32 = 16, BN: i32 = 64, BK: i32 = 128, M: i32 = M, N: i32 = N, K: i32 = K, E: i32 = E };
    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "i8_dot", .inputs = &.{ "x_ptr", "w_ptr" }, .outputs = &.{"y"}, .run = run,
    });
    fn run(b: *tri.Builder, cfg: Cfg) tri.FinishError!void {
        const a = try b.declareArgs(.{ .x_ptr = .{ .ptr = .i8 }, .w_ptr = .{ .ptr = .i8 }, .y_ptr = .{ .ptr = .f32 } });
        const BM = cfg.BM; const BN = cfg.BN; const BK = cfg.BK;
        const MM = cfg.M; const NN = cfg.N; const KK = cfg.K;
        const pid_m = b.programId(.x); const pid_n = b.programId(.y); const pid_e = b.programId(.z);
        const xbase = a.x_ptr.addPtr(pid_e.mul(MM * KK));
        const wbase = a.w_ptr.addPtr(pid_e.mul(KK * NN));
        const ybase = a.y_ptr.addPtr(pid_e.mul(MM * NN));
        const offs_m = pid_m.mul(BM).add(b.arange(0, BM, .i32));
        const mask_m = offs_m.lt(cfg.M);
        const xmask = b.broadcastTo(b.expandDims(mask_m, 1), &.{ BM, BK });
        const ymask = b.broadcastTo(b.expandDims(mask_m, 1), &.{ BM, BN });
        const offs_n = pid_n.mul(BN).add(b.arange(0, BN, .i32));
        const offs_k = b.arange(0, BK, .i32);
        const am = b.broadcastTo(b.expandDims(offs_m, 1).mul(KK), &.{ BM, BK });
        const ak = b.broadcastTo(b.expandDims(offs_k, 0), &.{ BM, BK });
        const a_ptrs0 = xbase.addPtr(am.add(ak));
        // w stored [E,K,N]
        const wk = b.broadcastTo(b.expandDims(offs_k, 1).mul(NN), &.{ BK, BN });
        const wn = b.broadcastTo(b.expandDims(offs_n, 0), &.{ BK, BN });
        const b_ptrs0 = wbase.addPtr(wk.add(wn));
        const acc0 = b.zeros(&.{ BM, BN }, .i32);
        var loop = b.openFor(0, @divExact(KK, BK), 1, .{ a_ptrs0, b_ptrs0, acc0 });
        {
            const ap = loop.carried[0]; const bp = loop.carried[1]; const ac = loop.carried[2];
            const av = b.loadOpts(ap, .{ .mask = xmask, .other = b.zeros(&.{ BM, BK }, .i8) });
            const bv = b.load(bp);
            const nac = b.dot(av, bv, ac);
            loop.yield(.{ ap.addPtr(b.splat(BK, &.{ BM, BK })), bp.addPtr(b.splat(BK * NN, &.{ BK, BN })), nac });
        }
        const accf = loop.results[2];
        const ym = b.broadcastTo(b.expandDims(offs_m, 1).mul(NN), &.{ BM, BN });
        const yn = b.broadcastTo(b.expandDims(offs_n, 0), &.{ BM, BN });
        b.storeOpts(ybase.addPtr(ym.add(yn)), accf.to(.f32), .{ .mask = ymask });
    }
};
fn forward(x: Tensor, w: Tensor) Tensor {
    return I8Dot.Kernel.call(
        .{ .x_ptr = x, .w_ptr = w }, .{ .y = .init(.{ E, M, N }, .f32) },
        .{ .cfg = .{}, .grid = .{ @divExact(M, 16), @divExact(N, 64), E }, .num_warps = 4, .num_stages = 3 },
    ).y;
}
fn mm(a: Tensor, w: Tensor) Tensor { return a.dotGeneral(w, &.{.{ 2, 1 }}, &.{.{ 0, 0 }}); }

pub fn main(init: std.process.Init) !void {
    _ = &zml.bazel.runfiles;
    const allocator = init.gpa; const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    if (platform.target != .rocm) return error.NotRocm;
    var prng: std.Random.DefaultPrng = .init(7); const rnd = prng.random();
    const x = try allocator.alloc(i8, E * M * K); defer allocator.free(x);
    for (x) |*v| v.* = @intFromFloat(@round((rnd.float(f32) - 0.5) * 200));
    const w = try allocator.alloc(i8, E * K * N); defer allocator.free(w);
    for (w) |*v| v.* = @intFromFloat(@round((rnd.float(f32) - 0.5) * 200));
    // reference expert0
    const ref = try allocator.alloc(f32, M * N); defer allocator.free(ref);
    for (0..M) |i| for (0..N) |n| {
        var acc: f32 = 0;
        for (0..K) |k| acc += @as(f32, @floatFromInt(x[i * K + k])) * @as(f32, @floatFromInt(w[k * N + n]));
        ref[i * N + n] = acc;
    };
    const xs: Tensor = .init(.{ E, M, K }, .i8);
    const ws: Tensor = .init(.{ E, K, N }, .i8);
    var exe = try platform.compileFn(allocator, io, forward, .{ xs, ws }, .{}); defer exe.deinit();
    var xb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xs.shape(), std.mem.sliceAsBytes(x))); defer xb.deinit();
    var wb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ws.shape(), std.mem.sliceAsBytes(w))); defer wb.deinit();
    var runner = try exe.runner(allocator); defer runner.deinit(allocator);
    var yb: zml.Buffer = undefined;
    runner.run(io, .{ xb, wb }, .{&yb}, .{ .wait = true });
    const ys = try yb.toSliceAlloc(allocator, io); defer ys.free(allocator);
    var max_abs: f32 = 0; var close: usize = 0;
    const yi = ys.constItems(f32);
    for (0..M * N) |i| {
        const d = @abs(yi[i] - ref[i]); max_abs = @max(max_abs, d);
        if (d <= 0.02 * @abs(ref[i]) + 1) close += 1;
    }
    const frac = @as(f64, @floatFromInt(close)) / @as(f64, @floatFromInt(M * N));
    log.info("i8 dot (expert0): max_abs={d:.3} close_frac={d:.4}", .{ max_abs, frac });
    if (frac < 0.999) return error.DotMismatch;
    const ITERS: usize = 100;
    for (0..10) |_| runner.run(io, .{ xb, wb }, .{&yb}, .{ .wait = true });
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| runner.run(io, .{ xb, wb }, .{&yb}, .{ .wait = true });
    const i8_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    const i8_bytes: f64 = @as(f64, @floatFromInt(E * N * K)) * 1.0;
    log.info("i8 dot tiled: {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ i8_ms, i8_bytes / (i8_ms / 1e3) / 1e9 });
    yb.deinit();
    // f16 baseline same shape
    const xf = try allocator.alloc(f16, E * M * K); defer allocator.free(xf);
    for (xf, x) |*o, v| o.* = @floatCast(@as(f32, @floatFromInt(v)));
    const wf = try allocator.alloc(f16, E * K * N); defer allocator.free(wf);
    for (wf, w) |*o, v| o.* = @floatCast(@as(f32, @floatFromInt(v)));
    const xfs: Tensor = .init(.{ E, M, K }, .f16); const wfs: Tensor = .init(.{ E, K, N }, .f16);
    var mexe = try platform.compileFn(allocator, io, mm, .{ xfs, wfs }, .{}); defer mexe.deinit();
    var xfb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xfs.shape(), std.mem.sliceAsBytes(xf))); defer xfb.deinit();
    var wfb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(wfs.shape(), std.mem.sliceAsBytes(wf))); defer wfb.deinit();
    var mrunner = try mexe.runner(allocator); defer mrunner.deinit(allocator);
    var ym: zml.Buffer = undefined;
    for (0..10) |_| mrunner.run(io, .{ xfb, wfb }, .{&ym}, .{ .wait = true });
    const t1 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| mrunner.run(io, .{ xfb, wfb }, .{&ym}, .{ .wait = true });
    const mm_ms = @as(f64, @floatFromInt(t1.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    const mm_bytes: f64 = @as(f64, @floatFromInt(E * N * K)) * 2.0;
    log.info("f16 bmm (XLA): {d:.4} ms/iter  weight-read {d:.1} GB/s", .{ mm_ms, mm_bytes / (mm_ms / 1e3) / 1e9 });
    log.info("i8 dot vs f16 bmm (time): {d:.2}x", .{mm_ms / i8_ms});
    log.info("I8 DOT DIAGNOSTIC: PASS", .{});
}
