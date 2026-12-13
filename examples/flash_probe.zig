//! Sprint 12.4: flash attention parity + speed vs the XLA materialized path
//! (repeatInterleave KV + full S=QK^T + softmax) on QSA shapes.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = zml.Tensor;
const WT = wick.Tensor;

pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.flash_probe);

const B = 1;
const heads = 16;
const kv = 2;
const hd = 256;

fn bmm4(a: WT, b: WT) WT {
    const lead = a.dim(0) * a.dim(1);
    const m = a.dim(2);
    const k = a.dim(3);
    const n = b.dim(3);
    return a.reshape(.{ lead, m, k }).bmm(b.reshape(.{ lead, k, n })).reshape(.{ a.dim(0), a.dim(1), m, n });
}

fn runCase(alloc: std.mem.Allocator, io: std.Io, comptime N: i64, comptime L: i64, posval: i32) !void {
    const Fns = struct {
        fn flash(q: Tensor, k: Tensor, v: Tensor, pos: Tensor) Tensor {
            return wick.flash.attn(hd, B, heads, kv, N, L, WT.fromZml(q), WT.fromZml(k), WT.fromZml(v), WT.fromZml(pos)).z;
        }
        fn ref(q: Tensor, k: Tensor, v: Tensor, pos: Tensor) Tensor {
            const qw = WT.fromZml(q).convert(.f32);
            const kw = WT.fromZml(k).convert(.f32).repeatInterleave(1, 8);
            const vw = WT.fromZml(v).convert(.f32).repeatInterleave(1, 8);
            const att = bmm4(qw, kw.transpose(.{ 0, 1, 3, 2 })).scale(1.0 / 16.0);
            const tpos = WT.iota(.init(.{N}, .i32), 0).reshape(.{ 1, 1, N, 1 }).add(WT.fromZml(pos).reshape(.{ 1, 1, 1, 1 }));
            const jpos = WT.iota(.init(.{L}, .i32), 0).reshape(.{ 1, 1, 1, L });
            const allowed = jpos.cmp(tpos, .LE).broadcastTo(.init(.{ B, 1, N, L }, .bool));
            const zero_f = WT.scalar(0, .f32).broadcastTo(.init(.{ B, 1, N, L }, .f32));
            const neginf = WT.scalar(-1e9, .f32).broadcastTo(.init(.{ B, 1, N, L }, .f32));
            const mask = WT.select(allowed, zero_f, neginf);
            const p = att.add(mask).softmax(3);
            return bmm4(p, vw).transpose(.{ 0, 2, 1, 3 }).reshape(.{ B, N, heads * hd }).z;
        }
    };
    const platform = try zml.Platform.auto(alloc, io, .{});
    defer platform.deinit(alloc, io);
    if (platform.target != .rocm) return error.NotRocm;
    var prng: std.Random.DefaultPrng = .init(7);
    const rnd = prng.random();
    const qh = try alloc.alloc(f16, @intCast(B * heads * N * hd));
    defer alloc.free(qh);
    const kh = try alloc.alloc(f16, @intCast(B * kv * L * hd));
    defer alloc.free(kh);
    const vh = try alloc.alloc(f16, @intCast(B * kv * L * hd));
    defer alloc.free(vh);
    for (qh) |*x| x.* = @floatCast((rnd.float(f32) - 0.5) * 0.6);
    for (kh) |*x| x.* = @floatCast((rnd.float(f32) - 0.5) * 0.6);
    for (vh) |*x| x.* = @floatCast((rnd.float(f32) - 0.5) * 0.6);
    const ph = [_]i32{posval};
    const qs: Tensor = .init(.{ B, heads, N, hd }, .f16);
    const ks: Tensor = .init(.{ B, kv, L, hd }, .f16);
    const vs: Tensor = .init(.{ B, kv, L, hd }, .f16);
    const ps: Tensor = .init(.{1}, .i32);
    var exe_f = try platform.compileFn(alloc, io, Fns.flash, .{ qs, ks, vs, ps }, .{});
    defer exe_f.deinit();
    var exe_r = try platform.compileFn(alloc, io, Fns.ref, .{ qs, ks, vs, ps }, .{});
    defer exe_r.deinit();
    var qb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(qs.shape(), std.mem.sliceAsBytes(qh)));
    defer qb.deinit();
    var kb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ks.shape(), std.mem.sliceAsBytes(kh)));
    defer kb.deinit();
    var vb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(vs.shape(), std.mem.sliceAsBytes(vh)));
    defer vb.deinit();
    var pb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ps.shape(), std.mem.sliceAsBytes(&ph)));
    defer pb.deinit();
    var rf = try exe_f.runner(alloc);
    defer rf.deinit(alloc);
    var rr = try exe_r.runner(alloc);
    defer rr.deinit(alloc);
    var yf: zml.Buffer = undefined;
    var yr: zml.Buffer = undefined;
    rf.run(io, .{ qb, kb, vb, pb }, .{&yf}, .{ .wait = true });
    rr.run(io, .{ qb, kb, vb, pb }, .{&yr}, .{ .wait = true });
    const sf = try yf.toSliceAlloc(alloc, io);
    defer sf.free(alloc);
    const sr = try yr.toSliceAlloc(alloc, io);
    defer sr.free(alloc);
    const fi = sf.constItems(f32);
    const ri = sr.constItems(f32);
    var se: f64 = 0;
    var sref: f64 = 0;
    var maxd: f64 = 0;
    for (0..@intCast(B * N * heads * hd)) |i| {
        const d: f64 = fi[i] - ri[i];
        se += d * d;
        sref += @as(f64, ri[i]) * ri[i];
        maxd = @max(maxd, @abs(d));
    }
    const rel = @sqrt(se / @max(sref, 1e-30));
    // warm timing
    for (0..10) |_| rf.run(io, .{ qb, kb, vb, pb }, .{&yf}, .{ .wait = true });
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..20) |_| rf.run(io, .{ qb, kb, vb, pb }, .{&yf}, .{ .wait = true });
    const ms_f = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6 / 20.0;
    for (0..10) |_| rr.run(io, .{ qb, kb, vb, pb }, .{&yr}, .{ .wait = true });
    const t1 = std.Io.Timestamp.now(io, .awake);
    for (0..20) |_| rr.run(io, .{ qb, kb, vb, pb }, .{&yr}, .{ .wait = true });
    const ms_r = @as(f64, @floatFromInt(t1.untilNow(io, .awake).toNanoseconds())) / 1e6 / 20.0;
    log.info("N={d} L={d} pos={d}: flash {d:.3}ms vs XLA {d:.3}ms = {d:.2}x | rel_RMS {d:.6} max|d| {d:.6}", .{ N, L, posval, ms_f, ms_r, ms_r / ms_f, rel, maxd });
    if (rel > 5e-3) {
        log.err("PARITY FAIL N={d}", .{N});
        return error.ParityFail;
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const io = init.io;
    try runCase(alloc, io, 1, 512, 300);
    try runCase(alloc, io, 2, 512, 300);
    try runCase(alloc, io, 32, 512, 200);
    try runCase(alloc, io, 256, 512, 256);
    try runCase(alloc, io, 16, 272, 100);
    log.info("FLASH ATTENTION PROBE: PASS", .{});
}
