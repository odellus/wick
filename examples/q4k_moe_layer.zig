//! 11.5 integration: real-weight affine-int4 MoE gate_up through Wick.
//! Loads blk.0 gate/up experts (Q4_K), packs to affine-int4 (gguf.q4kAffine +
//! concat along I -> [E,2I,H]), runs wick.affine.batched via wick.jit, compares
//! to the f16 bmm path (parity) and times both. Verifies the custom kernel is
//! consumed by Wick on real weights at the grouped-MoE gate_up shape.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const gguf = wick.gguf;
const Tensor = wick.Tensor;

pub const std_options: std.Options = .{ .log_level = .info };
const log = std.log.scoped(.q4k_moe_layer);

const SHARD = "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
const E: i64 = 256;
const I: i64 = 512;
const H: i64 = 2048;
const CAP: i64 = 32;
const N: i64 = 2 * I;

fn aff(x: Tensor, q: Tensor, sc: Tensor, mn: Tensor) Tensor {
    return wick.affine.batched(CAP, N, H, E, x, q, sc, mn);
}
fn f16mm(x: Tensor, w: Tensor) Tensor {
    return x.bmm(w);
}

/// Full MoE expert block: gate_up -> silu*mul -> down. gate_up via affine.
fn blockAff(x: Tensor, q: Tensor, sc: Tensor, mn: Tensor, down: Tensor) Tensor {
    const gu = wick.affine.batched(CAP, N, H, E, x, q, sc, mn); // [E,CAP,2I]
    const act = gu.slice1d(2, 0, I).silu().mul(gu.slice1d(2, I, I)); // [E,CAP,I]
    return act.bmm(down); // [E,CAP,H]
}
fn relRms(a: []const f16, b: []const f16) struct { rms: f32, max_abs: f32 } {
    var max_abs: f32 = 0; var se: f64 = 0; var sr: f64 = 0;
    for (a, b) |av, bv| {
        const a32: f32 = @floatCast(av);
        const b32: f32 = @floatCast(bv);
        const d = @abs(a32 - b32);
        max_abs = @max(max_abs, d);
        const df: f64 = d; se += df * df;
        const rf: f64 = b32; sr += rf * rf;
    }
    return .{ .rms = @floatCast(@sqrt(se / sr)), .max_abs = max_abs };
}
/// Same block, gate_up via f16 bmm (reference).
fn blockF16(x: Tensor, w: Tensor, down: Tensor) Tensor {
    const gu = x.bmm(w); // [E,CAP,2I]
    const act = gu.slice1d(2, 0, I).silu().mul(gu.slice1d(2, I, I));
    return act.bmm(down);
}

pub fn main(init: std.process.Init) !void {
    _ = &zml.bazel.runfiles;
    const alloc = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(alloc, io, .{});
    defer platform.deinit(alloc, io);
    if (platform.target != .rocm) return error.NotRocm;
    var file = try gguf.File.open(alloc, io, SHARD);
    defer file.close(io);
    var ig: gguf.Info = undefined;
    var iu: gguf.Info = undefined;
    var found = false;
    var blayer: usize = 0;
    for (0..40) |l| {
        const gn = try std.fmt.allocPrint(alloc, "blk.{d}.ffn_gate_exps.weight", .{l});
        defer alloc.free(gn);
        const un = try std.fmt.allocPrint(alloc, "blk.{d}.ffn_up_exps.weight", .{l});
        defer alloc.free(un);
        const g = file.get(gn) orelse continue;
        const u = file.get(un) orelse continue;
        if (g.dtype == .q4_K and u.dtype == .q4_K) {
            ig = g; iu = u; found = true; blayer = l;
            log.info("using blk.{d} gate/up experts (Q4_K)", .{l});
            break;
        }
    }
    if (!found) return error.NoQ4KExpert;
    const n: usize = @intCast(E * I * H);
    std.debug.assert(ig.count() == n and iu.count() == n);
    const rg = try alloc.alloc(u8, ig.byteSize());
    defer alloc.free(rg);
    try file.readRaw(io, ig, rg);
    const ru = try alloc.alloc(u8, iu.byteSize());
    defer alloc.free(ru);
    try file.readRaw(io, iu, ru);
    // Pack each [E,I,H] -> affine, then concat along I -> [E,2I,H].
    const qg = try alloc.alloc(u8, n / 2); defer alloc.free(qg);
    const qu = try alloc.alloc(u8, n / 2); defer alloc.free(qu);
    const sg = try alloc.alloc(f16, n / 32); defer alloc.free(sg);
    const su = try alloc.alloc(f16, n / 32); defer alloc.free(su);
    const mg = try alloc.alloc(f16, n / 32); defer alloc.free(mg);
    const mu = try alloc.alloc(f16, n / 32); defer alloc.free(mu);
    gguf.q4kAffine(rg, qg, sg, mg);
    gguf.q4kAffine(ru, qu, su, mu);
    const qp = try alloc.alloc(u8, E * N * H / 2); defer alloc.free(qp);
    const sp = try alloc.alloc(f16, E * N * H / 32); defer alloc.free(sp);
    const mp = try alloc.alloc(f16, E * N * H / 32); defer alloc.free(mp);
    const qb: usize = @intCast(I * H / 2);
    const sb: usize = @intCast(I * H / 32);
    for (0..E) |e| {
        @memcpy(qp[e * 2 * qb ..][0..qb], qg[e * qb ..][0..qb]);
        @memcpy(qp[e * 2 * qb + qb ..][0..qb], qu[e * qb ..][0..qb]);
        @memcpy(sp[e * 2 * sb ..][0..sb], sg[e * sb ..][0..sb]);
        @memcpy(sp[e * 2 * sb + sb ..][0..sb], su[e * sb ..][0..sb]);
        @memcpy(mp[e * 2 * sb ..][0..sb], mg[e * sb ..][0..sb]);
        @memcpy(mp[e * 2 * sb + sb ..][0..sb], mu[e * sb ..][0..sb]);
    }
    // f16 reference weight [E,H,2I] (Wick bmm layout) via dequant + transpose.
    const dg = try alloc.alloc(f32, n); defer alloc.free(dg);
    const du = try alloc.alloc(f32, n); defer alloc.free(du);
    gguf.dequant(ig, rg, dg);
    gguf.dequant(iu, ru, du);
    const wt = try alloc.alloc(f16, E * H * N); defer alloc.free(wt);
    for (0..E) |e| for (0..H) |h| {
        for (0..I) |i| {
            wt[(e * H + h) * N + i] = @floatCast(dg[(e * I + i) * H + h]);
            wt[(e * H + h) * N + I + i] = @floatCast(du[(e * I + i) * H + h]);
        }
    };
    // Down experts: GGUF [E,H,I] -> f16 [E,I,H] (Wick bmm layout).
    const dn = try std.fmt.allocPrint(alloc, "blk.{d}.ffn_down_exps.weight", .{blayer});
    defer alloc.free(dn);
    const idn = file.get(dn) orelse return error.NoDownExpert;
    std.debug.assert(idn.count() == n);
    const rd = try alloc.alloc(u8, idn.byteSize()); defer alloc.free(rd);
    try file.readRaw(io, idn, rd);
    const dd = try alloc.alloc(f32, n); defer alloc.free(dd);
    gguf.dequant(idn, rd, dd);
    const dt = try alloc.alloc(f16, n); defer alloc.free(dt);
    for (0..E) |e| for (0..H) |h| for (0..I) |i| {
        dt[(e * I + i) * H + h] = @floatCast(dd[(e * H + h) * I + i]);
    };
    log.info("down experts blk.{d} dtype={s}", .{ blayer, @tagName(idn.dtype) });
    // Activations x[E,CAP,H] f16.
    var prng: std.Random.DefaultPrng = .init(7);
    const rnd = prng.random();
    const x = try alloc.alloc(f16, E * CAP * H); defer alloc.free(x);
    for (x) |*v| v.* = @floatCast(rnd.float(f32) - 0.5);
    const xs: zml.Tensor = .init(.{ E, CAP, H }, .f16);
    const qs: zml.Tensor = .init(.{ E, N, H / 2 }, .i8);
    const ss: zml.Tensor = .init(.{ E, N, H / 32 }, .f16);
    const ms: zml.Tensor = .init(.{ E, N, H / 32 }, .f16);
    const ws: zml.Tensor = .init(.{ E, H, N }, .f16);
    var xb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(xs.shape(), std.mem.sliceAsBytes(x))); defer xb.deinit();
    var qbuf = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(qs.shape(), std.mem.sliceAsBytes(qp))); defer qbuf.deinit();
    var sbuf = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ss.shape(), std.mem.sliceAsBytes(sp))); defer sbuf.deinit();
    var mbuf = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ms.shape(), std.mem.sliceAsBytes(mp))); defer mbuf.deinit();
    var wbuf = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ws.shape(), std.mem.sliceAsBytes(wt))); defer wbuf.deinit();
    const ds: zml.Tensor = .init(.{ E, I, H }, .f16);
    var downb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ds.shape(), std.mem.sliceAsBytes(dt))); defer downb.deinit();
    log.info("compiling affine + f16 exes...", .{});
    var aexe = try wick.jit(aff).compile(alloc, io, platform, .{ xs, qs, ss, ms }, .{}); defer aexe.deinit();
    var fexe = try wick.jit(f16mm).compile(alloc, io, platform, .{ xs, ws }, .{}); defer fexe.deinit();
    var arun = try aexe.runner(alloc); defer arun.deinit(alloc);
    var frun = try fexe.runner(alloc); defer frun.deinit(alloc);
    var ayb: zml.Buffer = undefined;
    var fyb: zml.Buffer = undefined;
    arun.run(io, .{ xb, qbuf, sbuf, mbuf }, .{&ayb}, .{ .wait = true }); defer ayb.deinit();
    frun.run(io, .{ xb, wbuf }, .{&fyb}, .{ .wait = true }); defer fyb.deinit();
    const ays = try ayb.toSliceAlloc(alloc, io); defer ays.free(alloc);
    const fys = try fyb.toSliceAlloc(alloc, io); defer fys.free(alloc);
    const ai = ays.constItems(f16);
    const fi = fys.constItems(f16);
    var max_abs: f32 = 0; var se: f64 = 0; var sr: f64 = 0;
    for (ai, fi) |av, fv| {
        const a32: f32 = @floatCast(av);
        const f32v: f32 = @floatCast(fv);
        const d = @abs(a32 - f32v);
        max_abs = @max(max_abs, d);
        const df: f64 = d; se += df * df;
        const rf: f64 = f32v; sr += rf * rf;
    }
    const rms = @sqrt(se / sr);
    log.info("parity affine vs f16: max_abs={d:.5} rel_RMS={d:.6}", .{ max_abs, rms });
    if (rms >= 0.01) return error.ParityFail;
    const ITERS: usize = 50;
    for (0..10) |_| arun.run(io, .{ xb, qbuf, sbuf, mbuf }, .{&ayb}, .{ .wait = true });
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| arun.run(io, .{ xb, qbuf, sbuf, mbuf }, .{&ayb}, .{ .wait = true });
    const aff_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    for (0..10) |_| frun.run(io, .{ xb, wbuf }, .{&fyb}, .{ .wait = true });
    const t1 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| frun.run(io, .{ xb, wbuf }, .{&fyb}, .{ .wait = true });
    const f_ms = @as(f64, @floatFromInt(t1.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    log.info("gate_up 1-layer (E256 cap32): affine {d:.3} ms | f16 {d:.3} ms | speedup {d:.2}x", .{ aff_ms, f_ms, f_ms / aff_ms });
    // Full expert block: gate_up -> silu*mul -> down, affine vs f16.
    var baexe = try wick.jit(blockAff).compile(alloc, io, platform, .{ xs, qs, ss, ms, ds }, .{}); defer baexe.deinit();
    var bfexe = try wick.jit(blockF16).compile(alloc, io, platform, .{ xs, ws, ds }, .{}); defer bfexe.deinit();
    var barun = try baexe.runner(alloc); defer barun.deinit(alloc);
    var bfrun = try bfexe.runner(alloc); defer bfrun.deinit(alloc);
    var bayb: zml.Buffer = undefined;
    var bfyb: zml.Buffer = undefined;
    barun.run(io, .{ xb, qbuf, sbuf, mbuf, downb }, .{&bayb}, .{ .wait = true }); defer bayb.deinit();
    bfrun.run(io, .{ xb, wbuf, downb }, .{&bfyb}, .{ .wait = true }); defer bfyb.deinit();
    const bays = try bayb.toSliceAlloc(alloc, io); defer bays.free(alloc);
    const bfys = try bfyb.toSliceAlloc(alloc, io); defer bfys.free(alloc);
    const bc = relRms(bays.constItems(f16), bfys.constItems(f16));
    log.info("full-block parity affine vs f16: max_abs={d:.5} rel_RMS={d:.6}", .{ bc.max_abs, bc.rms });
    if (bc.rms >= 0.01) return error.BlockParityFail;
    for (0..10) |_| barun.run(io, .{ xb, qbuf, sbuf, mbuf, downb }, .{&bayb}, .{ .wait = true });
    const t2 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| barun.run(io, .{ xb, qbuf, sbuf, mbuf, downb }, .{&bayb}, .{ .wait = true });
    const baff_ms = @as(f64, @floatFromInt(t2.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    for (0..10) |_| bfrun.run(io, .{ xb, wbuf, downb }, .{&bfyb}, .{ .wait = true });
    const t3 = std.Io.Timestamp.now(io, .awake);
    for (0..ITERS) |_| bfrun.run(io, .{ xb, wbuf, downb }, .{&bfyb}, .{ .wait = true });
    const bf16_ms = @as(f64, @floatFromInt(t3.untilNow(io, .awake).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(ITERS));
    log.info("full expert block (E256 cap32): affine {d:.3} ms | f16 {d:.3} ms | speedup {d:.2}x", .{ baff_ms, bf16_ms, bf16_ms / baff_ms });
    log.info("REAL-WEIGHT AFFINE MoE FULL EXPERT BLOCK THROUGH WICK: PASS (tolerance gate rel_RMS<0.01)", .{});
}
