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
    for (0..40) |l| {
        const gn = try std.fmt.allocPrint(alloc, "blk.{d}.ffn_gate_exps.weight", .{l});
        defer alloc.free(gn);
        const un = try std.fmt.allocPrint(alloc, "blk.{d}.ffn_up_exps.weight", .{l});
        defer alloc.free(un);
        const g = file.get(gn) orelse continue;
        const u = file.get(un) orelse continue;
        if (g.dtype == .q4_K and u.dtype == .q4_K) {
            ig = g; iu = u; found = true;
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
    log.info("REAL-WEIGHT AFFINE MoE GATE_UP THROUGH WICK: PASS", .{});
}
