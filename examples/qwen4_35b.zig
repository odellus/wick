//! Real Qwen4-35B-A3B inference on Wick/ZML: load unsloth UD-Q4_K_M GGUF
//! weights (dequantized to f16, ~66GB resident), run prefill + O(1) decode on
//! the ROCm box. Correctness gate: "The capital of France is" -> " Paris".
//!
//! Weights are exe ARGUMENT buffers (not MLIR constants); the traced forward
//! converts f16 -> f32 at use (q4.convertWeights) so compute stays f32.
//! Dequant parity vs gguf-py is bit-exact (bench/gguf_parity.py, gguf_check).
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = wick.Tensor;
const q4 = wick.models.qwen4;
const gguf = wick.gguf;

const log = std.log.scoped(.qwen4_35b);

const SHARD = "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
const SHARD2 = "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf";

// "The capital of France is" (gpt2 byte-level ids); greedy next = " Paris"(11751).
const PROMPT = [_]i32{ 760, 6511, 314, 9338, 369 };
const PARIS: i32 = 11751;
const MAXLEN = 64;
const GEN = 4;
// Decode runs per-layer step executables (the whole-model stepFn graph exceeds
// compile workspace headroom at 35B), threading LayerState + PLE conv state.
const RUN_DECODE = true;

const BState = zml.meta.MapType(Tensor, zml.Buffer).map(q4.DecodeState);
const BLayer = zml.meta.MapType(Tensor, zml.Buffer).map(q4.LayerState);
const BLinear = zml.meta.MapType(Tensor, zml.Buffer).map(q4.LinearState);
const BFull = zml.meta.MapType(Tensor, zml.Buffer).map(q4.FullState);
const BPle = zml.meta.MapType(Tensor, zml.Buffer).map(q4.Ple.State);

/// Device->host->device copy to a fresh buffer (runner output handles are
/// reused across calls; threading them back as input aliases). Unified memory
/// makes this a cheap memcpy.
fn copyBuf(alloc: std.mem.Allocator, io: std.Io, plat: *const zml.Platform, buf: zml.Buffer) !zml.Buffer {
    const s = try buf.toSliceAlloc(alloc, io);
    defer s.free(alloc);
    return zml.Buffer.fromSlice(io, plat, s);
}

fn deinitLinear(s: *BLinear) void {
    s.S.deinit();
    s.conv.deinit();
}
fn deinitFull(s: *BFull) void {
    s.K.deinit();
    s.V.deinit();
    s.kgr.deinit();
    s.psum.deinit();
}

fn convDim(c: q4.Config) i64 {
    return 2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim;
}
fn maxGroups(c: q4.Config) i64 {
    return @divTrunc(MAXLEN, c.indexer_compress_ratio) + 1;
}
fn shKV(c: q4.Config) zml.Shape {
    return .init(.{ 1, c.num_key_value_heads, MAXLEN, c.head_dim }, .f32);
}

fn stateSpec(c: q4.Config) q4.DecodeState {
    const layers = std.heap.page_allocator.alloc(q4.LayerState, c.num_layers) catch @panic("OOM");
    for (0..c.num_layers) |i| {
        layers[i] = if (c.isFullAttention(i)) .{ .full = .{
            .K = .init(shKV(c).dims(), .f32),
            .V = .init(shKV(c).dims(), .f32),
            .kgr = .init(.{ 1, maxGroups(c), c.indexer_head_dim }, .f32),
            .psum = .init(.{ 1, c.indexer_head_dim }, .f32),
        } } else .{ .linear = .{
            .S = .init(.{ 1, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim }, .f32),
            .conv = .init(.{ 1, c.linear_conv_kernel_dim - 1, convDim(c) }, .f32),
        } };
    }
    return .{ .layers = layers, .pos = .init(.{}, .i32) };
}

fn blankLayers(c: q4.Config) []BLayer {
    const layers = std.heap.page_allocator.alloc(BLayer, c.num_layers) catch @panic("OOM");
    for (0..c.num_layers) |i| {
        layers[i] = if (c.isFullAttention(i))
            .{ .full = .{ .K = undefined, .V = undefined, .kgr = undefined, .psum = undefined } }
        else
            .{ .linear = .{ .S = undefined, .conv = undefined } };
    }
    return layers;
}

fn zeroBuf(io: std.Io, plat: *const zml.Platform, sh: zml.Shape) !zml.Buffer {
    const bytes = std.heap.page_allocator.alloc(u8, sh.byteSize()) catch @panic("OOM");
    defer std.heap.page_allocator.free(bytes);
    @memset(bytes, 0);
    return zml.Buffer.fromSlice(io, plat, zml.Slice.init(sh, bytes));
}

fn zeroState(io: std.Io, plat: *const zml.Platform, c: q4.Config) !BState {
    const layers = std.heap.page_allocator.alloc(BLayer, c.num_layers) catch @panic("OOM");
    for (0..c.num_layers) |i| {
        layers[i] = if (c.isFullAttention(i)) .{ .full = .{
            .K = try zeroBuf(io, plat, shKV(c)),
            .V = try zeroBuf(io, plat, shKV(c)),
            .kgr = try zeroBuf(io, plat, .init(.{ 1, maxGroups(c), c.indexer_head_dim }, .f32)),
            .psum = try zeroBuf(io, plat, .init(.{ 1, c.indexer_head_dim }, .f32)),
        } } else .{ .linear = .{
            .S = try zeroBuf(io, plat, .init(.{ 1, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim }, .f32)),
            .conv = try zeroBuf(io, plat, .init(.{ 1, c.linear_conv_kernel_dim - 1, convDim(c) }, .f32)),
        } };
    }
    return .{ .layers = layers, .pos = try zml.Buffer.scalar(io, plat, @as(i32, 0), .i32) };
}

fn deinitState(st: *BState) void {
    for (st.layers) |*ls| switch (ls.*) {
        .linear => |*s| {
            s.S.deinit();
            s.conv.deinit();
        },
        .full => |*s| {
            s.K.deinit();
            s.V.deinit();
            s.kgr.deinit();
            s.psum.deinit();
        },
    };
    std.heap.page_allocator.free(st.layers);
    st.pos.deinit();
}

/// Prefill: weights (f16) converted to f32 at use.
fn fwd(m: q4.Model, ids: Tensor) Tensor {
    return m.forward(ids);
}

/// O(1) decode step with real weights as arguments.
fn stepFn(m: q4.Model, st: q4.DecodeState, ids: Tensor) struct { st: q4.DecodeState, logits: Tensor } {
    const r = m.step(st, ids);
    return .{ .st = r.st, .logits = r.logits };
}

fn argmaxSlice(bytes: []const u8) i32 {
    const v = std.mem.bytesAsSlice(f32, bytes);
    var best: usize = 0;
    for (v, 0..) |x, i| {
        if (x > v[best]) best = i;
    }
    return @intCast(best);
}

fn idsBuf(io: std.Io, plat: *const zml.Platform, tok: i32) !zml.Buffer {
    const d = [1]i32{tok};
    return zml.Buffer.fromSlice(io, plat, zml.Slice.init(.init(.{1}, .i32), std.mem.asBytes(&d)));
}

fn dbgSum(alloc: std.mem.Allocator, io: std.Io, buf: zml.Buffer, label: []const u8) void {
    const s = buf.toSliceAlloc(alloc, io) catch return;
    defer s.free(alloc);
    const v = std.mem.bytesAsSlice(f32, s.bytes);
    var sum: f64 = 0;
    for (v) |x| sum += x;
    log.info("DBG {s}: sum={d:.6} v0={d:.6} v1={d:.6} n={d}", .{ label, sum, v[0], v[1], v.len });
}

pub fn main(init: std.process.Init) !void {
    @setEvalBranchQuota(1_000_000);
    const alloc = init.gpa;
    const io = init.io;
    _ = &zml.bazel.runfiles;
    const platform = try zml.Platform.auto(alloc, io, .{});
    defer platform.deinit(alloc, io);
    log.info("platform target = {s}", .{@tagName(platform.target)});

    const cfg: q4.Config = .{};
    var file = try gguf.File.open(alloc, io, SHARD);
    defer file.close(io);
    var file2 = try gguf.File.open(alloc, io, SHARD2);
    defer file2.close(io);
    const files = [_]gguf.File{ file, file2 };

    const t_load: std.Io.Timestamp = .now(io, .awake);
    const loaded = try gguf.loadQwen4(alloc, io, &files, cfg);
    const load_ns = t_load.untilNow(io, .awake).toNanoseconds();
    log.info("loaded {d} params, {d:.2} GB f16 resident, in {d:.1} s", .{ loaded.total_params, @as(f64, @floatFromInt(loaded.total_bytes)) / 1e9, @as(f64, @floatFromInt(load_ns)) / 1e9 });

    // Upload weights once (reused across prefill + decode; no implicit donation).
    var cur: usize = 0;
    const wbufs = try gguf.uploadTree(q4.Model, alloc, loaded.spec, loaded.slices, &cur, io, platform);
    const has_ple = loaded.ple != null;
    var ple_wbufs: gguf.BufTree(q4.Ple) = undefined;
    if (loaded.ple) |ps| {
        ple_wbufs = try gguf.uploadTree(q4.Ple, alloc, ps, loaded.slices, &cur, io, platform);
    }
    alloc.free(loaded.slices);
    log.info("uploaded {d} weight buffers (host copies freed), PLE={}", .{ cur, has_ple });

    // ---- Prefill ----
    const T = PROMPT.len;
    const rot = cfg.rotaryDim();
    const hcH = cfg.hc_count * cfg.hidden_size;
    const ids_spec: zml.Tensor = .init(.{T}, .i32);
    const hyper_spec: zml.Tensor = .init(.{ 1, T, hcH }, .f32);
    const hyper_spec_q: zml.Tensor = .init(.{ 1, T, hcH }, .f32);
    const hyper_spec_h: zml.Tensor = .init(.{ 1, T, hcH }, .f32);
    const cos_spec: zml.Tensor = .init(.{ T, rot }, .f32);
    const sin_spec: zml.Tensor = .init(.{ T, rot }, .f32);
    const cos_spec_q: zml.Tensor = .init(.{ T, rot }, .f32);
    const sin_spec_q: zml.Tensor = .init(.{ T, rot }, .f32);
    const t_pf: std.Io.Timestamp = .now(io, .awake);

    // Per-layer executables: the whole-35B graph's compile workspace exceeds
    // device headroom, so compile embed / one GDN layer / one QSA layer / head
    // separately (small workspace each) and thread the hidden state through.
    var eexe = try wick.jit(q4.Model.EmbedF(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.embed), ids_spec }, .{});
    defer eexe.deinit();
    var erun = try eexe.runner(alloc);
    defer erun.deinit(alloc);
    var rexe = try wick.jit(q4.Model.RopeF(cfg, T).f).compile(alloc, io, platform, .{}, .{});
    defer rexe.deinit();
    var rrun = try rexe.runner(alloc);
    defer rrun.deinit(alloc);
    var gexe = try wick.jit(q4.Model.LayerFwd(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[0]), hyper_spec, cos_spec, sin_spec }, .{});
    defer gexe.deinit();
    var grun = try gexe.runner(alloc);
    defer grun.deinit(alloc);
    var qexe = try wick.jit(q4.Model.LayerFwd(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[3]), hyper_spec_q, cos_spec_q, sin_spec_q }, .{});
    defer qexe.deinit();
    var qrun = try qexe.runner(alloc);
    defer qrun.deinit(alloc);
    var hexe = try wick.jit(q4.Model.HeadF(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.final_mix), wick.lower(loaded.spec.lm_head), hyper_spec_h }, .{});
    defer hexe.deinit();
    var hrun = try hexe.runner(alloc);
    defer hrun.deinit(alloc);
    // PLE stage (applied to the residual before layer cfg.ple_layer). The
    // gathered n-gram embedding is computed on the host and fed as an input.
    const ple_emb_spec: zml.Tensor = .init(.{ 1, T, cfg.hidden_size }, .f16);
    const hyper_spec_p: zml.Tensor = .init(.{ 1, T, hcH }, .f32);
    var pleexe = try wick.jit(q4.Model.PleFwd(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.ple.?), ple_emb_spec, hyper_spec_p }, .{});
    defer pleexe.deinit();
    var plerun = try pleexe.runner(alloc);
    defer plerun.deinit(alloc);
    const ple_layer = loaded.ple_meta.?.layer;

    var ids_b = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(.init(.{T}, .i32), std.mem.sliceAsBytes(&PROMPT)));
    defer ids_b.deinit();
    var hyper_b: zml.Buffer = undefined;
    erun.run(io, .{ wbufs.embed, ids_b }, .{&hyper_b}, .{ .wait = true });
    dbgSum(alloc, io, hyper_b, "embed");
    var cos_b: zml.Buffer = undefined;
    var sin_b: zml.Buffer = undefined;
    rrun.run(io, .{}, .{ &cos_b, &sin_b }, .{ .wait = true });
    for (loaded.spec.layers, 0..) |_, i| {
        if (has_ple and i == ple_layer) {
            const emb_bytes = try gguf.pleEmbed(alloc, io, &files, loaded.ple_table.?, loaded.ple_meta.?, &PROMPT, 0, T);
            defer alloc.free(emb_bytes);
            var emb_b = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(.init(.{ 1, T, cfg.hidden_size }, .f16), emb_bytes));
            var ple_out: zml.Buffer = undefined;
            plerun.run(io, .{ ple_wbufs, emb_b, hyper_b }, .{&ple_out}, .{ .wait = true });
            emb_b.deinit();
            dbgSum(alloc, io, ple_out, "ple");
            const ps = try ple_out.toSliceAlloc(alloc, io);
            ple_out.deinit();
            hyper_b.deinit();
            hyper_b = try zml.Buffer.fromSlice(io, platform, ps);
            ps.free(alloc);
        }
        var out_hyper: zml.Buffer = undefined;
        if (cfg.isFullAttention(i)) {
            qrun.run(io, .{ wbufs.layers[i], hyper_b, cos_b, sin_b }, .{&out_hyper}, .{ .wait = true });
        } else {
            grun.run(io, .{ wbufs.layers[i], hyper_b, cos_b, sin_b }, .{&out_hyper}, .{ .wait = true });
        }
        if (i < 4) dbgSum(alloc, io, out_hyper, "layer");
        // The runner reuses its output buffer across calls; feeding it straight
        // back as the next input aliases input==output (nondeterministic). Copy
        // to a fresh buffer so each layer reads a stable, distinct input.
        const hs = try out_hyper.toSliceAlloc(alloc, io);
        out_hyper.deinit();
        hyper_b.deinit();
        hyper_b = try zml.Buffer.fromSlice(io, platform, hs);
        hs.free(alloc);
    }
    cos_b.deinit();
    sin_b.deinit();
    var logits_b: zml.Buffer = undefined;
    hrun.run(io, .{ wbufs.final_mix, wbufs.lm_head, hyper_b }, .{&logits_b}, .{ .wait = true });
    hyper_b.deinit();
    const pf_ns = t_pf.untilNow(io, .awake).toNanoseconds();
    const ls = try logits_b.toSliceAlloc(alloc, io);
    defer ls.free(alloc);
    const row_bytes = cfg.vocab_size * 4;
    const last_row = ls.bytes[(T - 1) * row_bytes ..][0..row_bytes];
    const next = argmaxSlice(last_row);
    {
        const v = std.mem.bytesAsSlice(f32, last_row);
        var picked: [10]usize = undefined;
        var np: usize = 0;
        while (np < 10) : (np += 1) {
            var bi: usize = 0;
            var bv: f32 = -std.math.inf(f32);
            for (v, 0..) |x, i| {
                var skip = false;
                for (picked[0..np]) |p| {
                    if (p == i) {
                        skip = true;
                        break;
                    }
                }
                if (!skip and x > bv) {
                    bv = x;
                    bi = i;
                }
            }
            picked[np] = bi;
            log.info("  top[{d}] tok={d} logit={d:.4}", .{ np, bi, bv });
        }
        var rank: usize = 0;
        const pv = v[@intCast(PARIS)];
        for (v) |x| {
            if (x > pv) rank += 1;
        }
        log.info("  Paris logit={d:.4} rank={d}", .{ pv, rank });
    }
    log.info("prefill {d} tokens in {d:.2} s; next token = {d} (expect Paris={d})", .{ T, @as(f64, @floatFromInt(pf_ns)) / 1e9, next, PARIS });
    logits_b.deinit();
    if (next != PARIS) {
        log.err("FAIL: expected Paris ({d}), got {d}", .{ PARIS, next });
        return error.WrongToken;
    }
    log.info("OK: 'The capital of France is' -> Paris (weights + forward correct)", .{});

    // ---- O(1) per-layer decode at full scale ----
    // The staged forward prefill above does not populate recurrent/KV state, so
    // the decode loop re-prefills the prompt one token at a time through the
    // step path (filling state), then generates. Shared per-layer executables
    // reuse their output buffers across calls, so hyper AND state are copied to
    // fresh buffers after every layer (otherwise layer i's state is clobbered by
    // layer i+1's call into the same executable).
    const st_spec = stateSpec(cfg);
    defer std.heap.page_allocator.free(st_spec.layers);
    const ple_hist = (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
    const ids1: zml.Tensor = .init(.{1}, .i32);
    const pos_ra: zml.Tensor = .init(.{}, .i32);
    const pos_q: zml.Tensor = .init(.{}, .i32);
    const hyper1_g: zml.Tensor = .init(.{ 1, 1, hcH }, .f32);
    const hyper1_q: zml.Tensor = .init(.{ 1, 1, hcH }, .f32);
    const hyper1_p: zml.Tensor = .init(.{ 1, 1, hcH }, .f32);
    const hyper1_h: zml.Tensor = .init(.{ 1, 1, hcH }, .f32);
    const cos1: zml.Tensor = .init(.{ 1, rot }, .f32);
    const sin1: zml.Tensor = .init(.{ 1, rot }, .f32);
    const ple_emb1: zml.Tensor = .init(.{ 1, 1, cfg.hidden_size }, .f16);
    const ple_st_spec: q4.Ple.State = .{ .conv = .init(.{ 1, ple_hist, hcH }, .f32) };

    var e1exe = try wick.jit(q4.Model.EmbedF(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.embed), ids1 }, .{});
    defer e1exe.deinit();
    var e1run = try e1exe.runner(alloc);
    defer e1run.deinit(alloc);
    var raexe = try wick.jit(q4.Model.RopeAtF(cfg).f).compile(alloc, io, platform, .{pos_ra}, .{});
    defer raexe.deinit();
    var rarun = try raexe.runner(alloc);
    defer rarun.deinit(alloc);
    var gsexe = try wick.jit(q4.Model.GdnStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[0]), hyper1_g, wick.lower(st_spec.layers[0].linear) }, .{});
    defer gsexe.deinit();
    var gsrun = try gsexe.runner(alloc);
    defer gsrun.deinit(alloc);
    var qsexe = try wick.jit(q4.Model.QsaStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[3]), hyper1_q, wick.lower(st_spec.layers[3].full), cos1, sin1, pos_q }, .{});
    defer qsexe.deinit();
    var qsrun = try qsexe.runner(alloc);
    defer qsrun.deinit(alloc);
    var h1exe = try wick.jit(q4.Model.HeadF(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.final_mix), wick.lower(loaded.spec.lm_head), hyper1_h }, .{});
    defer h1exe.deinit();
    var h1run = try h1exe.runner(alloc);
    defer h1run.deinit(alloc);
    var p1exe = try wick.jit(q4.Model.PleStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.ple.?), ple_emb1, hyper1_p, wick.lower(ple_st_spec) }, .{});
    defer p1exe.deinit();
    var p1run = try p1exe.runner(alloc);
    defer p1run.deinit(alloc);
    log.info("compiled per-layer decode executables", .{});

    var st = try zeroState(io, platform, cfg);
    defer deinitState(&st);
    var ple_conv_b = try zeroBuf(io, platform, .init(.{ 1, ple_hist, hcH }, .f32));
    defer ple_conv_b.deinit();
    const last_logits: []u8 = try alloc.alloc(u8, row_bytes);
    defer alloc.free(last_logits);
    var hist: std.ArrayList(i32) = .empty;
    defer hist.deinit(alloc);

    var gen_tokens: [GEN]i32 = undefined;
    var pos_val: i32 = 0;
    var t_gen: std.Io.Timestamp = .now(io, .awake);
    const total_steps = T + GEN;
    for (0..total_steps) |step_i| {
        const tok: i32 = if (step_i < T) PROMPT[step_i] else argmaxSlice(last_logits);
        if (step_i >= T) gen_tokens[step_i - T] = tok;
        if (step_i == T) t_gen = .now(io, .awake);
        try hist.append(alloc, tok);

        var ib = try idsBuf(io, platform, tok);
        var pos_b = try zml.Buffer.scalar(io, platform, pos_val, .i32);
        var dh: zml.Buffer = undefined;
        e1run.run(io, .{ wbufs.embed, ib }, .{&dh}, .{ .wait = true });
        var dcos: zml.Buffer = undefined;
        var dsin: zml.Buffer = undefined;
        rarun.run(io, .{pos_b}, .{ &dcos, &dsin }, .{ .wait = true });

        for (loaded.spec.layers, 0..) |_, i| {
            if (has_ple and i == ple_layer) {
                const emb_bytes = try gguf.pleEmbed(alloc, io, &files, loaded.ple_table.?, loaded.ple_meta.?, hist.items, step_i, step_i + 1);
                defer alloc.free(emb_bytes);
                var demb = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(.init(.{ 1, 1, cfg.hidden_size }, .f16), emb_bytes));
                var dple: zml.Buffer = undefined;
                var ple_st_out: BPle = undefined;
                p1run.run(io, .{ ple_wbufs, demb, dh, ple_conv_b }, .{ &dple, &ple_st_out }, .{ .wait = true });
                demb.deinit();
                const nh = try copyBuf(alloc, io, platform, dple);
                dple.deinit();
                dh.deinit();
                dh = nh;
                const nc = try copyBuf(alloc, io, platform, ple_st_out.conv);
                ple_st_out.conv.deinit();
                ple_conv_b.deinit();
                ple_conv_b = nc;
            }
            var dout: zml.Buffer = undefined;
            if (cfg.isFullAttention(i)) {
                var out_full: BFull = undefined;
                qsrun.run(io, .{ wbufs.layers[i], dh, st.layers[i].full, dcos, dsin, pos_b }, .{ &dout, &out_full }, .{ .wait = true });
                const nf: BFull = .{
                    .K = try copyBuf(alloc, io, platform, out_full.K),
                    .V = try copyBuf(alloc, io, platform, out_full.V),
                    .kgr = try copyBuf(alloc, io, platform, out_full.kgr),
                    .psum = try copyBuf(alloc, io, platform, out_full.psum),
                };
                deinitFull(&out_full);
                deinitFull(&st.layers[i].full);
                st.layers[i].full = nf;
            } else {
                var out_lin: BLinear = undefined;
                gsrun.run(io, .{ wbufs.layers[i], dh, st.layers[i].linear }, .{ &dout, &out_lin }, .{ .wait = true });
                const nl: BLinear = .{
                    .S = try copyBuf(alloc, io, platform, out_lin.S),
                    .conv = try copyBuf(alloc, io, platform, out_lin.conv),
                };
                deinitLinear(&out_lin);
                deinitLinear(&st.layers[i].linear);
                st.layers[i].linear = nl;
            }
            const nh = try copyBuf(alloc, io, platform, dout);
            dout.deinit();
            dh.deinit();
            dh = nh;
        }
        var dlog: zml.Buffer = undefined;
        h1run.run(io, .{ wbufs.final_mix, wbufs.lm_head, dh }, .{&dlog}, .{ .wait = true });
        dh.deinit();
        dcos.deinit();
        dsin.deinit();
        ib.deinit();
        pos_b.deinit();
        const sl = try dlog.toSliceAlloc(alloc, io);
        @memcpy(last_logits, sl.bytes[0..row_bytes]);
        sl.free(alloc);
        dlog.deinit();
        pos_val += 1;
        if (step_i == T - 1) {
            const nt = argmaxSlice(last_logits);
            log.info("decode re-prefill next token = {d} (expect Paris={d})", .{ nt, PARIS });
            if (nt != PARIS) {
                log.err("FAIL: decode state path diverged from forward prefill", .{});
                return error.WrongToken;
            }
        }
    }
    const gen_ns = t_gen.untilNow(io, .awake).toNanoseconds();
    const tok_s = @as(f64, @floatFromInt(GEN)) / (@as(f64, @floatFromInt(gen_ns)) / 1e9);
    log.info("decode {d} tokens: {any}  ({d:.2} tok/s)", .{ GEN, gen_tokens, tok_s });
    log.info("OK: real Qwen4-35B-A3B prefill + O(1) per-layer decode on {s}", .{@tagName(platform.target)});
}