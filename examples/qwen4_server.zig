//! Wick-native OpenAI-compatible endpoint for Qwen4-35B-A3B on ROCm.
//! /v1/chat/completions (stream + non-stream), /v1/models. Uses the MTP
//! speculative-decode path (T=2 batched verify) for speed. Text-only Qwen
//! chat template; gpt2 BPE from the GGUF vocab.
//!
//! WICK_SELFTEST=1 runs the France prompt through the engine and checks the
//! GREEDY32 stream (same gate as the qwen4_35b bench) instead of serving.
const std = @import("std");
const zml = @import("zml");
const wick = @import("wick");
const Tensor = wick.Tensor;
const q4 = wick.models.qwen4;
const gguf = wick.gguf;

const log = std.log.scoped(.qwen4_server);

const SHARD = "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
const SHARD2 = "/home/thomas-wood/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf";
const MAXLEN = 512;
const IM_START: i32 = 248045;
const IM_END: i32 = 248046;

const BState = zml.meta.MapType(Tensor, zml.Buffer).map(q4.DecodeState);
const BLayer = zml.meta.MapType(Tensor, zml.Buffer).map(q4.LayerState);
const BLinear = zml.meta.MapType(Tensor, zml.Buffer).map(q4.LinearState);
const BFull = zml.meta.MapType(Tensor, zml.Buffer).map(q4.FullState);
const BPle = zml.meta.MapType(Tensor, zml.Buffer).map(q4.Ple.State);

fn deinitLinear(s: *BLinear) void { s.S.deinit(); s.conv.deinit(); }
fn deinitFull(s: *BFull) void { s.K.deinit(); s.V.deinit(); s.kgr.deinit(); s.psum.deinit(); }
fn deinitLayer(ls: *BLayer) void {
    switch (ls.*) { .linear => |*s| deinitLinear(s), .full => |*s| deinitFull(s) }
}
fn convDim(c: q4.Config) i64 { return 2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim; }
fn maxGroups(c: q4.Config) i64 { return @divTrunc(MAXLEN, c.indexer_compress_ratio) + 1; }
fn shKV(c: q4.Config) zml.Shape { return .init(.{ 1, c.num_key_value_heads, MAXLEN, c.head_dim }, .f32); }

fn stateSpec(c: q4.Config) q4.DecodeState {
    const layers = std.heap.page_allocator.alloc(q4.LayerState, c.num_layers) catch @panic("OOM");
    for (0..c.num_layers) |i| {
        layers[i] = if (c.isFullAttention(i)) .{ .full = .{
            .K = .init(shKV(c).dims(), .f32), .V = .init(shKV(c).dims(), .f32),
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
        else .{ .linear = .{ .S = undefined, .conv = undefined } };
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
            .K = try zeroBuf(io, plat, shKV(c)), .V = try zeroBuf(io, plat, shKV(c)),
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
    for (st.layers) |*ls| deinitLayer(ls);
    std.heap.page_allocator.free(st.layers);
    st.pos.deinit();
}
fn argmaxSlice(bytes: []const u8) i32 {
    const v = std.mem.bytesAsSlice(f32, bytes);
    var best: usize = 0;
    for (v, 0..) |x, i| if (x > v[best]) { best = i; };
    return @intCast(best);
}
fn idsBuf(io: std.Io, plat: *const zml.Platform, tok: i32) !zml.Buffer {
    const d = [1]i32{tok};
    return zml.Buffer.fromSlice(io, plat, zml.Slice.init(.init(.{1}, .i32), std.mem.asBytes(&d)));
}

pub const TokenSink = struct {
    ctx: *anyopaque,
    emit: *const fn (ctx: *anyopaque, tok: i32) void,
    stop: ?*const bool = null,
    pub fn send(self: TokenSink, tok: i32) void { self.emit(self.ctx, tok); }
    pub fn stopped(self: TokenSink) bool {
        if (self.stop) |s| return s.*;
        return false;
    }
};

pub const Engine = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    cfg: q4.Config,
    file: gguf.File,
    file2: gguf.File,
    files: [2]gguf.File,
    loaded: gguf.Loaded,
    wbufs: gguf.BufTree(q4.Model),
    ple_wbufs: gguf.BufTree(q4.Ple),
    mtp_wbufs: gguf.BufTree(q4.Mtp),
    has_ple: bool,
    has_mtp: bool,
    ple_layer: usize,
    rot: i64,
    hcH: i64,
    row_bytes: usize,
    ple_hist: i64,
    e1exe: zml.Exe, raexe: zml.Exe, gsexe: zml.Exe, qsexe: zml.Exe,
    h1exe: zml.Exe, p1exe: zml.Exe, mexe: zml.Exe, erexe: zml.Exe,
    e2exe: zml.Exe, g2exe: zml.Exe, q2exe: zml.Exe, p2exe: zml.Exe,
    h2exe: zml.Exe, r0exe: zml.Exe, r1exe: zml.Exe, cexe: zml.Exe,
    e1run: zml.Exe.Runner, rarun: zml.Exe.Runner, gsrun: zml.Exe.Runner, qsrun: zml.Exe.Runner,
    h1run: zml.Exe.Runner, p1run: zml.Exe.Runner, mrun: zml.Exe.Runner, errun: zml.Exe.Runner,
    e2run: zml.Exe.Runner, g2run: zml.Exe.Runner, q2run: zml.Exe.Runner, p2run: zml.Exe.Runner,
    h2run: zml.Exe.Runner, r0run: zml.Exe.Runner, r1run: zml.Exe.Runner, crun: zml.Exe.Runner,
    st: BState,
    ple_conv_b: zml.Buffer,
    mst: BFull,
    hist: std.ArrayList(i32),
    ple_cache: gguf.PleCache,
    pos_val: i32,
    last_logits: []u8,
    dh_prev: ?zml.Buffer,
    cand: i32,
    st_spec_layers: []q4.LayerState,

    pub fn init(alloc: std.mem.Allocator, io: std.Io, platform: *zml.Platform, use_i8: bool) !Engine {
        @setEvalBranchQuota(1_000_000);
        const cfg: q4.Config = .{};
        var file = try gguf.File.open(alloc, io, SHARD);
        errdefer file.close(io);
        var file2 = try gguf.File.open(alloc, io, SHARD2);
        errdefer file2.close(io);
        const files = [_]gguf.File{ file, file2 };
        const loaded = try gguf.loadQwen4(alloc, io, &files, cfg, use_i8);
        var cur: usize = 0;
        const wbufs = try gguf.uploadTree(q4.Model, alloc, loaded.spec, loaded.slices, &cur, io, platform);
        const has_ple = loaded.ple != null;
        var ple_wbufs: gguf.BufTree(q4.Ple) = undefined;
        if (loaded.ple) |ps| ple_wbufs = try gguf.uploadTree(q4.Ple, alloc, ps, loaded.slices, &cur, io, platform);
        const has_mtp = loaded.mtp != null;
        var mtp_wbufs: gguf.BufTree(q4.Mtp) = undefined;
        if (loaded.mtp) |ms| mtp_wbufs = try gguf.uploadTree(q4.Mtp, alloc, ms, loaded.slices, &cur, io, platform);
        alloc.free(loaded.slices);
        log.info("uploaded {d} weight buffers, PLE={} MTP={}", .{ cur, has_ple, has_mtp });

        const rot = cfg.rotaryDim();
        const hcH = cfg.hc_count * cfg.hidden_size;
        const row_bytes: usize = @intCast(cfg.vocab_size * 4);
        const ple_layer = if (loaded.ple_meta) |pm| pm.layer else 0;
        const ple_hist = (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
        const st_spec = stateSpec(cfg);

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
        const emb_row1: zml.Tensor = .init(.{ 1, 1, cfg.hidden_size }, .f32);
        const mhyper1: zml.Tensor = .init(.{ 1, 1, hcH }, .f32);
        const mcos1: zml.Tensor = .init(.{ 1, rot }, .f32);
        const msin1: zml.Tensor = .init(.{ 1, rot }, .f32);
        const mpos_spec: zml.Tensor = .init(.{}, .i32);
        const mids1: zml.Tensor = .init(.{1}, .i32);
        const mtp_st_spec: q4.FullState = .{
            .K = .init(shKV(cfg).dims(), .f32), .V = .init(shKV(cfg).dims(), .f32),
            .kgr = .init(.{ 1, maxGroups(cfg), cfg.indexer_head_dim }, .f32),
            .psum = .init(.{ 1, cfg.indexer_head_dim }, .f32),
        };
        var e1exe = try wick.jit(q4.Model.EmbedF(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.embed), ids1 }, .{});
        errdefer e1exe.deinit();
        var raexe = try wick.jit(q4.Model.RopeAtF(cfg).f).compile(alloc, io, platform, .{pos_ra}, .{});
        errdefer raexe.deinit();
        var gsexe = try wick.jit(q4.Model.GdnStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[0]), hyper1_g, wick.lower(st_spec.layers[0].linear) }, .{});
        errdefer gsexe.deinit();
        var qsexe = try wick.jit(q4.Model.QsaStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[3]), hyper1_q, wick.lower(st_spec.layers[3].full), cos1, sin1, pos_q }, .{});
        errdefer qsexe.deinit();
        var h1exe = try wick.jit(q4.Model.HeadF(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.final_mix), wick.lower(loaded.spec.lm_head), hyper1_h }, .{});
        errdefer h1exe.deinit();
        var p1exe = try wick.jit(q4.Model.PleStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.ple.?), ple_emb1, hyper1_p, wick.lower(ple_st_spec) }, .{});
        errdefer p1exe.deinit();
        var mexe = try wick.jit(q4.MtpStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.mtp.?), emb_row1, mhyper1, wick.lower(mtp_st_spec), mcos1, msin1, mpos_spec, wick.lower(loaded.spec.lm_head) }, .{});
        errdefer mexe.deinit();
        var erexe = try wick.jit(q4.Model.EmbedRowF(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.embed), mids1 }, .{});
        errdefer erexe.deinit();

        const ids2: zml.Tensor = .init(.{2}, .i32);
        const hyper2_g: zml.Tensor = .init(.{ 1, 2, hcH }, .f32);
        const hyper2_q: zml.Tensor = .init(.{ 1, 2, hcH }, .f32);
        const hyper2_p: zml.Tensor = .init(.{ 1, 2, hcH }, .f32);
        const hyper2_h: zml.Tensor = .init(.{ 1, 2, hcH }, .f32);
        const hyper2_r0: zml.Tensor = .init(.{ 1, 2, hcH }, .f32);
        const hyper2_r1: zml.Tensor = .init(.{ 1, 2, hcH }, .f32);
        const cos2a: zml.Tensor = .init(.{ 1, rot }, .f32);
        const sin2a: zml.Tensor = .init(.{ 1, rot }, .f32);
        const cos2b: zml.Tensor = .init(.{ 1, rot }, .f32);
        const sin2b: zml.Tensor = .init(.{ 1, rot }, .f32);
        const pos2_spec: zml.Tensor = .init(.{}, .i32);
        const ple_emb2: zml.Tensor = .init(.{ 1, 2, cfg.hidden_size }, .f16);
        const cemb_spec: zml.Tensor = .init(.{ 1, 1, cfg.hidden_size }, .f32);
        const chyp_spec: zml.Tensor = .init(.{ 1, 1, hcH }, .f32);
        const ccos_spec: zml.Tensor = .init(.{ 1, rot }, .f32);
        const csin_spec: zml.Tensor = .init(.{ 1, rot }, .f32);
        const cpos_spec: zml.Tensor = .init(.{}, .i32);
        var e2exe = try wick.jit(q4.Model.EmbedF(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.embed), ids2 }, .{});
        errdefer e2exe.deinit();
        var g2exe = try wick.jit(q4.Model.GdnStep2(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[0]), hyper2_g, wick.lower(st_spec.layers[0].linear) }, .{});
        errdefer g2exe.deinit();
        var q2exe = try wick.jit(q4.Model.QsaStep2(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[3]), hyper2_q, wick.lower(st_spec.layers[3].full), cos2a, sin2a, cos2b, sin2b, pos2_spec }, .{});
        errdefer q2exe.deinit();
        var p2exe = try wick.jit(q4.Model.PleStep2(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.ple.?), ple_emb2, hyper2_p, wick.lower(ple_st_spec) }, .{});
        errdefer p2exe.deinit();
        var h2exe = try wick.jit(q4.Model.HeadF(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.final_mix), wick.lower(loaded.spec.lm_head), hyper2_h }, .{});
        errdefer h2exe.deinit();
        var r0exe = try wick.jit(q4.Model.RowF(0).f).compile(alloc, io, platform, .{hyper2_r0}, .{});
        errdefer r0exe.deinit();
        var r1exe = try wick.jit(q4.Model.RowF(1).f).compile(alloc, io, platform, .{hyper2_r1}, .{});
        errdefer r1exe.deinit();
        var cexe = try wick.jit(q4.MtpCatchF(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.mtp.?), cemb_spec, chyp_spec, wick.lower(mtp_st_spec), ccos_spec, csin_spec, cpos_spec }, .{});
        errdefer cexe.deinit();
        log.info("compiled decode + T=2 spec executables", .{});

        const self: Engine = .{
            .alloc = alloc, .io = io, .platform = platform, .cfg = cfg,
            .file = file, .file2 = file2, .files = files, .loaded = loaded,
            .wbufs = wbufs, .ple_wbufs = ple_wbufs, .mtp_wbufs = mtp_wbufs,
            .has_ple = has_ple, .has_mtp = has_mtp, .ple_layer = ple_layer,
            .rot = rot, .hcH = hcH, .row_bytes = row_bytes, .ple_hist = ple_hist,
            .e1exe = e1exe, .raexe = raexe, .gsexe = gsexe, .qsexe = qsexe,
            .h1exe = h1exe, .p1exe = p1exe, .mexe = mexe, .erexe = erexe,
            .e2exe = e2exe, .g2exe = g2exe, .q2exe = q2exe, .p2exe = p2exe,
            .h2exe = h2exe, .r0exe = r0exe, .r1exe = r1exe, .cexe = cexe,
            .e1run = try e1exe.runner(alloc), .rarun = try raexe.runner(alloc),
            .gsrun = try gsexe.runner(alloc), .qsrun = try qsexe.runner(alloc),
            .h1run = try h1exe.runner(alloc), .p1run = try p1exe.runner(alloc),
            .mrun = try mexe.runner(alloc), .errun = try erexe.runner(alloc),
            .e2run = try e2exe.runner(alloc), .g2run = try g2exe.runner(alloc),
            .q2run = try q2exe.runner(alloc), .p2run = try p2exe.runner(alloc),
            .h2run = try h2exe.runner(alloc), .r0run = try r0exe.runner(alloc),
            .r1run = try r1exe.runner(alloc), .crun = try cexe.runner(alloc),
            .st = try zeroState(io, platform, cfg),
            .ple_conv_b = try zeroBuf(io, platform, .init(.{ 1, ple_hist, hcH }, .f32)),
            .mst = .{
                .K = try zeroBuf(io, platform, shKV(cfg)), .V = try zeroBuf(io, platform, shKV(cfg)),
                .kgr = try zeroBuf(io, platform, .init(.{ 1, maxGroups(cfg), cfg.indexer_head_dim }, .f32)),
                .psum = try zeroBuf(io, platform, .init(.{ 1, cfg.indexer_head_dim }, .f32)),
            },
            .hist = .empty, .ple_cache = gguf.PleCache.init(alloc), .pos_val = 0,
            .last_logits = try alloc.alloc(u8, row_bytes),
            .dh_prev = null, .cand = 0,
            .st_spec_layers = st_spec.layers,
        };
        return self;
    }

    pub fn deinit(self: *Engine) void {
        self.ple_cache.deinit();
        self.e1run.deinit(self.alloc); self.rarun.deinit(self.alloc);
        self.gsrun.deinit(self.alloc); self.qsrun.deinit(self.alloc);
        self.h1run.deinit(self.alloc); self.p1run.deinit(self.alloc);
        self.mrun.deinit(self.alloc); self.errun.deinit(self.alloc);
        self.e2run.deinit(self.alloc); self.g2run.deinit(self.alloc);
        self.q2run.deinit(self.alloc); self.p2run.deinit(self.alloc);
        self.h2run.deinit(self.alloc); self.r0run.deinit(self.alloc);
        self.r1run.deinit(self.alloc); self.crun.deinit(self.alloc);
        self.e1exe.deinit(); self.raexe.deinit(); self.gsexe.deinit(); self.qsexe.deinit();
        self.h1exe.deinit(); self.p1exe.deinit(); self.mexe.deinit(); self.erexe.deinit();
        self.e2exe.deinit(); self.g2exe.deinit(); self.q2exe.deinit(); self.p2exe.deinit();
        self.h2exe.deinit(); self.r0exe.deinit(); self.r1exe.deinit(); self.cexe.deinit();
        deinitState(&self.st);
        self.ple_conv_b.deinit();
        deinitFull(&self.mst);
        if (self.dh_prev) |*b| b.deinit();
        self.hist.deinit(self.alloc);
        self.alloc.free(self.last_logits);
        std.heap.page_allocator.free(self.st_spec_layers);
        self.file.close(self.io);
        self.file2.close(self.io);
    }

    /// Zero all recurrent/KV state for a new request.
    pub fn reset(self: *Engine) !void {
        deinitState(&self.st);
        self.st = try zeroState(self.io, self.platform, self.cfg);
        self.ple_conv_b.deinit();
        self.ple_conv_b = try zeroBuf(self.io, self.platform, .init(.{ 1, self.ple_hist, self.hcH }, .f32));
        deinitFull(&self.mst);
        self.mst = .{
            .K = try zeroBuf(self.io, self.platform, shKV(self.cfg)),
            .V = try zeroBuf(self.io, self.platform, shKV(self.cfg)),
            .kgr = try zeroBuf(self.io, self.platform, .init(.{ 1, maxGroups(self.cfg), self.cfg.indexer_head_dim }, .f32)),
            .psum = try zeroBuf(self.io, self.platform, .init(.{ 1, self.cfg.indexer_head_dim }, .f32)),
        };
        if (self.dh_prev) |*b| b.deinit();
        self.dh_prev = null;
        self.hist.clearRetainingCapacity();
        self.pos_val = 0;
        self.cand = 0;
    }

    /// Re-prefill the prompt through the T=1 step path, filling recurrent/KV
    /// and MTP state. Leaves dh_prev (last residual) and cand (first token).
    pub fn prefill(self: *Engine, tokens: []const i32) !void {
        const T = tokens.len;
        if (T + 2 > MAXLEN) return error.PromptTooLong;
        for (tokens, 0..) |tok, step_i| {
            try self.hist.append(self.alloc, tok);
            var ib = try idsBuf(self.io, self.platform, tok);
            var pos_b = try zml.Buffer.scalar(self.io, self.platform, self.pos_val, .i32);
            var dh: zml.Buffer = undefined;
            self.e1run.run(self.io, .{ self.wbufs.embed, ib }, .{&dh}, .{ .wait = true });
            var dcos: zml.Buffer = undefined;
            var dsin: zml.Buffer = undefined;
            self.rarun.run(self.io, .{pos_b}, .{ &dcos, &dsin }, .{ .wait = true });
            for (0..self.cfg.num_layers) |i| {
                if (self.has_ple and i == self.ple_layer) {
                    const emb_bytes = try gguf.pleEmbed(self.alloc, self.io, &self.files, self.loaded.ple_table.?, self.loaded.ple_meta.?, self.hist.items, step_i, step_i + 1, &self.ple_cache);
                    defer self.alloc.free(emb_bytes);
                    var demb = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{ 1, 1, self.cfg.hidden_size }, .f16), emb_bytes));
                    var dple: zml.Buffer = undefined;
                    var ple_st_out: BPle = undefined;
                    self.p1run.run(self.io, .{ self.ple_wbufs, demb, dh, self.ple_conv_b }, .{ &dple, &ple_st_out }, .{ .wait = true });
                    demb.deinit();
                    dh.deinit();
                    dh = dple;
                    self.ple_conv_b.deinit();
                    self.ple_conv_b = ple_st_out.conv;
                }
                var dout: zml.Buffer = undefined;
                if (self.cfg.isFullAttention(i)) {
                    var out_full: BFull = undefined;
                    self.qsrun.run(self.io, .{ self.wbufs.layers[i], dh, self.st.layers[i].full, dcos, dsin, pos_b }, .{ &dout, &out_full }, .{ .wait = true });
                    deinitFull(&self.st.layers[i].full);
                    self.st.layers[i].full = out_full;
                } else {
                    var out_lin: BLinear = undefined;
                    self.gsrun.run(self.io, .{ self.wbufs.layers[i], dh, self.st.layers[i].linear }, .{ &dout, &out_lin }, .{ .wait = true });
                    deinitLinear(&self.st.layers[i].linear);
                    self.st.layers[i].linear = out_lin;
                }
                dh.deinit();
                dh = dout;
            }
            var dlog: zml.Buffer = undefined;
            self.h1run.run(self.io, .{ self.wbufs.final_mix, self.wbufs.lm_head, dh }, .{&dlog}, .{ .wait = true });
            dcos.deinit(); dsin.deinit(); ib.deinit(); pos_b.deinit();
            const sl = try dlog.toSliceAlloc(self.alloc, self.io);
            @memcpy(self.last_logits, sl.bytes[0..self.row_bytes]);
            sl.free(self.alloc);
            dlog.deinit();
            if (self.has_mtp and step_i + 1 < T) {
                const nt = tokens[step_i + 1];
                var mib = try idsBuf(self.io, self.platform, nt);
                var memb: zml.Buffer = undefined;
                self.errun.run(self.io, .{ self.wbufs.embed, mib }, .{&memb}, .{ .wait = true });
                mib.deinit();
                var mpos_b = try zml.Buffer.scalar(self.io, self.platform, self.pos_val + 1, .i32);
                var mcos_b: zml.Buffer = undefined;
                var msin_b: zml.Buffer = undefined;
                self.rarun.run(self.io, .{mpos_b}, .{ &mcos_b, &msin_b }, .{ .wait = true });
                var mlog: zml.Buffer = undefined;
                var mh_next: zml.Buffer = undefined;
                var mst_out: BFull = undefined;
                self.mrun.run(self.io, .{ self.mtp_wbufs, memb, dh, self.mst, mcos_b, msin_b, mpos_b, self.wbufs.lm_head }, .{ &mlog, &mh_next, &mst_out }, .{ .wait = true });
                mlog.deinit(); mh_next.deinit(); memb.deinit();
                mcos_b.deinit(); msin_b.deinit(); mpos_b.deinit();
                deinitFull(&self.mst);
                self.mst = mst_out;
            }
            if (step_i == T - 1) {
                self.dh_prev = dh;
            } else {
                dh.deinit();
            }
            self.pos_val += 1;
        }
        self.cand = argmaxSlice(self.last_logits);
    }

    /// MTP speculative decode: draft + T=2 batched verify. Emits each committed
    /// token to the sink; stops at IM_END (eos), max_tokens, or MAXLEN.
    pub fn specGenerate(self: *Engine, max_tokens: usize, sink: TokenSink) !void {
        const st1s = blankLayers(self.cfg);
        defer std.heap.page_allocator.free(st1s);
        const st2s = blankLayers(self.cfg);
        defer std.heap.page_allocator.free(st2s);
        var ngen: usize = 0;
        var dh_prev = self.dh_prev.?;
        self.dh_prev = null;
        var cand = self.cand;
        while (ngen < max_tokens) {
            if (cand == IM_END or sink.stopped()) break;
            const p = self.pos_val;
            if (p + 2 > MAXLEN) break;
            // 1) MTP draft of token p+1.
            var mib = try idsBuf(self.io, self.platform, cand);
            var memb: zml.Buffer = undefined;
            self.errun.run(self.io, .{ self.wbufs.embed, mib }, .{&memb}, .{ .wait = true });
            mib.deinit();
            var mp_b = try zml.Buffer.scalar(self.io, self.platform, p, .i32);
            var mc: zml.Buffer = undefined;
            var ms: zml.Buffer = undefined;
            self.rarun.run(self.io, .{mp_b}, .{ &mc, &ms }, .{ .wait = true });
            var mlog: zml.Buffer = undefined;
            var mhn: zml.Buffer = undefined;
            var mst_out: BFull = undefined;
            self.mrun.run(self.io, .{ self.mtp_wbufs, memb, dh_prev, self.mst, mc, ms, mp_b, self.wbufs.lm_head }, .{ &mlog, &mhn, &mst_out }, .{ .wait = true });
            const msl = try mlog.toSliceAlloc(self.alloc, self.io);
            const d1 = argmaxSlice(msl.bytes[0..self.row_bytes]);
            msl.free(self.alloc);
            mlog.deinit(); mhn.deinit(); memb.deinit(); mc.deinit(); ms.deinit(); mp_b.deinit();
            deinitFull(&self.mst);
            self.mst = mst_out;
            dh_prev.deinit();
            // 2) T=2 verify of [cand, d1] at positions p, p+1.
            const ids2d = [2]i32{ cand, d1 };
            var ib2 = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{2}, .i32), std.mem.asBytes(&ids2d)));
            var dh2: zml.Buffer = undefined;
            self.e2run.run(self.io, .{ self.wbufs.embed, ib2 }, .{&dh2}, .{ .wait = true });
            ib2.deinit();
            var pa_b = try zml.Buffer.scalar(self.io, self.platform, p, .i32);
            var pb_b = try zml.Buffer.scalar(self.io, self.platform, p + 1, .i32);
            var ca: zml.Buffer = undefined;
            var sa: zml.Buffer = undefined;
            var cb: zml.Buffer = undefined;
            var sb: zml.Buffer = undefined;
            self.rarun.run(self.io, .{pa_b}, .{ &ca, &sa }, .{ .wait = true });
            self.rarun.run(self.io, .{pb_b}, .{ &cb, &sb }, .{ .wait = true });
            try self.hist.append(self.alloc, cand);
            try self.hist.append(self.alloc, d1);
            const emb_bytes = try gguf.pleEmbed(self.alloc, self.io, &self.files, self.loaded.ple_table.?, self.loaded.ple_meta.?, self.hist.items, @intCast(p), @intCast(p + 2), &self.ple_cache);
            defer self.alloc.free(emb_bytes);
            var demb2 = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{ 1, 2, self.cfg.hidden_size }, .f16), emb_bytes));
            var ple1: BPle = undefined;
            var ple2: BPle = undefined;
            for (0..self.cfg.num_layers) |i| {
                if (self.has_ple and i == self.ple_layer) {
                    var dple2: zml.Buffer = undefined;
                    self.p2run.run(self.io, .{ self.ple_wbufs, demb2, dh2, self.ple_conv_b }, .{ &dple2, &ple1, &ple2 }, .{ .wait = true });
                    demb2.deinit();
                    dh2.deinit();
                    dh2 = dple2;
                }
                var dout2: zml.Buffer = undefined;
                if (self.cfg.isFullAttention(i)) {
                    var s1: BFull = undefined;
                    var s2: BFull = undefined;
                    self.q2run.run(self.io, .{ self.wbufs.layers[i], dh2, self.st.layers[i].full, ca, sa, cb, sb, pa_b }, .{ &dout2, &s1, &s2 }, .{ .wait = true });
                    st1s[i] = .{ .full = s1 };
                    st2s[i] = .{ .full = s2 };
                } else {
                    var s1: BLinear = undefined;
                    var s2: BLinear = undefined;
                    self.g2run.run(self.io, .{ self.wbufs.layers[i], dh2, self.st.layers[i].linear }, .{ &dout2, &s1, &s2 }, .{ .wait = true });
                    st1s[i] = .{ .linear = s1 };
                    st2s[i] = .{ .linear = s2 };
                }
                dh2.deinit();
                dh2 = dout2;
            }
            var dlog2: zml.Buffer = undefined;
            self.h2run.run(self.io, .{ self.wbufs.final_mix, self.wbufs.lm_head, dh2 }, .{&dlog2}, .{ .wait = true });
            const sl2 = try dlog2.toSliceAlloc(self.alloc, self.io);
            const y1 = argmaxSlice(sl2.bytes[0..self.row_bytes]);
            const y2 = argmaxSlice(sl2.bytes[self.row_bytes .. 2 * self.row_bytes]);
            sl2.free(self.alloc);
            dlog2.deinit();
            var row0: zml.Buffer = undefined;
            self.r0run.run(self.io, .{dh2}, .{&row0}, .{ .wait = true });
            const ok = y1 == d1;
            sink.send(cand);
            ngen += 1;
            const commit_d1 = ok and ngen < max_tokens and d1 != IM_END;
            if (commit_d1) {
                sink.send(d1);
                ngen += 1;
            }
            if (ok) {
                var row1: zml.Buffer = undefined;
                self.r1run.run(self.io, .{dh2}, .{&row1}, .{ .wait = true });
                var cib = try idsBuf(self.io, self.platform, d1);
                var cemb: zml.Buffer = undefined;
                self.errun.run(self.io, .{ self.wbufs.embed, cib }, .{&cemb}, .{ .wait = true });
                cib.deinit();
                var chn: zml.Buffer = undefined;
                var cst: BFull = undefined;
                self.crun.run(self.io, .{ self.mtp_wbufs, cemb, row0, self.mst, cb, sb, pb_b }, .{ &chn, &cst }, .{ .wait = true });
                chn.deinit(); cemb.deinit();
                deinitFull(&self.mst);
                self.mst = cst;
                row0.deinit();
                dh_prev = row1;
                cand = y2;
                self.pos_val = p + 2;
                for (self.st.layers, 0..) |*ls, i| {
                    deinitLayer(ls);
                    ls.* = st2s[i];
                    deinitLayer(&st1s[i]);
                }
                self.ple_conv_b.deinit();
                self.ple_conv_b = ple2.conv;
                ple1.conv.deinit();
            } else {
                dh_prev = row0;
                cand = y1;
                self.pos_val = p + 1;
                for (self.st.layers, 0..) |*ls, i| {
                    deinitLayer(ls);
                    ls.* = st1s[i];
                    deinitLayer(&st2s[i]);
                }
                self.ple_conv_b.deinit();
                self.ple_conv_b = ple1.conv;
                ple2.conv.deinit();
                _ = self.hist.pop();
            }
            dh2.deinit(); ca.deinit(); sa.deinit(); cb.deinit(); sb.deinit(); pa_b.deinit(); pb_b.deinit();
            if (ok and d1 == IM_END) break;
        }
        self.dh_prev = dh_prev;
        self.cand = cand;
    }
};

// ---- chat template + JSON helpers ----

fn jsonEscape(alloc: std.mem.Allocator, s: []const u8) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    for (s) |c| {
        switch (c) {
            '"' => try buf.appendSlice(alloc, "\\\""),
            '\\' => try buf.appendSlice(alloc, "\\\\"),
            '\n' => try buf.appendSlice(alloc, "\\n"),
            '\r' => try buf.appendSlice(alloc, "\\r"),
            '\t' => try buf.appendSlice(alloc, "\\t"),
            else => {
                if (c < 0x20) {
                    var tmp: [6]u8 = undefined;
                    const hex = "0123456789abcdef";
                    tmp[0] = '\\'; tmp[1] = 'u'; tmp[2] = '0'; tmp[3] = '0';
                    tmp[4] = hex[c >> 4]; tmp[5] = hex[c & 0xf];
                    try buf.appendSlice(alloc, &tmp);
                } else try buf.append(alloc, c);
            },
        }
    }
    return buf.toOwnedSlice(alloc);
}

fn contentText(alloc: std.mem.Allocator, v: std.json.Value) ![]const u8 {
    switch (v) {
        .string => |s| return s,
        .array => |arr| {
            var buf: std.ArrayList(u8) = .empty;
            for (arr.items) |item| {
                if (item == .object) {
                    if (item.object.get("type")) |ty| {
                        if (ty == .string and std.mem.eql(u8, ty.string, "text")) {
                            if (item.object.get("text")) |txt| {
                                if (txt == .string) try buf.appendSlice(alloc, txt.string);
                            }
                        }
                    }
                } else if (item == .string) try buf.appendSlice(alloc, item.string);
            }
            return buf.toOwnedSlice(alloc);
        },
        else => return "",
    }
}

/// Text-only Qwen chat template: <|im_start|>role\ncontent<|im_end|>\n per
/// message, then the generation prompt <|im_start|>assistant\n. Special tokens
/// are inserted as single ids; content is tokenized as plain text.
fn renderChat(alloc: std.mem.Allocator, tk: *wick.tokenizer.Gpt2, messages: std.json.Array) ![]i32 {
    var ids: std.ArrayList(u32) = .empty;
    const nl = try tk.encodeAlloc("\n");
    defer alloc.free(nl);
    for (messages.items) |m| {
        if (m != .object) continue;
        const role = if (m.object.get("role")) |r| (if (r == .string) r.string else "user") else "user";
        const content = if (m.object.get("content")) |c| try contentText(alloc, c) else "";
        try ids.append(alloc, @intCast(IM_START));
        const role_nl = try std.fmt.allocPrint(alloc, "{s}\n", .{role});
        defer alloc.free(role_nl);
        const role_ids = try tk.encodeAlloc(role_nl);
        defer alloc.free(role_ids);
        try ids.appendSlice(alloc, role_ids);
        const content_ids = try tk.encodeAlloc(content);
        defer alloc.free(content_ids);
        try ids.appendSlice(alloc, content_ids);
        try ids.append(alloc, @intCast(IM_END));
        try ids.appendSlice(alloc, nl);
    }
    try ids.append(alloc, @intCast(IM_START));
    const asst = try tk.encodeAlloc("assistant\n");
    defer alloc.free(asst);
    try ids.appendSlice(alloc, asst);
    const out = try alloc.alloc(i32, ids.items.len);
    for (ids.items, 0..) |x, i| out[i] = @intCast(x);
    ids.deinit(alloc);
    return out;
}

const MODEL_NAME = "qwen4-35b-a3b";

const CollectCtx = struct {
    list: *std.ArrayList(i32),
    alloc: std.mem.Allocator,
    fn emit(ctx: *anyopaque, tok: i32) void {
        const self: *CollectCtx = @ptrCast(@alignCast(ctx));
        self.list.append(self.alloc, tok) catch {};
    }
};

const StreamCtx = struct {
    bw: *std.http.BodyWriter,
    tk: *wick.tokenizer.Gpt2,
    alloc: std.mem.Allocator,
    id: []const u8,
    created: i64,
    err: bool = false,
    fn emit(ctx: *anyopaque, tok: i32) void {
        const self: *StreamCtx = @ptrCast(@alignCast(ctx));
        if (self.err) return;
        const text = self.tk.decodeOne(@intCast(tok)) catch { self.err = true; return; };
        defer self.alloc.free(text);
        const esc = jsonEscape(self.alloc, text) catch { self.err = true; return; };
        defer self.alloc.free(esc);
        self.bw.writer.print(
            "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{s}\"}},\"finish_reason\":null}}]}}\n\n",
            .{ self.id, self.created, MODEL_NAME, esc },
        ) catch { self.err = true; return; };
        self.bw.flush() catch { self.err = true; };
    }
};

var req_counter: std.atomic.Value(u64) = .init(0);

fn handleChat(eng: *Engine, tk: *wick.tokenizer.Gpt2, alloc: std.mem.Allocator, io: std.Io, req: *std.http.Server.Request, body: []const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch {
        try req.respond("{\"error\":\"invalid json\"}", .{ .status = .bad_request, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
        return;
    };
    defer parsed.deinit();
    const root = parsed.value;
    if (root != .object) { try req.respond("{\"error\":\"bad request\"}", .{ .status = .bad_request }); return; }
    const messages = if (root.object.get("messages")) |m| (if (m == .array) m.array else null) else null;
    if (messages == null) { try req.respond("{\"error\":\"messages required\"}", .{ .status = .bad_request }); return; }
    const stream = if (root.object.get("stream")) |s| (if (s == .bool) s.bool else false) else false;
    const max_tokens: usize = if (root.object.get("max_tokens")) |mt| (if (mt == .integer and mt.integer > 0) @intCast(mt.integer) else 256) else 256;

    const prompt_ids = renderChat(alloc, tk, messages.?) catch {
        try req.respond("{\"error\":\"template render failed\"}", .{ .status = .bad_request });
        return;
    };
    defer alloc.free(prompt_ids);

    eng.reset() catch { try req.respond("{\"error\":\"reset failed\"}", .{ .status = .internal_server_error }); return; };
    eng.prefill(prompt_ids) catch |e| {
        const msg = if (e == error.PromptTooLong) "{\"error\":\"prompt too long for context window\"}" else "{\"error\":\"prefill failed\"}";
        try req.respond(msg, .{ .status = .bad_request });
        return;
    };

    const n = req_counter.fetchAdd(1, .monotonic);
    var idbuf: [48]u8 = undefined;
    const id = try std.fmt.bufPrint(&idbuf, "chatcmpl-wick{d}", .{n});
    const created: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).toNanoseconds(), 1_000_000_000));

    if (stream) {
        var sbuf: [8192]u8 = undefined;
        var bw = try req.respondStreaming(&sbuf, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = &.{
                    .{ .name = "content-type", .value = "text/event-stream" },
                    .{ .name = "cache-control", .value = "no-cache" },
                },
                .transfer_encoding = .chunked,
            },
        });
        var sctx = StreamCtx{ .bw = &bw, .tk = tk, .alloc = alloc, .id = id, .created = created };
        const sink = TokenSink{ .ctx = &sctx, .emit = StreamCtx.emit, .stop = &sctx.err };
        eng.specGenerate(max_tokens, sink) catch {};
        bw.writer.print(
            "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n",
            .{ id, created, MODEL_NAME },
        ) catch {};
        bw.writer.writeAll("data: [DONE]\n\n") catch {};
        bw.end() catch {};
    } else {
        var list: std.ArrayList(i32) = .empty;
        defer list.deinit(alloc);
        var cctx = CollectCtx{ .list = &list, .alloc = alloc };
        const sink = TokenSink{ .ctx = &cctx, .emit = CollectCtx.emit };
        eng.specGenerate(max_tokens, sink) catch {};
        const u32ids = try alloc.alloc(u32, list.items.len);
        defer alloc.free(u32ids);
        for (list.items, 0..) |x, i| u32ids[i] = @intCast(x);
        const text = try tk.decodeAlloc(u32ids);
        defer alloc.free(text);
        const esc = try jsonEscape(alloc, text);
        defer alloc.free(esc);
        const resp = try std.fmt.allocPrint(alloc,
            "{{\"id\":\"{s}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{s}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
            .{ id, created, MODEL_NAME, esc, prompt_ids.len, list.items.len, prompt_ids.len + list.items.len },
        );
        defer alloc.free(resp);
        try req.respond(resp, .{ .status = .ok, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
    }
}

fn handleConnection(eng: *Engine, tk: *wick.tokenizer.Gpt2, io: std.Io, alloc: std.mem.Allocator, stream: std.Io.net.Stream) !void {
    var rbuf: [16384]u8 = undefined;
    var wbuf: [16384]u8 = undefined;
    var sr = stream.reader(io, &rbuf);
    var sw = stream.writer(io, &wbuf);
    var server = std.http.Server.init(&sr.interface, &sw.interface);
    while (true) {
        var req = server.receiveHead() catch return;
        const target = req.head.target;
        if (std.mem.eql(u8, target, "/v1/models")) {
            const mj = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"owned_by\":\"wick\"}]}";
            try req.respond(mj, .{ .status = .ok, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
        } else if (std.mem.eql(u8, target, "/v1/chat/completions") and req.head.method == .POST) {
            const clen = req.head.content_length orelse {
                try req.respond("{\"error\":\"content-length required\"}", .{ .status = .bad_request });
                continue;
            };
            var bodybuf: [4096]u8 = undefined;
            const reader = req.readerExpectNone(&bodybuf);
            const body = reader.readAllocAll(alloc, @intCast(clen)) catch {
                try req.respond("{\"error\":\"body read failed\"}", .{ .status = .bad_request });
                continue;
            };
            defer alloc.free(body);
            try handleChat(eng, tk, alloc, io, &req, body);
        } else {
            try req.respond("{\"error\":\"not found\"}", .{ .status = .not_found, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
        }
        if (!req.head.keep_alive) return;
    }
}

fn serve(eng: *Engine, tk: *wick.tokenizer.Gpt2, io: std.Io, alloc: std.mem.Allocator, port: u16) !void {
    var addr = try std.Io.net.IpAddress.parse("0.0.0.0", port);
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    log.info("Wick OpenAI endpoint listening on 0.0.0.0:{d} (spec decode)", .{port});
    while (true) {
        var stream = listener.accept(io) catch |e| {
            log.err("accept: {}", .{e});
            continue;
        };
        handleConnection(eng, tk, io, alloc, stream) catch |e| log.err("connection: {}", .{e});
        stream.close(io);
    }
}

pub fn main(init: std.process.Init) !void {
    @setEvalBranchQuota(1_000_000);
    const alloc = init.gpa;
    const io = init.io;
    _ = &zml.bazel.runfiles;
    const platform = try zml.Platform.auto(alloc, io, .{});
    defer platform.deinit(alloc, io);
    log.info("platform target = {s}", .{@tagName(platform.target)});

    // Server always speculates (T=2): lm_head i8 default-on; WICK_I8=0 forces f16.
    const use_i8 = if (init.environ_map.get("WICK_I8")) |v| !std.mem.eql(u8, v, "0") else true;
    var eng = try Engine.init(alloc, io, platform, use_i8);
    defer eng.deinit();
    var tk = try wick.tokenizer.Gpt2.init(alloc, eng.file.tokens, eng.file.merges, eng.file.eos_id, eng.file.bos_id, eng.file.pad_id);
    defer tk.deinit();

    if (init.environ_map.get("WICK_SELFTEST") != null) {
        const prompt = [_]i32{ 760, 6511, 314, 9338, 369 };
        try eng.reset();
        try eng.prefill(&prompt);
        var list: std.ArrayList(i32) = .empty;
        defer list.deinit(alloc);
        var cctx = CollectCtx{ .list = &list, .alloc = alloc };
        const sink = TokenSink{ .ctx = &cctx, .emit = CollectCtx.emit };
        const t0: std.Io.Timestamp = .now(io, .awake);
        try eng.specGenerate(32, sink);
        const ns = t0.untilNow(io, .awake).toNanoseconds();
        const tok_s = 32.0 / (@as(f64, @floatFromInt(ns)) / 1e9);
        log.info("selftest stream: {any} ({d:.2} tok/s)", .{ list.items, tok_s });
        const GREEDY32 = [32]i32{ 11751, 13, 561, 6511, 314, 17163, 369, 23327, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314, 14898, 369, 21047, 13, 561, 6511, 314, 279, 3516, 14634, 369, 6924, 13 };
        if (list.items.len < 32 or !std.mem.eql(i32, list.items[0..32], &GREEDY32)) {
            log.err("FAIL: selftest stream diverged from GREEDY32", .{});
            return error.WrongToken;
        }
        log.info("OK: server engine reproduces GREEDY32 (spec decode correct)", .{});
        std.process.exit(0);
    }

    const port: u16 = if (init.environ_map.get("WICK_PORT")) |p| std.fmt.parseInt(u16, p, 10) catch 8000 else 8000;
    try serve(&eng, &tk, io, alloc, port);
}
