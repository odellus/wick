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

/// Prefill chunk width: one weight read per C tokens. Grouped MoE reads each
/// expert weight once per chunk (vs C*k redundant gathers), so large C is
/// essential to amortize the fixed per-chunk weight read.
const PREFILL_C: usize = 256;
/// Grouped-MoE capacity per expert (mean tokens/expert = C*k/E = C/32; 32 = 4x
/// headroom at C=256). Overflow assignments drop; exact when no expert > cap.
const MOE_CAP: i64 = 16;
/// Batched MTP catch-up width (state sync after prefill).
const CATCH_N: usize = 256;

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
    pce_exe: zml.Exe, pcg_exe: zml.Exe, pcq_exe: zml.Exe, pcp_exe: zml.Exe, pcra_exe: zml.Exe,
    pcl_exe: zml.Exe, mce_exe: zml.Exe, mc_exe: zml.Exe, mcra_exe: zml.Exe,
    // Affine grouped-prefill variants (11.9/11.12), selected per layer by
    // (gu_q, dn_q): pcg/pcq = (null,set) blk.0-7; pcga/pcqa = (set,set)
    // blk.8-31; pcgb/pcqb = (null,null) blk.32-39 (Q5_K gate/up, Q6_K down).
    // Null when the combo is absent. Decode exes strip gu_*/dn_* unless
    // WICK_MOEINT (12.5): then gsA/qsA/g2A/q2A + gsB/... carry the combos.
    pcga_exe: ?zml.Exe, pcqa_exe: ?zml.Exe,
    pcgb_exe: ?zml.Exe, pcqb_exe: ?zml.Exe,
    pcga_run: ?zml.Exe.Runner, pcqa_run: ?zml.Exe.Runner,
    pcgb_run: ?zml.Exe.Runner, pcqb_run: ?zml.Exe.Runner,
    // Whole-step decode (12.5): single-exe T=2 verify + MTP draft/catch.
    ws_v2exe: ?*zml.Exe, ws_mdexe: ?*zml.Exe, ws_ccexe: ?*zml.Exe,
    ws_v2run: ?zml.Exe.Runner, ws_mdrun: ?zml.Exe.Runner, ws_ccrun: ?zml.Exe.Runner,
    // Integer decode MoE variants (12.5, WICK_MOEINT): decode exes per (gu,dn)
    // combo — A=(set,set) blk.8-31, B=(null,null) blk.32-39; the base gs/qs/g2/q2
    // carry (null,set) blk.0-7. Null when WICK_MOEINT is off.
    gsA_exe: ?zml.Exe, qsA_exe: ?zml.Exe, gsB_exe: ?zml.Exe, qsB_exe: ?zml.Exe,
    g2A_exe: ?zml.Exe, q2A_exe: ?zml.Exe, g2B_exe: ?zml.Exe, q2B_exe: ?zml.Exe,
    gsA_run: ?zml.Exe.Runner, qsA_run: ?zml.Exe.Runner, gsB_run: ?zml.Exe.Runner, qsB_run: ?zml.Exe.Runner,
    g2A_run: ?zml.Exe.Runner, q2A_run: ?zml.Exe.Runner, g2B_run: ?zml.Exe.Runner, q2B_run: ?zml.Exe.Runner,
    pce_run: zml.Exe.Runner, pcg_run: zml.Exe.Runner, pcq_run: zml.Exe.Runner, pcp_run: zml.Exe.Runner,
    pcra_run: zml.Exe.Runner, pcl_run: zml.Exe.Runner,
    mce_run: zml.Exe.Runner, mc_run: zml.Exe.Runner, mcra_run: zml.Exe.Runner,
    resid: std.ArrayList(u8),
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

    pub fn init(alloc: std.mem.Allocator, io: std.Io, platform: *zml.Platform, use_i8: bool) !*Engine {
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
        var gsexe = try wick.jit(q4.Model.GdnStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(decodeSpec(loaded.spec.layers[0])), hyper1_g, wick.lower(st_spec.layers[0].linear) }, .{});
        errdefer gsexe.deinit();
        var qsexe = try wick.jit(q4.Model.QsaStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(decodeSpec(loaded.spec.layers[3])), hyper1_q, wick.lower(st_spec.layers[3].full), cos1, sin1, pos_q }, .{});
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
        var g2exe = try wick.jit(q4.Model.GdnStep2(cfg).f).compile(alloc, io, platform, .{ wick.lower(decodeSpec(loaded.spec.layers[0])), hyper2_g, wick.lower(st_spec.layers[0].linear) }, .{});
        errdefer g2exe.deinit();
        var q2exe = try wick.jit(q4.Model.QsaStep2(cfg).f).compile(alloc, io, platform, .{ wick.lower(decodeSpec(loaded.spec.layers[3])), hyper2_q, wick.lower(st_spec.layers[3].full), cos2a, sin2a, cos2b, sin2b, pos2_spec }, .{});
        errdefer q2exe.deinit();
        // Packed decode MoE: the decode signature keeps gu_*/gu5_*/gu4x_*/dn_*
        // per layer by availability (13.6 packed storage, or WICK_MOEINT on
        // dual storage) — A=(gu4,dn) blk.8-31, B=(gu5,dn6) blk.32-39,
        // base=(gu4x,dn) blk.0-7; compile each when its layer combo exists.
        const moe_a = loaded.spec.layers[8].moe.gu_q != null and (loaded.spec.layers[8].moe.gate_up == null or q4.useMoeInt());
        // B slot = the blk.32-39 variant: Q5_K gu byte-packed (13.6b), Q6_K
        // down source-exact byte-packed (13.6d). Under reference/dual-no-MOEINT
        // all layers strip to the uniform base and no B variant is needed.
        const moe_b = loaded.spec.layers[32].moe.gu5_q != null and (loaded.spec.layers[32].moe.gate_up == null or q4.useMoeInt());
        var gsA_exe: ?zml.Exe = null;
        var qsA_exe: ?zml.Exe = null;
        var gsB_exe: ?zml.Exe = null;
        var qsB_exe: ?zml.Exe = null;
        var g2A_exe: ?zml.Exe = null;
        var q2A_exe: ?zml.Exe = null;
        var g2B_exe: ?zml.Exe = null;
        var q2B_exe: ?zml.Exe = null;
        if (moe_a) {
            gsA_exe = try wick.jit(q4.Model.GdnStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(decodeSpec(loaded.spec.layers[8])), hyper1_g, wick.lower(st_spec.layers[0].linear) }, .{});
            errdefer if (gsA_exe) |*e| e.deinit();
            qsA_exe = try wick.jit(q4.Model.QsaStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(decodeSpec(loaded.spec.layers[11])), hyper1_q, wick.lower(st_spec.layers[3].full), cos1, sin1, pos_q }, .{});
            errdefer if (qsA_exe) |*e| e.deinit();
            g2A_exe = try wick.jit(q4.Model.GdnStep2(cfg).f).compile(alloc, io, platform, .{ wick.lower(decodeSpec(loaded.spec.layers[8])), hyper2_g, wick.lower(st_spec.layers[0].linear) }, .{});
            errdefer if (g2A_exe) |*e| e.deinit();
            q2A_exe = try wick.jit(q4.Model.QsaStep2(cfg).f).compile(alloc, io, platform, .{ wick.lower(decodeSpec(loaded.spec.layers[11])), hyper2_q, wick.lower(st_spec.layers[3].full), cos2a, sin2a, cos2b, sin2b, pos2_spec }, .{});
            errdefer if (q2A_exe) |*e| e.deinit();
        }
        if (moe_b) {
            gsB_exe = try wick.jit(q4.Model.GdnStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(decodeSpec(loaded.spec.layers[32])), hyper1_g, wick.lower(st_spec.layers[0].linear) }, .{});
            errdefer if (gsB_exe) |*e| e.deinit();
            qsB_exe = try wick.jit(q4.Model.QsaStep(cfg).f).compile(alloc, io, platform, .{ wick.lower(decodeSpec(loaded.spec.layers[35])), hyper1_q, wick.lower(st_spec.layers[3].full), cos1, sin1, pos_q }, .{});
            errdefer if (qsB_exe) |*e| e.deinit();
            g2B_exe = try wick.jit(q4.Model.GdnStep2(cfg).f).compile(alloc, io, platform, .{ wick.lower(decodeSpec(loaded.spec.layers[32])), hyper2_g, wick.lower(st_spec.layers[0].linear) }, .{});
            errdefer if (g2B_exe) |*e| e.deinit();
            q2B_exe = try wick.jit(q4.Model.QsaStep2(cfg).f).compile(alloc, io, platform, .{ wick.lower(decodeSpec(loaded.spec.layers[35])), hyper2_q, wick.lower(st_spec.layers[3].full), cos2a, sin2a, cos2b, sin2b, pos2_spec }, .{});
            errdefer if (q2B_exe) |*e| e.deinit();
        }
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

        // Chunked prefill (C tokens per layer pass, final state only).
        const idsC: zml.Tensor = .init(.{PREFILL_C}, .i32);
        const hyperC: zml.Tensor = .init(.{ 1, PREFILL_C, hcH }, .f32);
        const cosC: zml.Tensor = .init(.{ PREFILL_C, rot }, .f32);
        const sinC: zml.Tensor = .init(.{ PREFILL_C, rot }, .f32);
        const posC_spec: zml.Tensor = .init(.{}, .i32);
        const nvC_spec: zml.Tensor = .init(.{}, .i32);
        const ple_embC: zml.Tensor = .init(.{ 1, PREFILL_C, cfg.hidden_size }, .f16);
        var pce_exe = try wick.jit(q4.Model.EmbedF(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.embed), idsC }, .{});
        errdefer pce_exe.deinit();
        var pcg_exe = try wick.jit(q4.Model.GdnPrefillG(cfg, PREFILL_C, MOE_CAP).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[0]), hyperC, wick.lower(st_spec.layers[0].linear), nvC_spec }, .{});
        errdefer pcg_exe.deinit();
        var pcq_exe = try wick.jit(q4.Model.QsaPrefillG(cfg, PREFILL_C, MOE_CAP).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[3]), hyperC, wick.lower(st_spec.layers[3].full), cosC, sinC, posC_spec, nvC_spec }, .{});
        errdefer pcq_exe.deinit();
        var pcp_exe = try wick.jit(q4.Model.PlePrefill(cfg, PREFILL_C).f).compile(alloc, io, platform, .{ wick.lower(loaded.ple.?), ple_embC, hyperC, wick.lower(ple_st_spec), nvC_spec }, .{});
        errdefer pcp_exe.deinit();
        var pcra_exe = try wick.jit(q4.Model.RopeSpanF(cfg, PREFILL_C).f).compile(alloc, io, platform, .{posC_spec}, .{});
        errdefer pcra_exe.deinit();
        var pcl_exe = try wick.jit(q4.Model.RowDyn().f).compile(alloc, io, platform, .{ hyperC, nvC_spec }, .{});
        errdefer pcl_exe.deinit();
        // Batched MTP catch-up (CATCH_N tokens): plain embed + trunk + rope span.
        const idsN: zml.Tensor = .init(.{CATCH_N}, .i32);
        const cembN: zml.Tensor = .init(.{ 1, CATCH_N, cfg.hidden_size }, .f32);
        const chypN: zml.Tensor = .init(.{ 1, CATCH_N, hcH }, .f32);
        const cosN: zml.Tensor = .init(.{ CATCH_N, rot }, .f32);
        const sinN: zml.Tensor = .init(.{ CATCH_N, rot }, .f32);
        var mce_exe = try wick.jit(q4.Model.EmbedRowsF(cfg).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.embed), idsN }, .{});
        errdefer mce_exe.deinit();
        var mc_exe = try wick.jit(q4.MtpCatchN(cfg, CATCH_N, MOE_CAP).f).compile(alloc, io, platform, .{ wick.lower(loaded.mtp.?), cembN, chypN, wick.lower(mtp_st_spec), cosN, sinN, posC_spec, nvC_spec }, .{});
        errdefer mc_exe.deinit();
        var mcra_exe = try wick.jit(q4.Model.RopeSpanF(cfg, CATCH_N).f).compile(alloc, io, platform, .{posC_spec}, .{});
        errdefer mcra_exe.deinit();
        // Affine grouped-prefill variants: layers[8] (GDN) / layers[11] (QSA)
        // are the first Q4_K-affine layers of each type.
        var pcga_exe: ?zml.Exe = null;
        var pcqa_exe: ?zml.Exe = null;
        var pcgb_exe: ?zml.Exe = null;
        var pcqb_exe: ?zml.Exe = null;
        if (loaded.spec.layers[8].moe.gu_q != null) {
            pcga_exe = try wick.jit(q4.Model.GdnPrefillG(cfg, PREFILL_C, MOE_CAP).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[8]), hyperC, wick.lower(st_spec.layers[0].linear), nvC_spec }, .{});
            errdefer if (pcga_exe) |*e| e.deinit();
            pcqa_exe = try wick.jit(q4.Model.QsaPrefillG(cfg, PREFILL_C, MOE_CAP).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[11]), hyperC, wick.lower(st_spec.layers[3].full), cosC, sinC, posC_spec, nvC_spec }, .{});
            errdefer if (pcqa_exe) |*e| e.deinit();
        }
        // blk.32-39 variant: Q5_K gate/up byte-packed (gu5_*, 13.6b) and Q6_K
        // down byte-packed (dn6_*, 13.6d; dn-null). Needed whenever blk.0-7
        // carry dn (base differs); under reference storage all uniform f16.
        if (loaded.spec.layers[0].moe.dn_q != null and loaded.spec.layers[32].moe.dn_q == null) {
            pcgb_exe = try wick.jit(q4.Model.GdnPrefillG(cfg, PREFILL_C, MOE_CAP).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[32]), hyperC, wick.lower(st_spec.layers[0].linear), nvC_spec }, .{});
            errdefer if (pcgb_exe) |*e| e.deinit();
            pcqb_exe = try wick.jit(q4.Model.QsaPrefillG(cfg, PREFILL_C, MOE_CAP).f).compile(alloc, io, platform, .{ wick.lower(loaded.spec.layers[35]), hyperC, wick.lower(st_spec.layers[3].full), cosC, sinC, posC_spec, nvC_spec }, .{});
            errdefer if (pcqb_exe) |*e| e.deinit();
        }
        // Whole-step decode (12.5): one exe for the full T=2 verify, one for
        // the MTP draft, one for catch-up. Gated by WICK_WHOLESTEP.
        var ws_v2exe: ?*zml.Exe = null;
        var ws_mdexe: ?*zml.Exe = null;
        var ws_ccexe: ?*zml.Exe = null;
        if (q4.useWholeStep() and has_ple and has_mtp) {
            if (ple_layer != 1) @panic("whole-step decode expects PLE at layer 1");
            var wspec: [40]q4.Layer = undefined;
            var sspec: [40]q4.LayerState = undefined;
            for (0..cfg.num_layers) |i| {
                wspec[i] = decodeSpec(loaded.spec.layers[i]);
                sspec[i] = st_spec.layers[i];
            }
            const v2p = try std.heap.page_allocator.create(zml.Exe);
            v2p.* = try wick.jit(q4.Model.VerifyAll2(cfg, 1).f).compile(alloc, io, platform, .{
                wick.lower(wspec), wick.lower(loaded.spec.embed), wick.lower(loaded.spec.final_mix),
                wick.lower(loaded.spec.lm_head), wick.lower(loaded.ple.?),
                wick.lower(sspec), wick.lower(ple_st_spec), ple_emb2, ids2, pos2_spec, .init(.{}, .i32),
            }, .{});
            ws_v2exe = v2p;
            errdefer if (ws_v2exe) |e| { e.deinit(); std.heap.page_allocator.destroy(e); };
            const mdp = try std.heap.page_allocator.create(zml.Exe);
            mdp.* = try wick.jit(q4.DraftAll(cfg).f).compile(alloc, io, platform, .{
                wick.lower(loaded.mtp.?), wick.lower(loaded.spec.embed), wick.lower(loaded.spec.lm_head),
                mids1, mhyper1, wick.lower(mtp_st_spec), mpos_spec,
            }, .{});
            ws_mdexe = mdp;
            errdefer if (ws_mdexe) |e| { e.deinit(); std.heap.page_allocator.destroy(e); };
            const ccp = try std.heap.page_allocator.create(zml.Exe);
            ccp.* = try wick.jit(q4.CatchAll(cfg).f).compile(alloc, io, platform, .{
                wick.lower(loaded.mtp.?), wick.lower(loaded.spec.embed), mids1, chyp_spec,
                wick.lower(mtp_st_spec), cpos_spec,
            }, .{});
            ws_ccexe = ccp;
            errdefer if (ws_ccexe) |e| { e.deinit(); std.heap.page_allocator.destroy(e); };
            log.info("compiled whole-step T=2 verify + MTP draft/catch executables (12.5)", .{});
        }
        log.info("compiled decode + T=2 spec + C={d} grouped prefill + catch-up executables", .{PREFILL_C});

        const self = try std.heap.page_allocator.create(Engine);
        self.* = .{
            .alloc = alloc, .io = io, .platform = platform, .cfg = cfg,
            .file = file, .file2 = file2, .files = files, .loaded = loaded,
            .wbufs = wbufs, .ple_wbufs = ple_wbufs, .mtp_wbufs = mtp_wbufs,
            .has_ple = has_ple, .has_mtp = has_mtp, .ple_layer = ple_layer,
            .rot = rot, .hcH = hcH, .row_bytes = row_bytes, .ple_hist = ple_hist,
            .e1exe = e1exe, .raexe = raexe, .gsexe = gsexe, .qsexe = qsexe,
            .h1exe = h1exe, .p1exe = p1exe, .mexe = mexe, .erexe = erexe,
            .e2exe = e2exe, .g2exe = g2exe, .q2exe = q2exe, .p2exe = p2exe,
            .h2exe = h2exe, .r0exe = r0exe, .r1exe = r1exe, .cexe = cexe,
            .pce_exe = pce_exe, .pcg_exe = pcg_exe, .pcq_exe = pcq_exe, .pcp_exe = pcp_exe,
            .pcra_exe = pcra_exe, .pcl_exe = pcl_exe, .mce_exe = mce_exe, .mc_exe = mc_exe, .mcra_exe = mcra_exe,
            .pcga_exe = pcga_exe, .pcqa_exe = pcqa_exe,
            .pcgb_exe = pcgb_exe, .pcqb_exe = pcqb_exe,
            .pcga_run = null, .pcqa_run = null, .pcgb_run = null, .pcqb_run = null,
            .ws_v2exe = ws_v2exe, .ws_mdexe = ws_mdexe, .ws_ccexe = ws_ccexe,
            .ws_v2run = null, .ws_mdrun = null, .ws_ccrun = null,
            .gsA_exe = gsA_exe, .qsA_exe = qsA_exe, .gsB_exe = gsB_exe, .qsB_exe = qsB_exe,
            .g2A_exe = g2A_exe, .q2A_exe = q2A_exe, .g2B_exe = g2B_exe, .q2B_exe = q2B_exe,
            .gsA_run = null, .qsA_run = null, .gsB_run = null, .qsB_run = null,
            .g2A_run = null, .q2A_run = null, .g2B_run = null, .q2B_run = null,
            .e1run = undefined, .rarun = undefined, .gsrun = undefined, .qsrun = undefined,
            .h1run = undefined, .p1run = undefined, .mrun = undefined, .errun = undefined,
            .e2run = undefined, .g2run = undefined, .q2run = undefined, .p2run = undefined,
            .h2run = undefined, .r0run = undefined, .r1run = undefined, .crun = undefined,
            .pce_run = undefined, .pcg_run = undefined, .pcq_run = undefined, .pcp_run = undefined,
            .pcra_run = undefined, .pcl_run = undefined,
            .mce_run = undefined, .mc_run = undefined, .mcra_run = undefined,
            .resid = .empty,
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
        // Runners point to the heap-stable Engine exe fields (not init locals).
        self.e1run = try self.e1exe.runner(alloc);
        self.rarun = try self.raexe.runner(alloc);
        self.gsrun = try self.gsexe.runner(alloc);
        self.qsrun = try self.qsexe.runner(alloc);
        self.h1run = try self.h1exe.runner(alloc);
        self.p1run = try self.p1exe.runner(alloc);
        self.mrun = try self.mexe.runner(alloc);
        self.errun = try self.erexe.runner(alloc);
        self.e2run = try self.e2exe.runner(alloc);
        self.g2run = try self.g2exe.runner(alloc);
        self.q2run = try self.q2exe.runner(alloc);
        self.p2run = try self.p2exe.runner(alloc);
        self.h2run = try self.h2exe.runner(alloc);
        self.r0run = try self.r0exe.runner(alloc);
        self.r1run = try self.r1exe.runner(alloc);
        self.crun = try self.cexe.runner(alloc);
        self.pce_run = try self.pce_exe.runner(alloc);
        self.pcg_run = try self.pcg_exe.runner(alloc);
        self.pcq_run = try self.pcq_exe.runner(alloc);
        self.pcp_run = try self.pcp_exe.runner(alloc);
        self.pcra_run = try self.pcra_exe.runner(alloc);
        self.pcl_run = try self.pcl_exe.runner(alloc);
        self.mce_run = try self.mce_exe.runner(alloc);
        self.mc_run = try self.mc_exe.runner(alloc);
        self.mcra_run = try self.mcra_exe.runner(alloc);
        self.pcga_run = if (self.pcga_exe) |*e| try e.runner(alloc) else null;
        self.pcqa_run = if (self.pcqa_exe) |*e| try e.runner(alloc) else null;
        self.pcgb_run = if (self.pcgb_exe) |*e| try e.runner(alloc) else null;
        self.pcqb_run = if (self.pcqb_exe) |*e| try e.runner(alloc) else null;
        self.gsA_run = if (self.gsA_exe) |*e| try e.runner(alloc) else null;
        self.qsA_run = if (self.qsA_exe) |*e| try e.runner(alloc) else null;
        self.gsB_run = if (self.gsB_exe) |*e| try e.runner(alloc) else null;
        self.qsB_run = if (self.qsB_exe) |*e| try e.runner(alloc) else null;
        self.g2A_run = if (self.g2A_exe) |*e| try e.runner(alloc) else null;
        self.q2A_run = if (self.q2A_exe) |*e| try e.runner(alloc) else null;
        self.g2B_run = if (self.g2B_exe) |*e| try e.runner(alloc) else null;
        self.q2B_run = if (self.q2B_exe) |*e| try e.runner(alloc) else null;
        self.ws_v2run = if (self.ws_v2exe) |e| try e.runner(alloc) else null;
        self.ws_mdrun = if (self.ws_mdexe) |e| try e.runner(alloc) else null;
        self.ws_ccrun = if (self.ws_ccexe) |e| try e.runner(alloc) else null;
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
        self.pce_run.deinit(self.alloc); self.pcg_run.deinit(self.alloc);
        self.pcq_run.deinit(self.alloc); self.pcp_run.deinit(self.alloc);
        self.pcra_run.deinit(self.alloc); self.pcl_run.deinit(self.alloc);
        self.mce_run.deinit(self.alloc); self.mc_run.deinit(self.alloc); self.mcra_run.deinit(self.alloc);
        self.pce_exe.deinit(); self.pcg_exe.deinit(); self.pcq_exe.deinit(); self.pcp_exe.deinit();
        self.pcra_exe.deinit(); self.pcl_exe.deinit();
        self.mce_exe.deinit(); self.mc_exe.deinit(); self.mcra_exe.deinit();
        if (self.pcga_run) |*r| r.deinit(self.alloc);
        if (self.pcqa_run) |*r| r.deinit(self.alloc);
        if (self.pcga_exe) |*e| e.deinit();
        if (self.pcqa_exe) |*e| e.deinit();
        if (self.pcgb_run) |*r| r.deinit(self.alloc);
        if (self.pcqb_run) |*r| r.deinit(self.alloc);
        if (self.pcgb_exe) |*e| e.deinit();
        if (self.pcqb_exe) |*e| e.deinit();
        if (self.gsA_run) |*r| r.deinit(self.alloc);
        if (self.qsA_run) |*r| r.deinit(self.alloc);
        if (self.gsB_run) |*r| r.deinit(self.alloc);
        if (self.qsB_run) |*r| r.deinit(self.alloc);
        if (self.g2A_run) |*r| r.deinit(self.alloc);
        if (self.q2A_run) |*r| r.deinit(self.alloc);
        if (self.g2B_run) |*r| r.deinit(self.alloc);
        if (self.q2B_run) |*r| r.deinit(self.alloc);
        if (self.gsA_exe) |*e| e.deinit();
        if (self.qsA_exe) |*e| e.deinit();
        if (self.gsB_exe) |*e| e.deinit();
        if (self.qsB_exe) |*e| e.deinit();
        if (self.g2A_exe) |*e| e.deinit();
        if (self.q2A_exe) |*e| e.deinit();
        if (self.g2B_exe) |*e| e.deinit();
        if (self.q2B_exe) |*e| e.deinit();
        if (self.ws_v2run) |*r| r.deinit(self.alloc);
        if (self.ws_mdrun) |*r| r.deinit(self.alloc);
        if (self.ws_ccrun) |*r| r.deinit(self.alloc);
        if (self.ws_v2exe) |e| { e.deinit(); std.heap.page_allocator.destroy(e); }
        if (self.ws_mdexe) |e| { e.deinit(); std.heap.page_allocator.destroy(e); }
        if (self.ws_ccexe) |e| { e.deinit(); std.heap.page_allocator.destroy(e); }
        self.resid.deinit(self.alloc);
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
        self.resid.clearRetainingCapacity();
        self.pos_val = 0;
        self.cand = 0;
    }

    /// Prefill the prompt, filling recurrent/KV and MTP state. Full C-token
    /// chunks run one weight read per chunk (stepN-derived exes, async
    /// chaining); the tail runs the T=1 path. Leaves dh_prev (last residual)
    /// and cand (first generated token).
    pub fn prefill(self: *Engine, tokens: []const i32) !void {
        const T = tokens.len;
        if (T + 2 > MAXLEN) return error.PromptTooLong;
        const prof = q4.usePrefillProf();
        var t_chunks: std.Io.Timestamp = undefined;
        if (prof) t_chunks = .now(self.io, .awake);
        var start: usize = 0;
        while (start + PREFILL_C <= T) : (start += PREFILL_C) {
            const seg = tokens[start .. start + PREFILL_C];
            try self.prefillChunk(seg, seg, start + PREFILL_C == T);
        }
        const tail = T - start;
        if (tail > 13 and q4.useFused5()) {
            // Padded tail: ONE C=256 chunk with nv=tail (state-neutral pad)
            // instead of tail x ~62ms T=1 steps (crossover ~830/62 ~ 13).
            var ids: [PREFILL_C]i32 = @splat(0);
            @memcpy(ids[0..tail], tokens[start..]);
            try self.prefillChunk(&ids, tokens[start..], true);
        } else {
            for (tokens[start..], 0..) |tok, j| {
                const gi = start + j;
                try self.prefillOne(tok, gi == T - 1);
            }
        }
        if (prof) {
            const ms = @as(f64, @floatFromInt(t_chunks.untilNow(self.io, .awake).toNanoseconds())) / 1e6;
            log.info("PF_WHOLE chunks: {d:.2} ms", .{ms});
        }
        var t_catch: std.Io.Timestamp = undefined;
        if (prof) t_catch = .now(self.io, .awake);
        try self.catchupMtp(tokens);
        if (prof) {
            const ms = @as(f64, @floatFromInt(t_catch.untilNow(self.io, .awake).toNanoseconds())) / 1e6;
            log.info("PF_WHOLE catchupMtp: {d:.2} ms", .{ms});
        }
        self.cand = argmaxSlice(self.last_logits);
    }

    /// Reference T=1 prefill (gate: chunked prefill must match this).
    pub fn prefillT1(self: *Engine, tokens: []const i32) !void {
        const T = tokens.len;
        if (T + 2 > MAXLEN) return error.PromptTooLong;
        for (tokens, 0..) |tok, i| {
            try self.prefillOne(tok, i == T - 1);
        }
        try self.catchupMtp(tokens);
        self.cand = argmaxSlice(self.last_logits);
    }

    /// Decoupled MTP catch-up: after the whole prompt is committed, sync the
    /// MTP KV state by consuming each committed token gi (0..T-2) with the
    /// embedding of token gi+1 and main-model residual row gi, at position
    /// gi+1. Full CATCH_N batches use the grouped-MoE trunk (weights read
    /// once); the remainder runs the T=1 catch stage. Residual rows live in
    /// self.resid (f32, hcH each), saved by the prefill drivers.
    fn catchupMtp(self: *Engine, tokens: []const i32) !void {
        if (!self.has_mtp) return;
        const T = tokens.len;
        if (T < 2) return;
        const N = CATCH_N;
        const row_bytes: usize = @intCast(self.hcH * 4);
        const total = T - 1;
        var base: usize = 0;
        // All batches are CATCH_N wide; the last is zero-padded to nv=rem
        // (state-neutral: QSA indexer/MoE mask pad, dirty pad KV rows are
        // causally masked and overwritten by decode). Eliminates the T=1
        // remainder loop (31 steps ~ 93ms at 256 tok).
        while (base < total) : (base += N) {
            const rem = @min(N, total - base);
            var ids: [N]i32 = @splat(0);
            @memcpy(ids[0..rem], tokens[base + 1 .. base + rem + 1]);
            var ids_b = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{N}, .i32), std.mem.sliceAsBytes(ids[0..N])));
            var emb: zml.Buffer = undefined;
            self.mce_run.run(self.io, .{ self.wbufs.embed, ids_b }, .{&emb}, .{ .wait = false });
            ids_b.deinit();
            var pos_b = try zml.Buffer.scalar(self.io, self.platform, @as(i32, @intCast(base)) + 1, .i32);
            var nv_b = try zml.Buffer.scalar(self.io, self.platform, @as(i32, @intCast(rem)), .i32);
            var cos_b: zml.Buffer = undefined;
            var sin_b: zml.Buffer = undefined;
            self.mcra_run.run(self.io, .{pos_b}, .{ &cos_b, &sin_b }, .{ .wait = false });
            var hp: zml.Buffer = undefined;
            var hp_pad: ?[]u8 = null;
            if (rem == N) {
                hp = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{ 1, N, self.hcH }, .f32), self.resid.items[base * row_bytes .. (base + N) * row_bytes]));
            } else {
                const buf = try self.alloc.alloc(u8, N * row_bytes);
                @memcpy(buf[0 .. rem * row_bytes], self.resid.items[base * row_bytes .. (base + rem) * row_bytes]);
                @memset(buf[rem * row_bytes ..], 0);
                hp = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{ 1, N, self.hcH }, .f32), buf));
                hp_pad = buf;
            }
            var h_next: zml.Buffer = undefined;
            var mst_out: BFull = undefined;
            self.mc_run.run(self.io, .{ self.mtp_wbufs, emb, hp, self.mst, cos_b, sin_b, pos_b, nv_b }, .{ &h_next, &mst_out }, .{ .wait = true });
            h_next.deinit(); emb.deinit(); hp.deinit();
            if (hp_pad) |b| self.alloc.free(b);
            cos_b.deinit(); sin_b.deinit(); pos_b.deinit(); nv_b.deinit();
            deinitFull(&self.mst);
            self.mst = mst_out;
        }
    }

    /// Decode runner for layer i: the per-layer packed-availability (gu,dn)
    /// combo selects the matching exe variant — A=(gu4,dn), base=(gu4x,dn)
    /// blk.0-7, B=(gu5,dn6) blk.32-39. Must match decodeSpec/decodeBufs.
    fn decRun(self: *Engine, i: usize, comptime full: bool, comptime two: bool) *zml.Exe.Runner {
        const m = self.wbufs.layers[i].moe;
        const gu = m.gu_q != null and (m.gate_up == null or q4.useMoeInt());
        const gu5 = m.gu5_q != null and (m.gate_up == null or q4.useMoeInt());
        const dn = m.dn_q != null and (m.down == null or q4.useMoeInt());
        if (full) {
            if (gu and dn) return if (two) &self.q2A_run.? else &self.qsA_run.?;
            if (dn) return if (two) &self.q2run else &self.qsrun;
            if (gu5) return if (two) &self.q2B_run.? else &self.qsB_run.?;
            return if (two) &self.q2run else &self.qsrun;
        } else {
            if (gu and dn) return if (two) &self.g2A_run.? else &self.gsA_run.?;
            if (dn) return if (two) &self.g2run else &self.gsrun;
            if (gu5) return if (two) &self.g2B_run.? else &self.gsB_run.?;
            return if (two) &self.g2run else &self.gsrun;
        }
    }

    /// Decode exe signature: keep gu_*/dn_* iff step() will use the packed
    /// path (available AND (no f16 reference OR WICK_MOEINT)); else strip so
    /// the signature carries only what the f16 path reads. Must match the
    /// MoE.guPacked/dnPacked dispatch and decodeBufs exactly.
    fn decodeSpec(l: q4.Layer) q4.Layer {
        var t = l;
        if (!(t.moe.gu_q != null and (t.moe.gate_up == null or q4.useMoeInt()))) {
            t.moe.gu_q = null;
            t.moe.gu_sc = null;
            t.moe.gu_mn = null;
            t.moe.gu_qp = null;
        }
        if (!(t.moe.gu5_q != null and (t.moe.gate_up == null or q4.useMoeInt()))) {
            t.moe.gu5_q = null;
            t.moe.gu5_sc = null;
            t.moe.gu5_mn = null;
        }
        if (!(t.moe.gu4x_q != null and (t.moe.gate_up == null or q4.useMoeInt()))) {
            t.moe.gu4x_q = null;
            t.moe.gu4x_sc = null;
        }
        if (!(t.moe.dn_q != null and (t.moe.down == null or q4.useMoeInt()))) {
            t.moe.dn_q = null;
            t.moe.dn_sc = null;
            t.moe.dn_mn = null;
        }
        if (!(t.moe.dn6_q != null and (t.moe.down == null or q4.useMoeInt()))) {
            t.moe.dn6_q = null;
            t.moe.dn6_sc8 = null;
            t.moe.dn6_d = null;
        }
        return t;
    }

    /// Weight tree for decode exes: strip gu_*/dn_* to match decodeSpec.
    fn decodeBufs(self: *Engine, i: usize) gguf.BufTree(q4.Layer) {
        var t = self.wbufs.layers[i];
        if (!(t.moe.gu_q != null and (t.moe.gate_up == null or q4.useMoeInt()))) {
            t.moe.gu_q = null;
            t.moe.gu_sc = null;
            t.moe.gu_mn = null;
            t.moe.gu_qp = null;
        }
        if (!(t.moe.gu5_q != null and (t.moe.gate_up == null or q4.useMoeInt()))) {
            t.moe.gu5_q = null;
            t.moe.gu5_sc = null;
            t.moe.gu5_mn = null;
        }
        if (!(t.moe.gu4x_q != null and (t.moe.gate_up == null or q4.useMoeInt()))) {
            t.moe.gu4x_q = null;
            t.moe.gu4x_sc = null;
        }
        if (!(t.moe.dn_q != null and (t.moe.down == null or q4.useMoeInt()))) {
            t.moe.dn_q = null;
            t.moe.dn_sc = null;
            t.moe.dn_mn = null;
        }
        if (!(t.moe.dn6_q != null and (t.moe.down == null or q4.useMoeInt()))) {
            t.moe.dn6_q = null;
            t.moe.dn6_sc8 = null;
            t.moe.dn6_d = null;
        }
        return t;
    }

    /// One C-token prefill chunk at global position start (= pos_val).
    /// One C-token prefill chunk. `ids` is exactly C tokens (zero-padded for
    /// the tail); `valid` are the real tokens (<= C). Pad tokens are state-
    /// neutral: GDN identity transition, QSA indexer-state select, MoE
    /// capacity mask; their KV rows are causally masked and later overwritten.
    /// Padded tails require WICK_FUSED5 (the stepN fallback ignores nv).
    fn prefillChunk(self: *Engine, ids: []const i32, valid: []const i32, is_last: bool) !void {
        const C = PREFILL_C;
        std.debug.assert(ids.len == C and valid.len <= C);
        const p = self.pos_val;
        const pu: usize = @intCast(p);
        const nv: i32 = @intCast(valid.len);
        try self.hist.appendSlice(self.alloc, valid);
        var ids_b = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{C}, .i32), std.mem.sliceAsBytes(ids)));
        var nv_b = try zml.Buffer.scalar(self.io, self.platform, nv, .i32);
        var pos_b = try zml.Buffer.scalar(self.io, self.platform, p, .i32);
        var dcos: zml.Buffer = undefined;
        var dsin: zml.Buffer = undefined;
        self.pcra_run.run(self.io, .{pos_b}, .{ &dcos, &dsin }, .{ .wait = false });
        var dh: zml.Buffer = undefined;
        self.pce_run.run(self.io, .{ self.wbufs.embed, ids_b }, .{&dh}, .{ .wait = false });
        const prof = q4.usePrefillProf();
        const dprof = std.c.getenv("WICK_PF_DISPATCH") != null;
        var disp_ns: i64 = 0;
        var last_ns: i64 = 0;
        var ple_ns: i64 = 0;
        var t_chunk: std.Io.Timestamp = undefined;
        if (prof) t_chunk = .now(self.io, .awake);
        for (0..self.cfg.num_layers) |i| {
            const last_layer = i == self.cfg.num_layers - 1;
            var t_layer: std.Io.Timestamp = undefined;
            if (prof) t_layer = .now(self.io, .awake);
            if (self.has_ple and i == self.ple_layer) {
                var t_ple: std.Io.Timestamp = undefined;
                if (dprof) t_ple = .now(self.io, .awake);
                const emb_bytes = try gguf.pleEmbed(self.alloc, self.io, &self.files, self.loaded.ple_table.?, self.loaded.ple_meta.?, self.hist.items, pu, pu + valid.len, &self.ple_cache);
                if (dprof) ple_ns += @as(i64, @intCast(t_ple.untilNow(self.io, .awake).toNanoseconds()));
                defer self.alloc.free(emb_bytes);
                // Padded tail: zero-fill pad rows (finite, causally inert).
                const ple_row = @as(usize, @intCast(self.cfg.hidden_size)) * 2;
                const demb_buf = try self.alloc.alloc(u8, C * ple_row);
                defer self.alloc.free(demb_buf);
                @memcpy(demb_buf[0..emb_bytes.len], emb_bytes);
                @memset(demb_buf[emb_bytes.len..], 0);
                var demb = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{ 1, C, self.cfg.hidden_size }, .f16), demb_buf));
                var dple: zml.Buffer = undefined;
                var ple_st_out: BPle = undefined;
                self.pcp_run.run(self.io, .{ self.ple_wbufs, demb, dh, self.ple_conv_b, nv_b }, .{ &dple, &ple_st_out }, .{ .wait = prof });
                demb.deinit();
                dh.deinit();
                dh = dple;
                self.ple_conv_b.deinit();
                self.ple_conv_b = ple_st_out.conv;
            }
            var dout: zml.Buffer = undefined;
            const gu = self.wbufs.layers[i].moe.gu_q != null;
            const dn = self.wbufs.layers[i].moe.dn_q != null;
            if (self.cfg.isFullAttention(i)) {
                var out_full: BFull = undefined;
                var run = if (gu and dn) self.pcqa_run.? else if (dn) self.pcq_run else (self.pcqb_run orelse self.pcq_run);
                var t_dq: std.Io.Timestamp = undefined;
                if (dprof) t_dq = .now(self.io, .awake);
                run.run(self.io, .{ self.wbufs.layers[i], dh, self.st.layers[i].full, dcos, dsin, pos_b, nv_b }, .{ &dout, &out_full }, .{ .wait = last_layer or prof });
                if (dprof) { if (last_layer) last_ns += @as(i64, @intCast(t_dq.untilNow(self.io, .awake).toNanoseconds())) else disp_ns += @as(i64, @intCast(t_dq.untilNow(self.io, .awake).toNanoseconds())); }
                deinitFull(&self.st.layers[i].full);
                self.st.layers[i].full = out_full;
            } else {
                var out_lin: BLinear = undefined;
                var run = if (gu and dn) self.pcga_run.? else if (dn) self.pcg_run else (self.pcgb_run orelse self.pcg_run);
                var t_dl: std.Io.Timestamp = undefined;
                if (dprof) t_dl = .now(self.io, .awake);
                run.run(self.io, .{ self.wbufs.layers[i], dh, self.st.layers[i].linear, nv_b }, .{ &dout, &out_lin }, .{ .wait = last_layer or prof });
                if (dprof) { if (last_layer) last_ns += @as(i64, @intCast(t_dl.untilNow(self.io, .awake).toNanoseconds())) else disp_ns += @as(i64, @intCast(t_dl.untilNow(self.io, .awake).toNanoseconds())); }
                deinitLinear(&self.st.layers[i].linear);
                self.st.layers[i].linear = out_lin;
            }
            dh.deinit();
            dh = dout;
            if (prof) {
                const ms = @as(f64, @floatFromInt(t_layer.untilNow(self.io, .awake).toNanoseconds())) / 1e6;
                log.info("PF_PROF layer {d} ({s}): {d:.2} ms", .{ i, if (self.cfg.isFullAttention(i)) "QSA" else "GDN", ms });
            }
        }
        if (prof) {
            const ms = @as(f64, @floatFromInt(t_chunk.untilNow(self.io, .awake).toNanoseconds())) / 1e6;
            log.info("PF_PROF chunk layers total: {d:.2} ms", .{ms});
        }
        if (dprof) log.info("PF_DISPATCH host 39 layers: {d:.2} ms, lastwait: {d:.2} ms, pleEmbed: {d:.2} ms", .{ @as(f64, @floatFromInt(disp_ns)) / 1e6, @as(f64, @floatFromInt(last_ns)) / 1e6, @as(f64, @floatFromInt(ple_ns)) / 1e6 });
        // Save chunk residual rows (f32, hcH each) for decoupled batched MTP
        // catch-up, which runs once after the whole prompt is committed.
        // Padded tail: only the valid rows are real residuals.
        {
            const sl = try dh.toSliceAlloc(self.alloc, self.io);
            const vbytes: usize = valid.len * @as(usize, @intCast(self.hcH)) * 4;
            try self.resid.appendSlice(self.alloc, sl.bytes[0..vbytes]);
            sl.free(self.alloc);
        }
        if (is_last) {
            var hlast: zml.Buffer = undefined;
            self.pcl_run.run(self.io, .{ dh, nv_b }, .{&hlast}, .{ .wait = true });
            var dlog: zml.Buffer = undefined;
            self.h1run.run(self.io, .{ self.wbufs.final_mix, self.wbufs.lm_head, hlast }, .{&dlog}, .{ .wait = true });
            const sl = try dlog.toSliceAlloc(self.alloc, self.io);
            @memcpy(self.last_logits, sl.bytes[0..self.row_bytes]);
            sl.free(self.alloc);
            dlog.deinit();
            self.dh_prev = hlast;
        }
        dh.deinit();
        dcos.deinit(); dsin.deinit(); ids_b.deinit(); pos_b.deinit(); nv_b.deinit();
        self.pos_val += nv;
    }

    /// One T=1 prefill step (tail tokens / short prompts). Async layer
    /// chaining; head only on the last token (intermediate logits unused).
    fn prefillOne(self: *Engine, tok: i32, is_last: bool) !void {
        const step_i: usize = @intCast(self.pos_val);
        try self.hist.append(self.alloc, tok);
        var ib = try idsBuf(self.io, self.platform, tok);
        var pos_b = try zml.Buffer.scalar(self.io, self.platform, self.pos_val, .i32);
        var dh: zml.Buffer = undefined;
        self.e1run.run(self.io, .{ self.wbufs.embed, ib }, .{&dh}, .{ .wait = false });
        var dcos: zml.Buffer = undefined;
        var dsin: zml.Buffer = undefined;
        self.rarun.run(self.io, .{pos_b}, .{ &dcos, &dsin }, .{ .wait = false });
        for (0..self.cfg.num_layers) |i| {
            const last_layer = i == self.cfg.num_layers - 1;
            if (self.has_ple and i == self.ple_layer) {
                const emb_bytes = try gguf.pleEmbed(self.alloc, self.io, &self.files, self.loaded.ple_table.?, self.loaded.ple_meta.?, self.hist.items, step_i, step_i + 1, &self.ple_cache);
                defer self.alloc.free(emb_bytes);
                var demb = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{ 1, 1, self.cfg.hidden_size }, .f16), emb_bytes));
                var dple: zml.Buffer = undefined;
                var ple_st_out: BPle = undefined;
                self.p1run.run(self.io, .{ self.ple_wbufs, demb, dh, self.ple_conv_b }, .{ &dple, &ple_st_out }, .{ .wait = false });
                demb.deinit();
                dh.deinit();
                dh = dple;
                self.ple_conv_b.deinit();
                self.ple_conv_b = ple_st_out.conv;
            }
            var dout: zml.Buffer = undefined;
            const sync = last_layer and !is_last;
            if (self.cfg.isFullAttention(i)) {
                var out_full: BFull = undefined;
                self.decRun(i, true, false).run(self.io, .{ self.decodeBufs(i), dh, self.st.layers[i].full, dcos, dsin, pos_b }, .{ &dout, &out_full }, .{ .wait = sync });
                deinitFull(&self.st.layers[i].full);
                self.st.layers[i].full = out_full;
            } else {
                var out_lin: BLinear = undefined;
                self.decRun(i, false, false).run(self.io, .{ self.decodeBufs(i), dh, self.st.layers[i].linear }, .{ &dout, &out_lin }, .{ .wait = sync });
                deinitLinear(&self.st.layers[i].linear);
                self.st.layers[i].linear = out_lin;
            }
            dh.deinit();
            dh = dout;
        }
        if (is_last) {
            var dlog: zml.Buffer = undefined;
            self.h1run.run(self.io, .{ self.wbufs.final_mix, self.wbufs.lm_head, dh }, .{&dlog}, .{ .wait = true });
            const sl = try dlog.toSliceAlloc(self.alloc, self.io);
            @memcpy(self.last_logits, sl.bytes[0..self.row_bytes]);
            sl.free(self.alloc);
            dlog.deinit();
        }
        dcos.deinit(); dsin.deinit(); ib.deinit(); pos_b.deinit();
        {
            const sl = try dh.toSliceAlloc(self.alloc, self.io);
            try self.resid.appendSlice(self.alloc, sl.bytes);
            sl.free(self.alloc);
        }
        if (is_last) {
            self.dh_prev = dh;
        } else {
            dh.deinit();
        }
        self.pos_val += 1;
    }

    /// MTP speculative decode: draft + T=2 batched verify. Emits each committed
    /// token to the sink; stops at IM_END (eos), max_tokens, or MAXLEN.
    /// 12.5: async readahead of the PLE n-gram table into page cache. Issued
    /// after compilation (compile-time host memory pressure would evict it)
    /// so per-iter pleEmbed preads hit RAM instead of NVMe.
    pub fn plePrefetch(self: *Engine) void {
        const pt = self.loaded.ple_table orelse return;
        for (self.files) |f| {
            var found = false;
            for (f.infos) |i| {
                if (i.name.ptr == pt.name.ptr) found = true;
            }
            if (!found) continue;
            const len: i64 = pt.dims[0] * @divTrunc(pt.dims[1], 32) * 18;
            const off: i64 = @intCast(f.data_offset + pt.offset);
            _ = std.os.linux.fadvise(f.file.handle, off, len, 3); // POSIX_FADV_WILLNEED
            log.info("PLE table prefetch: {d} MB WILLNEED", .{@divTrunc(len, 1024 * 1024)});
            break;
        }
    }

    pub fn specGenerate(self: *Engine, max_tokens: usize, sink: TokenSink) !void {
        if (self.ws_v2run != null) return self.specGenerateWS(max_tokens, sink);
        const st1s = blankLayers(self.cfg);
        defer std.heap.page_allocator.free(st1s);
        const st2s = blankLayers(self.cfg);
        defer std.heap.page_allocator.free(st2s);
        var ngen: usize = 0;
        var dh_prev = self.dh_prev.?;
        self.dh_prev = null;
        var cand = self.cand;
        const prof = std.c.getenv("WICK_PROF") != null;
        var prof_draft: i64 = 0;
        var prof_verify: i64 = 0;
        var prof_ple: i64 = 0;
        var prof_commit: i64 = 0;
        var prof_iters: u32 = 0;
        while (ngen < max_tokens) {
            if (cand == IM_END or sink.stopped()) break;
            const p = self.pos_val;
            if (p + 2 > MAXLEN) break;
            // 1) MTP draft of token p+1.
            const tp0 = std.Io.Timestamp.now(self.io, .awake);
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
            prof_draft += @intCast(tp0.untilNow(self.io, .awake).toNanoseconds());
            // 2) T=2 verify of [cand, d1] at positions p, p+1.
            const tp1 = std.Io.Timestamp.now(self.io, .awake);
            const ids2d = [2]i32{ cand, d1 };
            var ib2 = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{2}, .i32), std.mem.asBytes(&ids2d)));
            var dh2: zml.Buffer = undefined;
            self.e2run.run(self.io, .{ self.wbufs.embed, ib2 }, .{&dh2}, .{ .wait = false });
            ib2.deinit();
            var pa_b = try zml.Buffer.scalar(self.io, self.platform, p, .i32);
            var pb_b = try zml.Buffer.scalar(self.io, self.platform, p + 1, .i32);
            var ca: zml.Buffer = undefined;
            var sa: zml.Buffer = undefined;
            var cb: zml.Buffer = undefined;
            var sb: zml.Buffer = undefined;
            self.rarun.run(self.io, .{pa_b}, .{ &ca, &sa }, .{ .wait = false });
            self.rarun.run(self.io, .{pb_b}, .{ &cb, &sb }, .{ .wait = false });
            try self.hist.append(self.alloc, cand);
            try self.hist.append(self.alloc, d1);
            const tpp = std.Io.Timestamp.now(self.io, .awake);
            const emb_bytes = try gguf.pleEmbed(self.alloc, self.io, &self.files, self.loaded.ple_table.?, self.loaded.ple_meta.?, self.hist.items, @intCast(p), @intCast(p + 2), &self.ple_cache);
            prof_ple += @intCast(tpp.untilNow(self.io, .awake).toNanoseconds());
            defer self.alloc.free(emb_bytes);
            var demb2 = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{ 1, 2, self.cfg.hidden_size }, .f16), emb_bytes));
            var ple1: BPle = undefined;
            var ple2: BPle = undefined;
            for (0..self.cfg.num_layers) |i| {
                if (self.has_ple and i == self.ple_layer) {
                    var dple2: zml.Buffer = undefined;
                    self.p2run.run(self.io, .{ self.ple_wbufs, demb2, dh2, self.ple_conv_b }, .{ &dple2, &ple1, &ple2 }, .{ .wait = false });
                    demb2.deinit();
                    dh2.deinit();
                    dh2 = dple2;
                }
                var dout2: zml.Buffer = undefined;
                if (self.cfg.isFullAttention(i)) {
                    var s1: BFull = undefined;
                    var s2: BFull = undefined;
                    self.decRun(i, true, true).run(self.io, .{ self.decodeBufs(i), dh2, self.st.layers[i].full, ca, sa, cb, sb, pa_b }, .{ &dout2, &s1, &s2 }, .{ .wait = false });
                    st1s[i] = .{ .full = s1 };
                    st2s[i] = .{ .full = s2 };
                } else {
                    var s1: BLinear = undefined;
                    var s2: BLinear = undefined;
                    self.decRun(i, false, true).run(self.io, .{ self.decodeBufs(i), dh2, self.st.layers[i].linear }, .{ &dout2, &s1, &s2 }, .{ .wait = false });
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
            prof_verify += @intCast(tp1.untilNow(self.io, .awake).toNanoseconds());
            const tp2 = std.Io.Timestamp.now(self.io, .awake);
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
            prof_commit += @intCast(tp2.untilNow(self.io, .awake).toNanoseconds());
            prof_iters += 1;
            if (prof and prof_iters % 32 == 0) {
                const n: f64 = @floatFromInt(prof_iters);
                log.info("PROF {d} iters: draft {d:.2} ms, verify {d:.2} ms (ple {d:.2}), commit {d:.2} ms", .{
                    prof_iters,
                    @as(f64, @floatFromInt(prof_draft)) / 1e6 / n,
                    @as(f64, @floatFromInt(prof_verify)) / 1e6 / n,
                    @as(f64, @floatFromInt(prof_ple)) / 1e6 / n,
                    @as(f64, @floatFromInt(prof_commit)) / 1e6 / n,
                });
            }
            dh2.deinit(); ca.deinit(); sa.deinit(); cb.deinit(); sb.deinit(); pa_b.deinit(); pb_b.deinit();
            if (ok and d1 == IM_END) break;
        }
        self.dh_prev = dh_prev;
        self.cand = cand;
    }

    /// Whole-step speculative decode (12.5): 3 launches per iteration instead
    /// of ~50. MTP draft (1 exe) -> host argmax d1 -> whole T=2 verify (1 exe,
    /// all layers + PLE + head + MTP rows) -> accept/rollback -> catch-up (1 exe).
    fn specGenerateWS(self: *Engine, max_tokens: usize, sink: TokenSink) !void {
        std.debug.assert(self.cfg.num_layers == 40);
        var st1s: [40]BLayer = undefined;
        var st2s: [40]BLayer = undefined;
        for (0..self.cfg.num_layers) |i| {
            st1s[i] = if (self.cfg.isFullAttention(i))
                .{ .full = .{ .K = undefined, .V = undefined, .kgr = undefined, .psum = undefined } }
            else
                .{ .linear = .{ .S = undefined, .conv = undefined } };
            st2s[i] = st1s[i];
        }
        var ngen: usize = 0;
        var dh_prev = self.dh_prev.?;
        self.dh_prev = null;
        var cand = self.cand;
        const v2 = &self.ws_v2run.?;
        const md = &self.ws_mdrun.?;
        const cc = &self.ws_ccrun.?;
        while (ngen < max_tokens) {
            if (cand == IM_END or sink.stopped()) break;
            const p = self.pos_val;
            if (p + 2 > MAXLEN) break;
            // 1) MTP draft of token p+1 (embed + rope + mtp + head, one exe).
            var mib = try idsBuf(self.io, self.platform, cand);
            var mp_b = try zml.Buffer.scalar(self.io, self.platform, p, .i32);
            var mlog: zml.Buffer = undefined;
            var mst_out: BFull = undefined;
            md.run(self.io, .{ self.mtp_wbufs, self.wbufs.embed, self.wbufs.lm_head, mib, dh_prev, self.mst, mp_b }, .{ &mlog, &mst_out }, .{ .wait = true });
            mib.deinit(); mp_b.deinit();
            const msl = try mlog.toSliceAlloc(self.alloc, self.io);
            const d1 = argmaxSlice(msl.bytes[0..self.row_bytes]);
            msl.free(self.alloc);
            mlog.deinit();
            deinitFull(&self.mst);
            self.mst = mst_out;
            dh_prev.deinit();
            // 2) Whole T=2 verify of [cand, d1] at positions p, p+1 (one exe).
            const ids2d = [2]i32{ cand, d1 };
            var ib2 = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{2}, .i32), std.mem.asBytes(&ids2d)));
            var pa_b = try zml.Buffer.scalar(self.io, self.platform, p, .i32);
            var pb_b = try zml.Buffer.scalar(self.io, self.platform, p + 1, .i32);
            try self.hist.append(self.alloc, cand);
            try self.hist.append(self.alloc, d1);
            const emb_bytes = try gguf.pleEmbed(self.alloc, self.io, &self.files, self.loaded.ple_table.?, self.loaded.ple_meta.?, self.hist.items, @intCast(p), @intCast(p + 2), &self.ple_cache);
            defer self.alloc.free(emb_bytes);
            var demb2 = try zml.Buffer.fromSlice(self.io, self.platform, zml.Slice.init(.init(.{ 1, 2, self.cfg.hidden_size }, .f16), emb_bytes));
            var warr: [40]gguf.BufTree(q4.Layer) = undefined;
            var sarr: [40]BLayer = undefined;
            for (0..self.cfg.num_layers) |i| {
                warr[i] = self.decodeBufs(i);
                sarr[i] = self.st.layers[i];
            }
            var dlog2: zml.Buffer = undefined;
            var row0: zml.Buffer = undefined;
            var row1: zml.Buffer = undefined;
            var ple1: BPle = undefined;
            var ple2: BPle = undefined;
            v2.run(self.io, .{ warr, self.wbufs.embed, self.wbufs.final_mix, self.wbufs.lm_head, self.ple_wbufs, sarr, self.ple_conv_b, demb2, ib2, pa_b, pb_b }, .{ &dlog2, &row0, &row1, &st1s, &st2s, &ple1, &ple2 }, .{ .wait = true });
            ib2.deinit(); demb2.deinit();
            for (0..self.cfg.num_layers) |i| deinitLayer(&self.st.layers[i]);
            self.ple_conv_b.deinit();
            const sl2 = try dlog2.toSliceAlloc(self.alloc, self.io);
            const y1 = argmaxSlice(sl2.bytes[0..self.row_bytes]);
            const y2 = argmaxSlice(sl2.bytes[self.row_bytes .. 2 * self.row_bytes]);
            sl2.free(self.alloc);
            dlog2.deinit();
            const ok = y1 == d1;
            sink.send(cand);
            ngen += 1;
            const commit_d1 = ok and ngen < max_tokens and d1 != IM_END;
            if (commit_d1) {
                sink.send(d1);
                ngen += 1;
            }
            if (ok) {
                // 3) Catch-up MTP state for committed d1 (embed + rope + trunk).
                var cib = try idsBuf(self.io, self.platform, d1);
                var cst: BFull = undefined;
                cc.run(self.io, .{ self.mtp_wbufs, self.wbufs.embed, cib, row0, self.mst, pb_b }, .{&cst}, .{ .wait = true });
                cib.deinit();
                deinitFull(&self.mst);
                self.mst = cst;
                row0.deinit();
                dh_prev = row1;
                cand = y2;
                self.pos_val = p + 2;
                for (0..self.cfg.num_layers) |i| {
                    self.st.layers[i] = st2s[i];
                    deinitLayer(&st1s[i]);
                }
                self.ple_conv_b = ple2.conv;
                ple1.conv.deinit();
            } else {
                dh_prev = row0;
                cand = y1;
                self.pos_val = p + 1;
                for (0..self.cfg.num_layers) |i| {
                    self.st.layers[i] = st1s[i];
                    deinitLayer(&st2s[i]);
                }
                self.ple_conv_b = ple1.conv;
                ple2.conv.deinit();
                _ = self.hist.pop();
            }
            pa_b.deinit(); pb_b.deinit();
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
        try req.respond("{\"error\":\"invalid json\"}", .{ .status = .bad_request, .keep_alive = false, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
        return;
    };
    defer parsed.deinit();
    const root = parsed.value;
    if (root != .object) { try req.respond("{\"error\":\"bad request\"}", .{ .status = .bad_request, .keep_alive = false }); return; }
    const messages = if (root.object.get("messages")) |m| (if (m == .array) m.array else null) else null;
    if (messages == null) { try req.respond("{\"error\":\"messages required\"}", .{ .status = .bad_request, .keep_alive = false }); return; }
    const stream = if (root.object.get("stream")) |s| (if (s == .bool) s.bool else false) else false;
    const max_tokens: usize = if (root.object.get("max_tokens")) |mt| (if (mt == .integer and mt.integer > 0) @intCast(mt.integer) else 256) else 256;

    const prompt_ids = renderChat(alloc, tk, messages.?) catch {
        try req.respond("{\"error\":\"template render failed\"}", .{ .status = .bad_request, .keep_alive = false });
        return;
    };
    defer alloc.free(prompt_ids);

    eng.reset() catch { try req.respond("{\"error\":\"reset failed\"}", .{ .status = .internal_server_error, .keep_alive = false }); return; };
    eng.prefill(prompt_ids) catch |e| {
        const msg = if (e == error.PromptTooLong) "{\"error\":\"prompt too long for context window\"}" else "{\"error\":\"prefill failed\"}";
        try req.respond(msg, .{ .status = .bad_request, .keep_alive = false });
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
                .keep_alive = false,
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
        try req.respond(resp, .{ .status = .ok, .keep_alive = false, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
    }
}

fn handleConnection(eng: *Engine, tk: *wick.tokenizer.Gpt2, io: std.Io, alloc: std.mem.Allocator, stream: std.Io.net.Stream, api_key: ?[]const u8) !void {
    // Drop idle pre-connects / stalled clients so they cannot wedge accept.
    var pfds = [_]std.posix.pollfd{.{ .fd = stream.socket.handle, .events = std.posix.POLL.IN, .revents = 0 }};
    if ((std.posix.poll(&pfds, 30_000) catch 0) == 0) return;
    var rbuf: [16384]u8 = undefined;
    var wbuf: [16384]u8 = undefined;
    var sr = stream.reader(io, &rbuf);
    var sw = stream.writer(io, &wbuf);
    var server = std.http.Server.init(&sr.interface, &sw.interface);
    // One request per connection (responses send connection: close). The
    // engine is single-threaded and PJRT/IO are thread-affine, so an idle
    // keep-alive socket must never block accept of other clients.
    var req = server.receiveHead() catch return;
    if (api_key) |key| {
        var authed = false;
        var it = req.iterateHeaders();
        while (it.next()) |h| {
            if (!std.ascii.eqlIgnoreCase(h.name, "authorization")) continue;
            const v = std.mem.trim(u8, h.value, " ");
            if (std.mem.startsWith(u8, v, "Bearer ") and std.mem.eql(u8, v["Bearer ".len..], key)) authed = true;
        }
        if (!authed) {
            try req.respond("{\"error\":\"invalid or missing api key\"}", .{ .status = .unauthorized, .keep_alive = false, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
            return;
        }
    }
    const target = req.head.target;
    if (std.mem.eql(u8, target, "/v1/models")) {
        const mj = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"owned_by\":\"wick\"}]}";
        try req.respond(mj, .{ .status = .ok, .keep_alive = false, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
    } else if (std.mem.eql(u8, target, "/v1/chat/completions") and req.head.method == .POST) {
        var bodybuf: [4096]u8 = undefined;
        const reader = req.readerExpectContinue(&bodybuf) catch {
            try req.respond("{\"error\":\"expect header failed\"}", .{ .status = .bad_request, .keep_alive = false });
            return;
        };
        // readAllocShort handles content-length AND chunked bodies (1 MiB cap).
        const body = reader.readAllocShort(alloc, 1 << 20) catch {
            try req.respond("{\"error\":\"body read failed\"}", .{ .status = .bad_request, .keep_alive = false });
            return;
        };
        defer alloc.free(body);
        try handleChat(eng, tk, alloc, io, &req, body);
    } else {
        try req.respond("{\"error\":\"not found\"}", .{ .status = .not_found, .keep_alive = false, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
    }
}

fn serve(eng: *Engine, tk: *wick.tokenizer.Gpt2, io: std.Io, alloc: std.mem.Allocator, port: u16, api_key: ?[]const u8) !void {
    var addr = try std.Io.net.IpAddress.parse("0.0.0.0", port);
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    log.info("Wick OpenAI endpoint listening on 0.0.0.0:{d} (spec decode)", .{port});
    while (true) {
        var stream = listener.accept(io) catch |e| {
            log.err("accept: {}", .{e});
            continue;
        };
        handleConnection(eng, tk, io, alloc, stream, api_key) catch |e| log.err("connection: {}", .{e});
        stream.close(io);
    }
}

pub fn main(init: std.process.Init) !void {
    @setEvalBranchQuota(1_000_000);
    // Engine.init traces the C=256 grouped-prefill exes; the unrolled stepN
    // scan recurses deeper than the default 8MB stack. Raise RLIMIT_STACK so
    // the main-thread stack can grow during compilation (PJRT/IO are
    // thread-affine, so init must stay on the main thread).
    {
        const lim = try std.posix.getrlimit(.STACK);
        const want: u64 = @min(64 * 1024 * 1024, lim.max);
        if (lim.cur < want) try std.posix.setrlimit(.STACK, .{ .cur = want, .max = lim.max });
    }
    const alloc = init.gpa;
    const io = init.io;
    _ = &zml.bazel.runfiles;
    // WICK_PTRACE=1: allow rocprofv3 --attach under yama ptrace_scope=1.
    if (init.environ_map.get("WICK_PTRACE") != null) {
        _ = std.os.linux.prctl(0x59616d61, std.math.maxInt(usize), 0, 0, 0); // PR_SET_PTRACER_ANY
    }
    const platform = try zml.Platform.auto(alloc, io, .{});
    defer platform.deinit(alloc, io);
    log.info("platform target = {s}", .{@tagName(platform.target)});

    // Server always speculates (T=2): lm_head i8 default-on; WICK_I8=0 forces f16.
    const use_i8 = if (init.environ_map.get("WICK_I8")) |v| !std.mem.eql(u8, v, "0") else true;
    const eng = try Engine.init(alloc, io, platform, use_i8);
    eng.plePrefetch();
    defer {
        eng.deinit();
        std.heap.page_allocator.destroy(eng);
    }
    var tk = try wick.tokenizer.Gpt2.init(alloc, eng.file.tokens, eng.file.merges, eng.file.eos_id, eng.file.bos_id, eng.file.pad_id);
    defer tk.deinit();

    // WICK_PREFILL_BENCH=1: time chunked prefill (256 + 1024 tok), print tok/s,
    // exit. No quality gates — usable with WICK_NOMOE ablation to rank levers.
    if (init.environ_map.get("WICK_PREFILL_BENCH") != null) {
        const bp = [_]i32{ 760, 6511, 314, 9338, 369 };
        var p256: [256]i32 = undefined;
        for (0..51) |k| @memcpy(p256[k * 5 ..][0..5], &bp);
        @memcpy(p256[255..256], bp[0..1]);
        var p510: [510]i32 = undefined;
        for (0..102) |k| @memcpy(p510[k * 5 ..][0..5], &bp);
        // Warmup (compile/cache settle).
        try eng.reset();
        try eng.prefill(&p256);
        inline for (.{ .{ &p256, 256 }, .{ &p510, 510 } }) |case| {
            const arr = case[0];
            const n = case[1];
            var best: f64 = 1e18;
            for (0..3) |_| {
                try eng.reset();
                const t0: std.Io.Timestamp = .now(io, .awake);
                try eng.prefill(arr);
                const ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;
                if (ms < best) best = ms;
            }
            log.info("PREFILL_BENCH {d} tok: {d:.1} ms = {d:.1} tok/s", .{ n, best, @as(f64, @floatFromInt(n)) * 1000.0 / best });
        }
        std.process.exit(0);
    }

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
        // Long-prompt gate: chunked prefill must match the T=1 reference
        // path token-for-token (exercises prefillChunk + tail + MTP catchup).
        var long_prompt: [300]i32 = undefined;
        for (0..60) |k| @memcpy(long_prompt[k * 5 ..][0..5], &prompt);
        var listA: std.ArrayList(i32) = .empty;
        defer listA.deinit(alloc);
        var ctxA = CollectCtx{ .list = &listA, .alloc = alloc };
        try eng.reset();
        try eng.prefill(&long_prompt);
        try eng.specGenerate(16, TokenSink{ .ctx = &ctxA, .emit = CollectCtx.emit });
        var listB: std.ArrayList(i32) = .empty;
        defer listB.deinit(alloc);
        var ctxB = CollectCtx{ .list = &listB, .alloc = alloc };
        try eng.reset();
        try eng.prefillT1(&long_prompt);
        try eng.specGenerate(16, TokenSink{ .ctx = &ctxB, .emit = CollectCtx.emit });
        if (init.environ_map.get("WICK_AFFINE") != null or init.environ_map.get("WICK_I8WMMA") != null) {
            // Quantized grouped prefill: quant noise can flip greedy argmax,
            // so bit-exact is the wrong gate. Tolerance = token-match rate
            // vs the f16 T=1 reference (>=75%), streams logged for coherence.
            var match: usize = 0;
            for (listA.items, listB.items) |a, b| {
                if (a == b) match += 1;
            }
            log.info("affine chunked stream: {any}", .{listA.items});
            log.info("f16 T=1 stream:        {any}", .{listB.items});
            log.info("affine vs f16 token match: {d}/{d}", .{ match, listB.items.len });
            if (listA.items.len != listB.items.len or match * 4 < listB.items.len * 3) {
                log.err("FAIL: affine prefill token match < 75%", .{});
                return error.WrongToken;
            }
            log.info("OK: affine grouped prefill within tolerance (>=75% token match)", .{});

        } else if (!std.mem.eql(i32, listA.items, listB.items)) {
            log.err("FAIL: chunked prefill stream {any} != T=1 {any}", .{ listA.items, listB.items });
            return error.WrongToken;
        } else {
            log.info("OK: chunked prefill == T=1 prefill (300-token prompt, 16-token stream)", .{});
        }
        // Diverse-prompt quality probe (both modes): non-repetitive content
        // stresses expert routing. Greedy streams are chaotic, so we log the
        // first token + top logit (direct prefill readout) and both decoded
        // continuations; full-stream match is informational. In affine mode
        // the reference is f16 GROUPED (same capacity-drop), measured below.
        const aff_mode = init.environ_map.get("WICK_AFFINE") != null or init.environ_map.get("WICK_I8WMMA") != null;
        const mode_tag: []const u8 = if (init.environ_map.get("WICK_I8WMMA") != null) "i8wmma" else if (aff_mode) "affine" else "f16";
        const diverse = "The quick brown fox jumps over the lazy dog. In physics, the speed of light in vacuum is approximately 299792 kilometers per second. The theory of general relativity, published by Albert Einstein in 1915, describes gravity as the curvature of spacetime caused by mass and energy. Water boils at 100 degrees Celsius at standard atmospheric pressure, and freezes at 0 degrees. The mitochondrion is often called the powerhouse of the cell because it generates most of the chemical energy needed to power the cell's biochemical reactions. Shakespeare wrote Hamlet, Macbeth, and King Lear during the early seventeenth century. The Pacific Ocean is the largest and deepest ocean on Earth, covering more area than all of the landmasses combined. Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight. The French Revolution began in 1789 and reshaped the political landscape of Europe. A prime number is a natural number greater than 1 that has no positive divisors other than 1 and itself. The periodic table organizes chemical elements by atomic number, with rows called periods and columns called groups. Mount Everest, at 8849 meters above sea level, is the highest mountain on Earth, located in the Himalayas on the border between Nepal and China. The human brain contains roughly 86 billion neurons, each forming thousands of synaptic connections with other cells.";
        const div_ids = try tk.encodeAlloc(diverse);
        defer alloc.free(div_ids);
        if (div_ids.len < 256 or div_ids.len + 2 > MAXLEN) {
            log.err("diverse prompt length {d} outside [256, {d}]", .{ div_ids.len, MAXLEN - 2 });
            return error.BadPrompt;
        }
        const div_toks = try alloc.alloc(i32, div_ids.len);
        defer alloc.free(div_toks);
        for (div_ids, 0..) |id, j| div_toks[j] = @intCast(id);
        var listC: std.ArrayList(i32) = .empty;
        defer listC.deinit(alloc);
        var ctxC = CollectCtx{ .list = &listC, .alloc = alloc };
        try eng.reset();
        try eng.prefill(div_toks);
        const top_a = argmaxSlice(eng.last_logits);
        const lv_a = std.mem.bytesAsSlice(f32, eng.last_logits)[@intCast(top_a)];
        try eng.specGenerate(16, TokenSink{ .ctx = &ctxC, .emit = CollectCtx.emit });
        var listD: std.ArrayList(i32) = .empty;
        defer listD.deinit(alloc);
        var ctxD = CollectCtx{ .list = &listD, .alloc = alloc };
        try eng.reset();
        try eng.prefillT1(div_toks);
        const top_b = argmaxSlice(eng.last_logits);
        const lv_b = std.mem.bytesAsSlice(f32, eng.last_logits)[@intCast(top_b)];
        try eng.specGenerate(16, TokenSink{ .ctx = &ctxD, .emit = CollectCtx.emit });
        var dmatch: usize = 0;
        for (listC.items, listD.items) |a, b| {
            if (a == b) dmatch += 1;
        }
        const div_u32a = try alloc.alloc(u32, listC.items.len);
        defer alloc.free(div_u32a);
        for (listC.items, 0..) |t, j| div_u32a[j] = @intCast(t);
        const div_text_a = try tk.decodeAlloc(div_u32a);
        defer alloc.free(div_text_a);
        const div_u32b = try alloc.alloc(u32, listD.items.len);
        defer alloc.free(div_u32b);
        for (listD.items, 0..) |t, j| div_u32b[j] = @intCast(t);
        const div_text_b = try tk.decodeAlloc(div_u32b);
        defer alloc.free(div_text_b);
        log.info("diverse ({d} tok) {s} chunked continuation: {s}", .{ div_ids.len, mode_tag, div_text_a });
        log.info("diverse ({d} tok) f16 T=1 continuation: {s}", .{ div_ids.len, div_text_b });
        log.info("diverse first token: {s} chunked={d} (logit {d:.4}) f16-T1={d} (logit {d:.4}) delta={d:.4}", .{ mode_tag, top_a, lv_a, top_b, lv_b, @abs(lv_a - lv_b) });
        log.info("diverse {s} chunked vs f16-T1 stream match: {d}/{d} (greedy chaos, informational)", .{ mode_tag, dmatch, listD.items.len });
        if (aff_mode) {
            // Quality gate: top-logit closeness to f16 GROUPED on this prompt,
            // cap-matched. Grouped drops overflow assignments even in f16
            // (f16-grouped vs T1 logit delta ~0.87), so token identity is the
            // wrong gate: the argmax can flip on a near-tie (561 vs 70859)
            // with both continuations coherent. The integer-path top logit
            // matches cap-matched f16-grouped to ~0.03-0.09 (Q8 act + Q4 wt).
            //
            // References are independently measured in f16-grouped mode
            // (WICK_I8WMMA/I8DENSE off, same FUSED+QSAB+FLASH), NOT derived
            // from the integer path under test. MOE_CAP changes overflow
            // routing and shifts logits for BOTH paths, so the reference is
            // versioned by cap to keep the quantization budget independent of
            // routing changes (Astra #10). cap32 15.7109 = original baseline;
            // cap16 16.2344 = measured f16-grouped FUSED1-6+QSAB (this sprint).
            const ref_logit: f32 = switch (MOE_CAP) {
                32 => 15.7109,
                16 => 16.2344,
                else => @compileError("uncalibrated MOE_CAP for diverse f16-grouped reference"),
            };
            const delta = @abs(lv_a - ref_logit);
            if (!std.math.isFinite(lv_a) or delta >= 0.5) {
                log.err("FAIL: diverse affine top logit {d:.4} vs cap{d} f16-grouped ref {d:.4} (delta {d:.4})", .{ lv_a, MOE_CAP, ref_logit, delta });
                return error.WrongToken;
            }
            log.info("OK: diverse affine top logit {d:.4} within 0.5 of cap{d} f16-grouped ref {d:.4} (delta {d:.4})", .{ lv_a, MOE_CAP, ref_logit, delta });
        }
        // TTFT: 256-token prompt, chunked vs T=1 (chunk exes warm by now).
        var ttft_prompt: [256]i32 = undefined;
        for (0..51) |k| @memcpy(ttft_prompt[k * 5 ..][0..5], &prompt);
        @memcpy(ttft_prompt[255..256], prompt[0..1]);
        try eng.reset();
        const t1: std.Io.Timestamp = .now(io, .awake);
        try eng.prefillT1(&ttft_prompt);
        const ns_t1 = t1.untilNow(io, .awake).toNanoseconds();
        try eng.reset();
        const t2: std.Io.Timestamp = .now(io, .awake);
        try eng.prefill(&ttft_prompt);
        const ns_pc = t2.untilNow(io, .awake).toNanoseconds();
        const ms_t1 = @as(f64, @floatFromInt(ns_t1)) / 1e6;
        const ms_pc = @as(f64, @floatFromInt(ns_pc)) / 1e6;
        log.info("TTFT 256 tokens: T=1 {d:.0} ms ({d:.1} ms/tok) vs chunked {d:.0} ms ({d:.1} ms/tok) = {d:.1}x", .{ ms_t1, ms_t1 / 256.0, ms_pc, ms_pc / 256.0, ms_t1 / ms_pc });
        std.process.exit(0);
    }

    const port: u16 = if (init.environ_map.get("WICK_PORT")) |p| std.fmt.parseInt(u16, p, 10) catch 8000 else 8000;
    const api_key = init.environ_map.get("WICK_API_KEY");
    if (api_key != null) log.info("API key auth enabled (Bearer)", .{});
    try serve(eng, &tk, io, alloc, port, api_key);
}
