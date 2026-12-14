//! GGUF v3 reader + k-quant dequantizer + Qwen4-35B-A3B weight loader.
//!
//! Loads real quantized weights (unsloth UD-Q4_K_M / UD-Q8_K_XL shards) into
//! the Wick Qwen4 Model shape. Dequantization formulas are transcribed from
//! llama.cpp ggml-quants.c (q8_0, q4_K, q5_K, q6_K, iq4_xs) and verified
//! against gguf-py in bench/gguf_parity.py.
//!
//! Weights are dequantized to f16 on the host (35B params -> ~66GB, fits the
//! 124GB unified box; f32 would not) and uploaded as exe ARGUMENT buffers,
//! not MLIR constants. The traced forward converts them to f32 at use
//! (q4.convertWeights) so compute stays f32.
//!
//! GGUF layout notes: ne[0] is the fastest-varying dim, so a 2D tensor with
//! dims (In, Out) is stored row-major [Out, In] (= torch nn.Linear weight).
//! Wick dense() wants w[In, Out] -> transpose. Exceptions: token_embd
//! (H, V) is already row-major [V, H] = Wick embed; ssm_conv1d (K, conv_dim)
//! is row-major [conv_dim, K] = Wick conv_w. Fused tensors: attn_qkv_gate =
//! qkv|z, ssm_beta_alpha = b|a, hc_*_down_inject = mix_down|inject_w.
//! Skipped (out of scope): PLE n-gram tables, per_layer_token_embd, MTP
//! (blk.40 nextn.*).
const std = @import("std");
const zml = @import("zml");
const Tensor = @import("tensor.zig").Tensor;
const q4 = @import("models/qwen4.zig");
const i8wmma = @import("i8wmma.zig");

const log = std.log.scoped(.gguf);

pub const Type = enum(u32) {
    f32 = 0,
    f16 = 1,
    q8_0 = 8,
    q4_K = 12,
    q5_K = 13,
    q6_K = 14,
    iq4_xs = 23,
    iq4_nl = 20,
    bf16 = 30,
    _,
};

pub const Info = struct {
    name: []const u8,
    dims: []const i64,
    dtype: Type,
    offset: u64,

    pub fn count(self: Info) usize {
        var n: usize = 1;
        for (self.dims) |d| n *= @intCast(d);
        return n;
    }

    pub fn byteSize(self: Info) usize {
        const n = self.count();
        return switch (self.dtype) {
            .f32 => n * 4,
            .f16, .bf16 => n * 2,
            .q8_0 => n / 32 * 34,
            .q4_K => n / 256 * 144,
            .q5_K => n / 256 * 176,
            .q6_K => n / 256 * 210,
            .iq4_xs => n / 256 * 136,
            .iq4_nl => n / 32 * 18,
            else => std.debug.panic("unsupported ggml type {}", .{@intFromEnum(self.dtype)}),
        };
    }
};

// ---- header cursor ----

const Cur = struct {
    b: []const u8,
    p: usize = 0,

    fn take(self: *Cur, n: usize) []const u8 {
        if (self.p + n > self.b.len) @panic("gguf header exceeds read buffer");
        const s = self.b[self.p..][0..n];
        self.p += n;
        return s;
    }
    fn rdU8(self: *Cur) u8 { return self.take(1)[0]; }
    fn rdU16(self: *Cur) u16 { return std.mem.readInt(u16, self.take(2)[0..2], .little); }
    fn rdU32(self: *Cur) u32 { return std.mem.readInt(u32, self.take(4)[0..4], .little); }
    fn rdU64(self: *Cur) u64 { return std.mem.readInt(u64, self.take(8)[0..8], .little); }
    fn str(self: *Cur) []const u8 { return self.take(@intCast(self.rdU64())); }

    fn skipVal(self: *Cur, t: u32) void {
        switch (t) {
            0, 1, 7 => _ = self.take(1),
            2, 3 => _ = self.take(2),
            4, 5, 6 => _ = self.take(4),
            8 => _ = self.str(),
            9 => {
                const et = self.rdU32();
                const n = self.rdU64();
                for (0..@intCast(n)) |_| self.skipVal(et);
            },
            10, 11, 12 => _ = self.take(8),
            else => std.debug.panic("bad gguf metadata type {}", .{t}),
        }
    }
};

/// PLE (per-layer n-gram hash embedding) constants from GGUF metadata.
pub const PleMeta = struct {
    layer: usize = 0,
    ngram_size: usize = 0,
    heads_per_ngram: usize = 0,
    conv_kernel: usize = 0,
    eos_token_id: i32 = 0,
    image_token_id: i32 = 0,
    head_dim: usize = 0,
    n_heads: usize = 0,
    multipliers: [8]u64 = undefined,
    offsets: [64]u64 = undefined,
    vocabs: [64]u64 = undefined,
};

pub const File = struct {
    file: std.Io.File,
    header: []u8,
    infos: []Info,
    data_offset: u64,
    architecture: []const u8,
    chat_template: ?[]const u8 = null,
    tokens: []const []const u8 = &.{},
    merges: []const []const u8 = &.{},
    token_types: []const i32 = &.{},
    eos_id: ?u32 = null,
    bos_id: ?u32 = null,
    pad_id: ?u32 = null,
    ple: ?PleMeta = null,

    pub fn open(alloc: std.mem.Allocator, io: std.Io, path: []const u8) !File {
        const file = try std.Io.Dir.openFile(.cwd(), io, path, .{});
        errdefer file.close(io);
        const header = try alloc.alloc(u8, 32 * 1024 * 1024);
        errdefer alloc.free(header);
        const nread = try file.readPositionalAll(io, header, 0);
        var cur: Cur = .{ .b = header[0..nread] };
        if (cur.rdU32() != 0x46554747) return error.NotGguf;
        const ver = cur.rdU32();
        if (ver != 3) return error.UnsupportedGgufVersion;
        const nten = cur.rdU64();
        const nkv = cur.rdU64();

        var self: File = .{
            .file = file,
            .header = header,
            .infos = try alloc.alloc(Info, @intCast(nten)),
            .data_offset = 0,
            .architecture = "",
        };
        var alignment: u32 = 32;
        var ple: PleMeta = .{};
        var ple_present = false;
        for (0..@intCast(nkv)) |_| {
            const key = cur.str();
            const t = cur.rdU32();
            if (std.mem.eql(u8, key, "general.alignment")) {
                alignment = cur.rdU32();
            } else if (std.mem.eql(u8, key, "general.architecture")) {
                self.architecture = cur.str();
            } else if (std.mem.eql(u8, key, "tokenizer.chat_template")) {
                self.chat_template = cur.str();
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens")) {
                self.tokens = try readStrArray(alloc, &cur);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.merges")) {
                self.merges = try readStrArray(alloc, &cur);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.token_type")) {
                self.token_types = try readI32Array(alloc, &cur);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.eos_token_id")) {
                self.eos_id = cur.rdU32();
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.bos_token_id")) {
                self.bos_id = cur.rdU32();
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.padding_token_id")) {
                self.pad_id = cur.rdU32();
            } else if (std.mem.eql(u8, key, "qwen4exp.ple.layers")) {
                const et = cur.rdU32();
                const n = cur.rdU64();
                std.debug.assert(et == 5 and n >= 1);
                ple.layer = @intCast(cur.rdU32());
                for (1..@intCast(n)) |_| _ = cur.rdU32();
                ple_present = true;
            } else if (std.mem.eql(u8, key, "qwen4exp.ple.ngram_size")) {
                ple.ngram_size = @intCast(cur.rdU32());
            } else if (std.mem.eql(u8, key, "qwen4exp.ple.heads_per_ngram")) {
                ple.heads_per_ngram = @intCast(cur.rdU32());
            } else if (std.mem.eql(u8, key, "qwen4exp.ple.conv_kernel")) {
                ple.conv_kernel = @intCast(cur.rdU32());
            } else if (std.mem.eql(u8, key, "qwen4exp.ple.eos_token_id")) {
                ple.eos_token_id = @bitCast(cur.rdU32());
            } else if (std.mem.eql(u8, key, "qwen4exp.ple.image_token_id")) {
                ple.image_token_id = @bitCast(cur.rdU32());
            } else if (std.mem.eql(u8, key, "qwen4exp.embedding_length_per_layer_input")) {
                ple.head_dim = @intCast(cur.rdU32());
            } else if (std.mem.eql(u8, key, "qwen4exp.ple.layer_multipliers")) {
                const et = cur.rdU32();
                const n = cur.rdU64();
                std.debug.assert(et == 10 and n <= 8);
                for (0..@intCast(n)) |i| ple.multipliers[i] = cur.rdU64();
            } else if (std.mem.eql(u8, key, "qwen4exp.ple.head_offsets")) {
                const et = cur.rdU32();
                const n = cur.rdU64();
                std.debug.assert(et == 10 and n <= 64);
                for (0..@intCast(n)) |i| ple.offsets[i] = cur.rdU64();
            } else if (std.mem.eql(u8, key, "qwen4exp.ple.head_vocab_sizes")) {
                const et = cur.rdU32();
                const n = cur.rdU64();
                std.debug.assert(et == 10 and n <= 64);
                for (0..@intCast(n)) |i| ple.vocabs[i] = cur.rdU64();
            } else {
                cur.skipVal(t);
            }
        }
        if (ple_present) {
            ple.n_heads = (ple.ngram_size - 1) * ple.heads_per_ngram;
            self.ple = ple;
        }
        for (self.infos) |*info| {
            const name = cur.str();
            const nd = cur.rdU32();
            const dims = try alloc.alloc(i64, nd);
            for (dims) |*d| d.* = @intCast(cur.rdU64());
            const dt: Type = @enumFromInt(cur.rdU32());
            const off = cur.rdU64();
            info.* = .{ .name = name, .dims = dims, .dtype = dt, .offset = off };
        }
        self.data_offset = std.mem.alignForward(u64, @intCast(cur.p), @intCast(alignment));
        return self;
    }

    pub fn close(self: *File, io: std.Io) void {
        self.file.close(io);
    }

    pub fn get(self: File, name: []const u8) ?Info {
        for (self.infos) |info| {
            if (std.mem.eql(u8, info.name, name)) return info;
        }
        return null;
    }

    pub fn readRaw(self: File, io: std.Io, info: Info, buf: []u8) !void {
        std.debug.assert(buf.len <= info.byteSize());
        const n = try self.file.readPositionalAll(io, buf, self.data_offset + info.offset);
        if (n != buf.len) return error.ShortRead;
    }
};

fn readStrArray(alloc: std.mem.Allocator, cur: *Cur) ![]const []const u8 {
    const et = cur.rdU32();
    if (et != 8) return error.BadTokenizerArray;
    const n = cur.rdU64();
    const out = try alloc.alloc([]const u8, @intCast(n));
    for (out) |*s| s.* = cur.str();
    return out;
}

fn readI32Array(alloc: std.mem.Allocator, cur: *Cur) ![]const i32 {
    const et = cur.rdU32();
    if (et != 5) return error.BadTokenizerArray;
    const n = cur.rdU64();
    const out = try alloc.alloc(i32, @intCast(n));
    for (out) |*v| v.* = @bitCast(cur.rdU32());
    return out;
}

// ---- dequantization (formulas from llama.cpp ggml-quants.c) ----

fn half(raw: []const u8, off: usize) f32 {
    const bits = std.mem.readInt(u16, raw[off..][0..2], .little);
    return @floatCast(@as(f16, @bitCast(bits)));
}

fn scaleMinK4(j: usize, q: []const u8) struct { d: u8, m: u8 } {
    if (j < 4) return .{ .d = q[j] & 63, .m = q[j + 4] & 63 };
    return .{
        .d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
        .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
    };
}

const iq4nl = [16]i8{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

/// Convert Q4_K raw superblocks to the affine-int4 packed layout consumed by the
/// custom Triton GEMM (examples/q4k_gemm_probe.zig): packed 4-bit q in [0,15]
/// (consecutive element pairs per byte, low nibble = even index) + f16 scale/min
/// per 32 along the last axis. Q4_K is natively affine: w = (d*d_sub)*q - (min*m_sub);
/// this only repacks nibbles (Q4_K pairs elements l and l+32) and rounds scale/min
/// to f16. `n` = out_sc.len*32 (multiple of 256); out_q.len = n/2.
/// Sprint 12.3: pack raw Q8_0 blocks into symmetric i8 codes + f16 per-group
/// scale (LOSSLESS — extracts the exact codes/scale, no dequant/requant).
/// raw = n/32 blocks of 34B (f16 d + 32 i8 codes); out_q[n] i8, out_sc[n/32] f16.
/// Codes stay in GGUF [out, in] row-major order = i8wmma.gemmSym [N, K] layout.
pub fn q80Pack(raw: []const u8, out_q: []u8, out_sc: []f16) void {
    const NB = out_sc.len;
    for (0..NB) |b| {
        const blk = raw[b * 34 ..][0..34];
        out_sc[b] = @bitCast(std.mem.readInt(u16, blk[0..2], .little));
        for (0..32) |j| out_q[b * 32 + j] = blk[2 + j];
    }
}

pub fn q4kAffine(raw: []const u8, out_q: []u8, out_sc: []f16, out_mn: []f16) void {
    const n = out_sc.len * 32;
    std.debug.assert(n % 256 == 0);
    std.debug.assert(out_q.len == n / 2);
    std.debug.assert(out_mn.len == out_sc.len);
    std.debug.assert(raw.len == n / 256 * 144);
    @memset(out_q, 0);
    for (0..n / 256) |b| {
        const blk = raw[b * 144 ..][0..144];
        const d = half(blk, 0);
        const min = half(blk, 2);
        const scales = blk[4..16];
        const qs = blk[16..144];
        for (0..8) |kg| {
            const sm = scaleMinK4(kg, scales);
            out_sc[b * 8 + kg] = @floatCast(d * @as(f32, @floatFromInt(sm.d)));
            out_mn[b * 8 + kg] = @floatCast(min * @as(f32, @floatFromInt(sm.m)));
            const g = kg / 2;
            const hi = kg % 2;
            for (0..32) |l| {
                const byte = qs[g * 32 + l];
                const qv: u8 = if (hi == 0) byte & 0xF else byte >> 4;
                const e = b * 256 + kg * 32 + l;
                if (e % 2 == 0) out_q[e / 2] |= qv else out_q[e / 2] |= qv << 4;
            }
        }
    }
}

/// Convert Q5_K raw superblocks to affine-int5 byte codes (q in [0,31], one
/// byte per element) + f16 scale/min per 32 along the last axis. Q5_K is
/// natively affine: w = (d*d_sub)*q - (min*m_sub) with 5-bit q (nibble | high
/// bit<<4). `n` = out_sc.len*32 (multiple of 256); out_q.len = n; raw 176B/256.
pub fn q5kAffine(raw: []const u8, out_q: []u8, out_sc: []f16, out_mn: []f16) void {
    const n = out_sc.len * 32;
    std.debug.assert(n % 256 == 0);
    std.debug.assert(out_q.len == n);
    std.debug.assert(out_mn.len == out_sc.len);
    std.debug.assert(raw.len == n / 256 * 176);
    for (0..n / 256) |b| {
        const blk = raw[b * 176 ..][0..176];
        const d = half(blk, 0);
        const min = half(blk, 2);
        const scales = blk[4..16];
        const qh = blk[16..48];
        const qs = blk[48..176];
        for (0..8) |kg| {
            const sm = scaleMinK4(kg, scales);
            out_sc[b * 8 + kg] = @floatCast(d * @as(f32, @floatFromInt(sm.d)));
            out_mn[b * 8 + kg] = @floatCast(min * @as(f32, @floatFromInt(sm.m)));
            for (0..32) |l| {
                const e = kg * 32 + l;
                const low: u8 = (qs[(e / 64) * 32 + l] >> @intCast(4 * ((e / 32) % 2))) & 0xF;
                const high: u8 = (qh[l] >> @intCast(e / 32)) & 1;
                out_q[b * 256 + e] = low | (high << 4);
            }
        }
    }
}

/// IQ4_XS -> symmetric signed-byte codes + per-32 f16 scale (13.6c).
/// w = d*(ls-32) * iq4nl[nibble]; grid values fit i8 (-127..113), no min.
pub fn iq4xsSym(raw: []const u8, out_q: []u8, out_sc: []f16) void {
    const n = out_sc.len * 32;
    std.debug.assert(n % 256 == 0);
    std.debug.assert(out_q.len == n);
    std.debug.assert(raw.len == n / 256 * 136);
    for (0..n / 256) |b| {
        const blk = raw[b * 136 ..][0..136];
        const d = half(blk, 0);
        const sh = std.mem.readInt(u16, blk[2..4], .little);
        const sl = blk[4..8];
        const qs = blk[8..136];
        for (0..8) |ib| {
            const ls: i32 = @as(i32, (sl[ib / 2] >> @intCast(4 * (ib % 2))) & 0xF) |
                (@as(i32, (sh >> @intCast(2 * ib)) & 3) << 4);
            out_sc[b * 8 + ib] = @floatCast(d * @as(f32, @floatFromInt(ls - 32)));
            for (0..16) |j| {
                out_q[b * 256 + ib * 32 + j] = @bitCast(iq4nl[qs[ib * 16 + j] & 0xF]);
                out_q[b * 256 + ib * 32 + j + 16] = @bitCast(iq4nl[qs[ib * 16 + j] >> 4]);
            }
        }
    }
}

/// Q6_K -> signed byte codes + SOURCE-EXACT scales (13.6d, Astra §5):
/// q = (low4 | high2<<4) - 32 in [-32,31]; sc8 i8 per-16 subgroup scales
/// and d f16 per-256 superblock scale copied verbatim (no folding).
pub fn q6kSym(raw: []const u8, out_q: []u8, out_sc8: []u8, out_d: []f16) void {
    const n = out_d.len * 256;
    std.debug.assert(out_q.len == n);
    std.debug.assert(out_sc8.len == n / 16);
    std.debug.assert(raw.len == n / 256 * 210);
    for (0..n / 256) |b| {
        const blk = raw[b * 210 ..][0..210];
        out_d[b] = @floatCast(half(blk, 208));
        @memcpy(out_sc8[b * 16 ..][0..16], blk[192..208]);
        var ql: []const u8 = blk[0..128];
        var qh: []const u8 = blk[128..192];
        for (0..2) |g| {
            const off = b * 256 + g * 128;
            for (0..32) |l| {
                const q1: i32 = @as(i32, (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const q2: i32 = @as(i32, (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const q3: i32 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const q4v: i32 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out_q[off + l] = @bitCast(@as(i8, @intCast(q1)));
                out_q[off + l + 32] = @bitCast(@as(i8, @intCast(q2)));
                out_q[off + l + 64] = @bitCast(@as(i8, @intCast(q3)));
                out_q[off + l + 96] = @bitCast(@as(i8, @intCast(q4v)));
            }
            ql = ql[64..];
            qh = qh[32..];
        }
    }
}

/// Dequantize `info` (raw bytes) into `out` (f32, info.count() elements).
pub fn dequant(info: Info, raw: []const u8, out: []f32) void {
    dequantRange(info, raw, out, 0, out.len);
}

/// Dequantize elements [lo, hi) of `out` (block-aligned for quant types).
/// Thread-safe over disjoint ranges: each superblock is independent.
pub fn dequantRange(info: Info, raw: []const u8, out: []f32, lo: usize, hi: usize) void {
    std.debug.assert(raw.len == info.byteSize());
    switch (info.dtype) {
        .f32 => {
            for (out[lo..hi], lo..) |*o, i| o.* = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        },
        .f16 => for (out[lo..hi], lo..) |*o, i| {
            o.* = half(raw, i * 2);
        },
        .bf16 => for (out[lo..hi], lo..) |*o, i| {
            const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            o.* = @bitCast(@as(u32, bits) << 16);
        },
        .q8_0 => {
            for (lo / 32..hi / 32) |b| {
                const blk = raw[b * 34 ..][0..34];
                const d = half(blk, 0);
                for (0..32) |j| {
                    const q: i8 = @bitCast(blk[2 + j]);
                    out[b * 32 + j] = @as(f32, @floatFromInt(q)) * d;
                }
            }
        },
        .q4_K => {
            for (lo / 256..hi / 256) |b| {
                const blk = raw[b * 144 ..][0..144];
                const d = half(blk, 0);
                const min = half(blk, 2);
                const scales = blk[4..16];
                const qs = blk[16..144];
                for (0..4) |g| {
                    const j = g * 64;
                    const s1 = scaleMinK4(g * 2, scales);
                    const s2 = scaleMinK4(g * 2 + 1, scales);
                    const d1 = d * @as(f32, @floatFromInt(s1.d));
                    const m1 = min * @as(f32, @floatFromInt(s1.m));
                    const d2 = d * @as(f32, @floatFromInt(s2.d));
                    const m2 = min * @as(f32, @floatFromInt(s2.m));
                    for (0..32) |l| {
                        out[b * 256 + j + l] = d1 * @as(f32, @floatFromInt(qs[g * 32 + l] & 0xF)) - m1;
                        out[b * 256 + j + 32 + l] = d2 * @as(f32, @floatFromInt(qs[g * 32 + l] >> 4)) - m2;
                    }
                }
            }
        },
        .q5_K => {
            for (lo / 256..hi / 256) |b| {
                const blk = raw[b * 176 ..][0..176];
                const d = half(blk, 0);
                const min = half(blk, 2);
                const scales = blk[4..16];
                const qh = blk[16..48];
                const qs = blk[48..176];
                var bit1: u8 = 1;
                var bit2: u8 = 2;
                for (0..4) |g| {
                    const j = g * 64;
                    const s1 = scaleMinK4(g * 2, scales);
                    const s2 = scaleMinK4(g * 2 + 1, scales);
                    const d1 = d * @as(f32, @floatFromInt(s1.d));
                    const m1 = min * @as(f32, @floatFromInt(s1.m));
                    const d2 = d * @as(f32, @floatFromInt(s2.d));
                    const m2 = min * @as(f32, @floatFromInt(s2.m));
                    for (0..32) |l| {
                        const h1: u8 = if (qh[l] & bit1 != 0) 16 else 0;
                        const h2: u8 = if (qh[l] & bit2 != 0) 16 else 0;
                        out[b * 256 + j + l] = d1 * @as(f32, @floatFromInt((qs[g * 32 + l] & 0xF) + h1)) - m1;
                        out[b * 256 + j + 32 + l] = d2 * @as(f32, @floatFromInt((qs[g * 32 + l] >> 4) + h2)) - m2;
                    }
                    bit1 <<= 2;
                    bit2 <<= 2;
                }
            }
        },
        .q6_K => {
            for (lo / 256..hi / 256) |b| {
                const blk = raw[b * 210 ..][0..210];
                const d = half(blk, 208);
                var ql: []const u8 = blk[0..128];
                var qh: []const u8 = blk[128..192];
                var sc: []const u8 = blk[192..208];
                for (0..2) |g| {
                    const n = g * 128;
                    for (0..32) |l| {
                        const is = l / 16;
                        const q1: i32 = @as(i32, (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const q2: i32 = @as(i32, (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const q3: i32 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const q4v: i32 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        const s = struct {
                            fn f(x: u8) f32 {
                                return @floatFromInt(@as(i8, @bitCast(x)));
                            }
                        }.f;
                        out[b * 256 + n + l] = d * s(sc[is]) * @as(f32, @floatFromInt(q1));
                        out[b * 256 + n + l + 32] = d * s(sc[is + 2]) * @as(f32, @floatFromInt(q2));
                        out[b * 256 + n + l + 64] = d * s(sc[is + 4]) * @as(f32, @floatFromInt(q3));
                        out[b * 256 + n + l + 96] = d * s(sc[is + 6]) * @as(f32, @floatFromInt(q4v));
                    }
                    ql = ql[64..];
                    qh = qh[32..];
                    sc = sc[8..];
                }
            }
        },
        .iq4_xs => {
            for (lo / 256..hi / 256) |b| {
                const blk = raw[b * 136 ..][0..136];
                const d = half(blk, 0);
                const sh = std.mem.readInt(u16, blk[2..4], .little);
                const sl = blk[4..8];
                const qs = blk[8..136];
                for (0..8) |ib| {
                    const ls: i32 = @as(i32, (sl[ib / 2] >> @intCast(4 * (ib % 2))) & 0xF) |
                        (@as(i32, (sh >> @intCast(2 * ib)) & 3) << 4);
                    const dl = d * @as(f32, @floatFromInt(ls - 32));
                    for (0..16) |j| {
                        out[b * 256 + ib * 32 + j] = dl * @as(f32, @floatFromInt(iq4nl[qs[ib * 16 + j] & 0xF]));
                        out[b * 256 + ib * 32 + j + 16] = dl * @as(f32, @floatFromInt(iq4nl[qs[ib * 16 + j] >> 4]));
                    }
                }
            }
        },
        .iq4_nl => {
            for (lo / 32..hi / 32) |b| {
                const blk = raw[b * 18 ..][0..18];
                const d = half(blk, 0);
                const qs = blk[2..18];
                for (0..16) |j| {
                    out[b * 32 + j] = d * @as(f32, @floatFromInt(iq4nl[qs[j] & 0xF]));
                    out[b * 32 + j + 16] = d * @as(f32, @floatFromInt(iq4nl[qs[j] >> 4]));
                }
            }
        },
        else => std.debug.panic("unsupported ggml type {}", .{@intFromEnum(info.dtype)}),
    }
}

/// Raw bytes needed for the first `n` elements (whole superblocks).
pub fn rawPrefixSize(info: Info, n: usize) usize {
    const fake: Info = .{ .name = info.name, .dims = &.{@intCast(n)}, .dtype = info.dtype, .offset = 0 };
    return fake.byteSize();
}

/// Dequantize the first `out.len` elements (storage order) from a raw prefix.
/// `out.len` must be a whole number of quant superblocks (256, or 32 for
/// q8_0); f16/bf16/f32 accept any count.
pub fn dequantN(info: Info, raw: []const u8, out: []f32) void {
    const fake: Info = .{ .name = info.name, .dims = &.{@intCast(out.len)}, .dtype = info.dtype, .offset = 0 };
    dequant(fake, raw[0..fake.byteSize()], out);
}

// ---- Qwen4 weight loading ----

pub const Loaded = struct {
    /// Spec Model: f16 Tensor leaves (distinct specs), correct cfg/tags.
    spec: q4.Model,
    /// PLE module spec (f16 leaves), uploaded separately after the Model.
    ple: ?q4.Ple = null,
    /// PLE hash constants (from GGUF metadata) + the per-layer embedding table.
    ple_meta: ?PleMeta = null,
    ple_table: ?Info = null,
    /// MTP head spec (blk.40.nextn + QSA layer), uploaded after PLE.
    mtp: ?q4.Mtp = null,
    /// Host f16 weight data in Model leaf order, then PLE leaves (uploadTree).
    slices: []zml.Slice,
    total_bytes: usize,
    total_params: usize,
};

const load_threads = 16;

/// Split [0, total) into <=load_threads chunks (each a multiple of align_to),
/// run `worker(ctx, lo, hi)` on each in its own thread, join all.
fn parallelChunks(comptime Ctx: type, ctx: Ctx, total: usize, align_to: usize, comptime worker: fn (Ctx, usize, usize) void) void {
    const W = struct {
        fn run(c: Ctx, lo: usize, hi: usize) void {
            worker(c, lo, hi);
        }
    };
    const chunk = std.mem.alignForward(usize, (total + load_threads - 1) / load_threads, align_to);
    var threads: [load_threads]std.Thread = undefined;
    var spawned: usize = 0;
    var lo: usize = 0;
    while (lo < total) : (lo += chunk) {
        const hi = @min(lo + chunk, total);
        threads[spawned] = std.Thread.spawn(.{}, W.run, .{ ctx, lo, hi }) catch @panic("thread spawn failed");
        spawned += 1;
    }
    for (threads[0..spawned]) |th| th.join();
}

/// 13.6 expert storage policy: the native packed tensor IS the model weight;
/// f16 expert copies are reference/debug only (Astra reply_12).
const ExpertStorage = enum { reference, dual, @"packed" };

const Loader = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    files: []const File,
    slices: std.ArrayList(zml.Slice) = .empty,
    scratch: []f32,
    rawbuf: []u8,
    total_bytes: usize = 0,
    total_params: usize = 0,
    i8: bool = false,
    affine: bool = false,
    sym: bool = false,
    sym_count: usize = 0,
    aff_dense: bool = false,
    aff_count: usize = 0,
    aff_only: ?[]const u8 = null, // WICK_Q4KDENSE_ONLY: comma-sep name substrings
    exp_storage: ExpertStorage = .@"packed",
    gu_packed_only: usize = 0,
    gu5_packed_only: usize = 0,
    gu4x_packed_only: usize = 0,
    dn_packed_only: usize = 0,
    dn6_packed_only: usize = 0,
    exp_f16_bytes: usize = 0,

    fn find(self: *Loader, name: []const u8) Info {
        for (self.files) |f| {
            if (f.get(name)) |info| return info;
        }
        std.debug.panic("gguf tensor not found: {s}", .{name});
    }

    /// Dequantize named tensor into scratch (f32).
    fn deq(self: *Loader, name: []const u8) []f32 {
        const info = self.find(name);
        const n = info.count();
        std.debug.assert(n <= self.scratch.len and info.byteSize() <= self.rawbuf.len);
        self.findFile(info).readRaw(self.io, info, self.rawbuf[0..info.byteSize()]) catch |e|
            std.debug.panic("read {s}: {}", .{ name, e });
        const raw = self.rawbuf[0..info.byteSize()];
        const out = self.scratch[0..n];
        const bs: usize = switch (info.dtype) {
            .q8_0 => 32,
            .f32, .f16, .bf16 => 1,
            else => 256,
        };
        const Ctx = struct { info: Info, raw: []const u8, out: []f32 };
        const W = struct {
            fn f(c: Ctx, lo: usize, hi: usize) void {
                dequantRange(c.info, c.raw, c.out, lo, hi);
            }
        };
        parallelChunks(Ctx, .{ .info = info, .raw = raw, .out = out }, n, bs, W.f);
        return out;
    }

    fn findFile(self: *Loader, info: Info) File {
        for (self.files) |f| {
            for (f.infos) |i| {
                if (i.name.ptr == info.name.ptr) return f;
            }
        }
        unreachable;
    }

    fn emit(self: *Loader, shape: zml.Shape, bytes: []u8) !Tensor {
        std.debug.assert(bytes.len == shape.byteSize());
        try self.slices.append(self.alloc, zml.Slice.init(shape, bytes));
        self.total_bytes += bytes.len;
        self.total_params += @intCast(shape.count());
        return Tensor.init(shape.dims(), shape.dtype());
    }

    fn castF16(self: *Loader, data: []const f32) ![]u8 {
        const bytes = try self.alloc.alloc(u8, data.len * 2);
        const Ctx = struct { data: []const f32, bytes: []u8 };
        const W = struct {
            fn f(c: Ctx, lo: usize, hi: usize) void {
                for (c.data[lo..hi], lo..) |v, i| {
                    const h: f16 = @floatCast(v);
                    std.mem.writeInt(u16, c.bytes[i * 2 ..][0..2], @bitCast(h), .little);
                }
            }
        };
        parallelChunks(Ctx, .{ .data = data, .bytes = bytes }, data.len, 1, W.f);
        return bytes;
    }

    /// Finish a weight built as f16 bytes in Wick layout: emit a plain f16
    /// Tensor (QW with s=null) or, when i8 is set, quantize per output channel
    /// (reducing axis `red`) into i8 q + f16 scales. Emits q then s, matching
    /// QW declaration order so uploadTree consumes them correctly.
    fn finishQW(self: *Loader, shape: zml.Shape, bytes: []u8, red: usize, group: usize) !q4.QW {
        if (!self.i8) return .{ .q = try self.emit(shape, bytes), .s = null };
        const rank = shape.rank();
        const R: usize = @intCast(shape.dim(red));
        const count = shape.count();
        const SC = count / group;
        var qd: [8]i64 = undefined;
        var sd: [8]i64 = undefined;
        var qs: [8]usize = undefined;
        var ss: [8]usize = undefined;
        for (0..rank) |i| {
            qd[i] = shape.dim(i);
            sd[i] = if (i == red) @intCast(R / group) else qd[i];
        }
        var acc: usize = 1;
        var i = rank;
        while (i > 0) {
            i -= 1;
            qs[i] = acc;
            acc *= @intCast(qd[i]);
        }
        acc = 1;
        i = rank;
        while (i > 0) {
            i -= 1;
            ss[i] = acc;
            acc *= @intCast(sd[i]);
        }
        const redstride = qs[red];
        const groupstride = group * redstride;
        const maxabs = try self.alloc.alloc(f32, SC);
        defer self.alloc.free(maxabs);
        const Ctx = struct { bytes: []const u8, maxabs: []f32, qs: [8]usize, ss: [8]usize, sd: [8]i64, rank: usize, red: usize, redstride: usize, groupstride: usize, group: usize };
        const W = struct {
            fn f(c: Ctx, lo: usize, hi: usize) void {
                for (lo..hi) |si| {
                    var b: usize = 0;
                    for (0..c.rank) |d| {
                        const coord = (si / c.ss[d]) % @as(usize, @intCast(c.sd[d]));
                        b += coord * (if (d == c.red) c.groupstride else c.qs[d]);
                    }
                    var m: f32 = 0;
                    for (0..c.group) |r| {
                        const off = (b + r * c.redstride) * 2;
                        const h: f16 = @bitCast(std.mem.readInt(u16, c.bytes[off..][0..2], .little));
                        const a = @abs(@as(f32, h));
                        if (a > m) m = a;
                    }
                    c.maxabs[si] = m;
                }
            }
        };
        parallelChunks(Ctx, .{ .bytes = bytes, .maxabs = maxabs, .qs = qs, .ss = ss, .sd = sd, .rank = rank, .red = red, .redstride = redstride, .groupstride = groupstride, .group = group }, SC, 1, W.f);
        const s_bytes = try self.alloc.alloc(u8, SC * 2);
        const q_bytes = try self.alloc.alloc(u8, count);
        for (0..SC) |si| {
            var sc = maxabs[si] / 127.0;
            if (sc == 0) sc = 1.0;
            const hs: f16 = @floatCast(sc);
            std.mem.writeInt(u16, s_bytes[si * 2 ..][0..2], @bitCast(hs), .little);
        }
        const Ctx2 = struct { bytes: []const u8, s_bytes: []const u8, q_bytes: []u8, qs: [8]usize, ss: [8]usize, sd: [8]i64, rank: usize, red: usize, redstride: usize, groupstride: usize, group: usize };
        const W2 = struct {
            fn f(c: Ctx2, lo: usize, hi: usize) void {
                for (lo..hi) |si| {
                    var b: usize = 0;
                    for (0..c.rank) |d| {
                        const coord = (si / c.ss[d]) % @as(usize, @intCast(c.sd[d]));
                        b += coord * (if (d == c.red) c.groupstride else c.qs[d]);
                    }
                    const hs: f16 = @bitCast(std.mem.readInt(u16, c.s_bytes[si * 2 ..][0..2], .little));
                    const inv = 1.0 / @as(f32, hs);
                    for (0..c.group) |r| {
                        const idx = b + r * c.redstride;
                        const h: f16 = @bitCast(std.mem.readInt(u16, c.bytes[idx * 2 ..][0..2], .little));
                        var v = @round(@as(f32, h) * inv);
                        if (v > 127) v = 127;
                        if (v < -127) v = -127;
                        c.q_bytes[idx] = @bitCast(@as(i8, @intFromFloat(v)));
                    }
                }
            }
        };
        parallelChunks(Ctx2, .{ .bytes = bytes, .s_bytes = s_bytes, .q_bytes = q_bytes, .qs = qs, .ss = ss, .sd = sd, .rank = rank, .red = red, .redstride = redstride, .groupstride = groupstride, .group = group }, SC, 1, W2.f);
        self.alloc.free(bytes);
        const q = try self.emit(.init(qd[0..rank], .i8), q_bytes);
        const s = try self.emit(.init(sd[0..rank], .f16), s_bytes);
        return .{ .q = q, .s = s, .red = @intCast(red), .rep = @intCast(group) };
    }

    /// 1D / already-Wick-layout tensor (embed, conv1d, norms, biases).
    fn direct(self: *Loader, name: []const u8, shape: zml.Shape) !Tensor {
        const data = self.deq(name);
        std.debug.assert(data.len == shape.count());
        return self.emit(shape, try self.castF16(data));
    }

    /// ssm_a is stored as -exp(A_log) (the negative decay coefficient, see
    /// llama.cpp qwen3next `gate = softplus * ssm_a`). Wick's GDN keeps a true
    /// A_log and computes exp(A_log).neg(), so recover A_log = log(-ssm_a).
    fn aLog(self: *Loader, name: []const u8, shape: zml.Shape) !Tensor {
        const data = self.deq(name);
        std.debug.assert(data.len == shape.count());
        const tmp = try self.alloc.alloc(f32, data.len);
        defer self.alloc.free(tmp);
        for (data, 0..) |v, i| tmp[i] = @log(-v);
        return self.emit(shape, try self.castF16(tmp));
    }

    /// 2D transpose: GGUF (in, out) row-major [out, in] -> Wick [in, out].
    fn t2(self: *Loader, name: []const u8, in: i64, out: i64) !q4.QW {
        return self.t2part(name, in, out, 0, out);
    }

    /// Plain f16 Tensor transpose (weights that stay unquantized: router, PLE).
    fn t2t(self: *Loader, name: []const u8, in: i64, out: i64) !Tensor {
        return self.emit(.init(.{ in, out }, .f16), try self.t2partBytes(name, in, out, 0, out));
    }

    /// Transpose rows [off..off+rows) of a fused GGUF (in, out_total) tensor.
    fn t2part(self: *Loader, name: []const u8, in: i64, out_total: i64, off: i64, rows: i64) !q4.QW {
        // Sprint 12.3/12.8 (WICK_I8DENSE): native Q8_0 weights stay packed i8
        // (LOSSLESS — same codes+scales as the GGUF, no dequant, no requant).
        // N%64==0 -> gemmSym/gemvSym; small N<=128 (ssm b/a 32) -> gemvSymSmall
        // at decode, f16 dequant fallback at prefill. K%256==0, K>=256
        // (mix_up K=256 now native; was f16-dequant before 12.8).
        if (self.sym and (@rem(rows, 64) == 0 or rows <= 128) and in >= 256 and @rem(in, 256) == 0 and self.find(name).dtype == .q8_0) {
            const p = try self.q80packedPart(name, in, out_total, off, rows);
            self.sym_count += 1;
            return .{ .q = p.q, .s = null, .sym = .{ .sc = p.sc } };
        }
        // Sprint 13.6 (WICK_Q4KDENSE): native affine Q4_K dense — GGUF codes
        // stay packed (LOSSLESS, w=sc*q-mn per group-32), fragment-native pack,
        // i8-WMMA gemmAffP. NOT the naive per-channel i8 requant that flipped
        // greedy argmax (BENCH §10). No dequant, no transpose, no f16 weight.
        if (self.aff_dense and @rem(rows, 64) == 0 and in >= 256 and @rem(in, 256) == 0 and self.find(name).dtype == .q4_K and self.affAllowed(name)) {
            const w = try self.q4kDensePackedPart(name, in, out_total, off, rows);
            self.aff_count += 1;
            return w;
        }
        // Remaining dense projections stay f16. QW{s=null} = identity.
        return .{ .q = try self.emit(.init(.{ in, rows }, .f16), try self.t2partBytes(name, in, out_total, off, rows)), .s = null };
    }

    /// Rollout allowlist: when WICK_Q4KDENSE_ONLY is set, only names containing
    /// one of the comma-separated substrings take the native affine path.
    fn affAllowed(self: *Loader, name: []const u8) bool {
        const only = self.aff_only orelse return true;
        var it = std.mem.splitScalar(u8, only, ',');
        while (it.next()) |part| {
            if (part.len > 0 and std.mem.indexOf(u8, name, part) != null) return true;
        }
        return false;
    }

    /// Sprint 13.6: NATIVE affine Q4_K dense loading (lossless). Raw Q4_K
    /// superblocks -> q4kAffine (same conversion as the proven MoE path) ->
    /// packWeightsDense fragment-native qp. Emits qp/sc/mn in QW tree order
    /// (q, aff.sc, aff.mn); NO f16 weight materialization, NO transpose.
    fn q4kDensePackedPart(self: *Loader, name: []const u8, in: i64, out_total: i64, off: i64, rows: i64) !q4.QW {
        const info = self.find(name);
        std.debug.assert(info.dtype == .q4_K);
        std.debug.assert(info.dims.len == 2 and info.dims[0] == in and info.dims[1] == out_total);
        std.debug.assert(@rem(in, 256) == 0 and @rem(rows, 64) == 0 and off >= 0 and rows <= out_total - off);
        const K: usize = @intCast(in);
        const N: usize = @intCast(rows);
        const row_bytes = (K / 256) * 144;
        if (info.byteSize() != @as(usize, @intCast(out_total)) * row_bytes) return error.InvalidQ4KDenseShape;
        std.debug.assert(info.byteSize() <= self.rawbuf.len);
        self.findFile(info).readRaw(self.io, info, self.rawbuf[0..info.byteSize()]) catch |e|
            std.debug.panic("read {s}: {}", .{ name, e });
        const raw = self.rawbuf[0..info.byteSize()];
        const part = raw[@as(usize, @intCast(off)) * row_bytes ..][0 .. N * row_bytes];
        const n = N * K;
        const q = try self.alloc.alloc(u8, n / 2);
        defer self.alloc.free(q);
        const sc = try self.alloc.alloc(f16, n / 32);
        defer self.alloc.free(sc);
        const mn = try self.alloc.alloc(f16, n / 32);
        defer self.alloc.free(mn);
        q4kAffine(part, q, sc, mn);
        const qp = try self.alloc.alloc(u8, n / 2);
        errdefer self.alloc.free(qp);
        i8wmma.packWeightsDense(qp, q, N, K);
        const sc_bytes = try self.alloc.dupe(u8, std.mem.sliceAsBytes(sc));
        errdefer self.alloc.free(sc_bytes);
        const mn_bytes = try self.alloc.dupe(u8, std.mem.sliceAsBytes(mn));
        errdefer self.alloc.free(mn_bytes);
        const G = @divExact(in, 32);
        const qpt = try self.emit(.init(.{ @divExact(rows, 64), G, 4, 1, 16, 16 }, .u8), qp);
        const sct = try self.emit(.init(.{ rows, G }, .f16), sc_bytes);
        const mnt = try self.emit(.init(.{ rows, G }, .f16), mn_bytes);
        return .{ .q = qpt, .s = null, .aff = .{ .sc = sct, .mn = mnt } };
    }

    /// Quantizing full transpose (lm_head only: per-channel i8 is bit-exact
    /// on GREEDY32 and saves ~0.5GB, speed-neutral).
    fn t2q(self: *Loader, name: []const u8, in: i64, out: i64) !q4.QW {
        return self.finishQW(.init(.{ in, out }, .f16), try self.t2partBytes(name, in, out, 0, out), 0, @intCast(in));
    }

    /// Sprint 12.3: NATIVE Q8_0 packed loading (lossless — no dequant, no
    /// requant). Extracts raw i8 codes + f16 per-group-of-32 scale directly
    /// from the GGUF Q8_0 blocks. Keeps GGUF [out, in] row-major order, which
    /// is exactly i8wmma.gemmSym's [N, K] weight layout (group-of-32 along
    /// in=K), so NO transpose. Returns {q[out,in] i8, sc[out,in/32] f16}.
    fn q80packedPart(self: *Loader, name: []const u8, in: i64, out_total: i64, off: i64, rows: i64) !struct { q: Tensor, sc: Tensor } {
        const info = self.find(name);
        std.debug.assert(info.dtype == .q8_0);
        std.debug.assert(info.dims.len == 2 and info.dims[0] == in and info.dims[1] == out_total and @mod(in, 32) == 0);
        std.debug.assert(info.byteSize() <= self.rawbuf.len);
        self.findFile(info).readRaw(self.io, info, self.rawbuf[0..info.byteSize()]) catch |e|
            std.debug.panic("read {s}: {}", .{ name, e });
        const raw = self.rawbuf[0..info.byteSize()];
        const G = @divTrunc(in, 32);
        const n: usize = @intCast(rows * in);
        const NB: usize = @intCast(rows * G);
        const q_bytes = try self.alloc.alloc(u8, n);
        const sc_f16 = try self.alloc.alloc(f16, NB);
        // Q8_0 blocks are per-row along in: row range = contiguous block range.
        q80Pack(raw[@as(usize, @intCast(off * G)) * 34 ..][0 .. NB * 34], q_bytes, sc_f16);
        const sc_bytes = try self.alloc.dupe(u8, std.mem.sliceAsBytes(sc_f16));
        self.alloc.free(sc_f16);
        const q = try self.emit(.init(.{ rows, in }, .i8), q_bytes);
        const sc = try self.emit(.init(.{ rows, G }, .f16), sc_bytes);
        return .{ .q = q, .sc = sc };
    }

    /// Plain f16 Tensor partial transpose (inject_w stays unquantized).
    fn t2partT(self: *Loader, name: []const u8, in: i64, out_total: i64, off: i64, rows: i64) !Tensor {
        return self.emit(.init(.{ in, rows }, .f16), try self.t2partBytes(name, in, out_total, off, rows));
    }

    /// Sprint 12.8: inject_w as native packed Q8_0 QW (lossless) when sym;
    /// else f16 QW in [in, rows] layout. dense() dispatches both.
    fn t2partTQW(self: *Loader, name: []const u8, in: i64, out_total: i64, off: i64, rows: i64) !q4.QW {
        if (self.sym and self.find(name).dtype == .q8_0 and @mod(in, 256) == 0) {
            const p = try self.q80packedPart(name, in, out_total, off, rows);
            self.sym_count += 1;
            return .{ .q = p.q, .s = null, .sym = .{ .sc = p.sc } };
        }
        return .{ .q = try self.emit(.init(.{ in, rows }, .f16), try self.t2partBytes(name, in, out_total, off, rows)), .s = null };
    }

    /// Transposed f16 bytes in Wick [in, rows] layout, without emitting.
    fn t2partBytes(self: *Loader, name: []const u8, in: i64, out_total: i64, off: i64, rows: i64) ![]u8 {
        const info = self.find(name);
        std.debug.assert(info.dims.len == 2 and info.dims[0] == in and info.dims[1] == out_total);
        const data = self.deq(name);
        const bytes = try self.alloc.alloc(u8, @intCast(in * rows * 2));
        const Ctx = struct { data: []const f32, bytes: []u8, in: i64, off: i64, rows: i64 };
        const W = struct {
            fn f(c: Ctx, lo: usize, hi: usize) void {
                for (lo..hi) |i| {
                    for (0..@intCast(c.rows)) |j| {
                        const v = c.data[@intCast((c.off + @as(i64, @intCast(j))) * c.in + @as(i64, @intCast(i)))];
                        const h: f16 = @floatCast(v);
                        std.mem.writeInt(u16, c.bytes[(i * @as(usize, @intCast(c.rows)) + j) * 2 ..][0..2], @bitCast(h), .little);
                    }
                }
            }
        };
        parallelChunks(Ctx, .{ .data = data, .bytes = bytes, .in = in, .off = off, .rows = rows }, @intCast(in), 1, W.f);
        return bytes;
    }

    /// Concat two transposed 2D tensors along the output axis (indexer q|k).
    fn t2cat(self: *Loader, na: []const u8, nb: []const u8, in: i64, oa: i64, ob: i64) !q4.QW {
        return .{ .q = try self.emit(.init(.{ in, oa + ob }, .f16), try self.t2catBytes(na, nb, in, oa, ob)), .s = null };
    }

    fn t2catBytes(self: *Loader, na: []const u8, nb: []const u8, in: i64, oa: i64, ob: i64) ![]u8 {
        const da = self.deq(na);
        const ba = try self.castF16Transpose(da, in, oa);
        const db = self.deq(nb);
        const bb = try self.castF16Transpose(db, in, ob);
        defer self.alloc.free(ba);
        defer self.alloc.free(bb);
        const out = oa + ob;
        const bytes = try self.alloc.alloc(u8, @intCast(in * out * 2));
        for (0..@intCast(in)) |i| {
            const row: usize = @intCast(out);
            @memcpy(bytes[i * row * 2 ..][0..@intCast(oa * 2)], ba[i * @as(usize, @intCast(oa)) * 2 ..][0..@intCast(oa * 2)]);
            @memcpy(bytes[(i * row + @as(usize, @intCast(oa))) * 2 ..][0..@intCast(ob * 2)], bb[i * @as(usize, @intCast(ob)) * 2 ..][0..@intCast(ob * 2)]);
        }
        return bytes;
    }

    fn castF16Transpose(self: *Loader, data: []const f32, in: i64, out: i64) ![]u8 {
        const bytes = try self.alloc.alloc(u8, @intCast(in * out * 2));
        for (0..@intCast(in)) |i| {
            for (0..@intCast(out)) |j| {
                const v = data[@intCast(@as(i64, @intCast(j)) * in + @as(i64, @intCast(i)))];
                const h: f16 = @floatCast(v);
                std.mem.writeInt(u16, bytes[(i * @as(usize, @intCast(out)) + j) * 2 ..][0..2], @bitCast(h), .little);
            }
        }
        return bytes;
    }

    /// Affine-int4 packed gate_up host bytes (11.9): q [E,2I,H/2] i8 codes
    /// 0..15, sc/mn f16 [E,2I,H/32]. Emitted after the MoE literal so slice
    /// order matches MoE declaration order (gu_q/gu_sc/gu_mn are last).
    const AffPack = struct { q: []u8, sc: []u8, mn: []u8 };

    /// Affine-int4 pack of one Q4_K expert tensor [E,I,H].
    fn affPackOne(self: *Loader, info: Info, n: usize) !struct { q: []u8, sc: []u8, mn: []u8 } {
        const raw = try self.alloc.alloc(u8, info.byteSize());
        defer self.alloc.free(raw);
        self.findFile(info).readRaw(self.io, info, raw) catch |e|
            std.debug.panic("read {s}: {}", .{ info.name, e });
        const q = try self.alloc.alloc(u8, n / 2);
        const sc = try self.alloc.alloc(f16, n / 32);
        defer self.alloc.free(sc);
        const mn = try self.alloc.alloc(f16, n / 32);
        defer self.alloc.free(mn);
        q4kAffine(raw, q, sc, mn);
        // sc/mn must be u8-owned: uploadTree frees slice bytes as []u8.
        return .{ .q = q, .sc = try self.alloc.dupe(u8, std.mem.sliceAsBytes(sc)), .mn = try self.alloc.dupe(u8, std.mem.sliceAsBytes(mn)) };
    }


    /// 13.3b: repack gu Q4 bytes [E,2I,K/2] -> fragment-native [E,I/64,G,4,2,16,16].
    fn guQpBytes(self: *Loader, q: []const u8, E: i64, I: i64, H: i64) ![]u8 {
        const per_e: usize = @intCast(@divExact(I, 64) * @divExact(H, 32) * 2048);
        const src_e: usize = @intCast(2 * I * @divExact(H, 2));
        const out = try self.alloc.alloc(u8, @as(usize, @intCast(E)) * per_e);
        const Ctx = struct { q: []const u8, out: []u8, I: usize, K: usize, per_e: usize, src_e: usize };
        const W = struct {
            fn f(c: Ctx, elo: usize, ehi: usize) void {
                for (elo..ehi) |e| {
                    i8wmma.packWeightsExpert(c.out[e * c.per_e ..][0..c.per_e], c.q[e * c.src_e ..][0..c.src_e], c.I, c.K);
                }
            }
        };
        parallelChunks(Ctx, .{ .q = q, .out = out, .I = @intCast(I), .K = @intCast(H), .per_e = per_e, .src_e = src_e }, @intCast(E), 1, W.f);
        return out;
    }

    /// Affine-int5 pack of one Q5_K expert tensor (byte codes, no transpose).
    fn affPackOne5(self: *Loader, info: Info, n: usize) !struct { q: []u8, sc: []u8, mn: []u8 } {
        const raw = try self.alloc.alloc(u8, info.byteSize());
        defer self.alloc.free(raw);
        self.findFile(info).readRaw(self.io, info, raw) catch |e|
            std.debug.panic("read {s}: {}", .{ info.name, e });
        const q = try self.alloc.alloc(u8, n);
        const sc = try self.alloc.alloc(f16, n / 32);
        defer self.alloc.free(sc);
        const mn = try self.alloc.alloc(f16, n / 32);
        defer self.alloc.free(mn);
        q5kAffine(raw, q, sc, mn);
        return .{ .q = q, .sc = try self.alloc.dupe(u8, std.mem.sliceAsBytes(sc)), .mn = try self.alloc.dupe(u8, std.mem.sliceAsBytes(mn)) };
    }

    /// Symmetric pack (13.6c): signed byte codes + f16 scale, no min.
    const SymPack = struct { q: []u8, sc: []u8 };

    /// IQ4_XS symmetric pack of one expert tensor (byte codes, no transpose).
    fn affPackOne4x(self: *Loader, info: Info, n: usize) !SymPack {
        const raw = try self.alloc.alloc(u8, info.byteSize());
        defer self.alloc.free(raw);
        self.findFile(info).readRaw(self.io, info, raw) catch |e|
            std.debug.panic("read {s}: {}", .{ info.name, e });
        const q = try self.alloc.alloc(u8, n);
        const sc = try self.alloc.alloc(f16, n / 32);
        defer self.alloc.free(sc);
        iq4xsSym(raw, q, sc);
        return .{ .q = q, .sc = try self.alloc.dupe(u8, std.mem.sliceAsBytes(sc)) };
    }

    /// Q6_K source-exact pack (13.6d): codes + i8 subgroup scales + f16 d.
    const SymPack6 = struct { q: []u8, sc8: []u8, d: []u8 };

    fn affPackOne6(self: *Loader, info: Info, n: usize) !SymPack6 {
        const raw = try self.alloc.alloc(u8, info.byteSize());
        defer self.alloc.free(raw);
        self.findFile(info).readRaw(self.io, info, raw) catch |e|
            std.debug.panic("read {s}: {}", .{ info.name, e });
        const q = try self.alloc.alloc(u8, n);
        const sc8 = try self.alloc.alloc(u8, n / 16);
        const d = try self.alloc.alloc(f16, n / 256);
        defer self.alloc.free(d);
        q6kSym(raw, q, sc8, d);
        return .{ .q = q, .sc8 = sc8, .d = try self.alloc.dupe(u8, std.mem.sliceAsBytes(d)) };
    }

    /// Fused gate|up experts: GGUF (H, I, E) each -> Wick [E, H, 2I].
    /// 13.6: the packed affine-int4 [E,2I,H] representation IS the weight when
    /// both tensors are Q4_K; the f16 copy is emitted only per exp_storage
    /// (reference/dual). Returns null when no f16 reference was emitted.
    fn expertsGU(self: *Loader, ng: []const u8, nu: []const u8, E: i64, H: i64, I: i64, aff: *?AffPack, aff5: *?AffPack, aff4x: *?SymPack) !?q4.QW {
        aff.* = null;
        aff5.* = null;
        aff4x.* = null;
        const n: usize = @intCast(E * H * I);
        const ig = self.find(ng);
        const iu = self.find(nu);
        const q4both = ig.dtype == .q4_K and iu.dtype == .q4_K;
        const q5both = ig.dtype == .q5_K and iu.dtype == .q5_K;
        const iq4both = ig.dtype == .iq4_xs and iu.dtype == .iq4_xs;
        const emit_packed = q4both and self.exp_storage != .reference;
        const emit_packed5 = q5both and self.exp_storage != .reference;
        const emit_packed4x = iq4both and self.exp_storage != .reference;
        const emit_ref = !(emit_packed or emit_packed5 or emit_packed4x) or self.exp_storage == .dual;
        if (emit_packed4x) {
            // IQ4_XS signed byte codes (13.6c): same interleave, no min.
            const ag = try self.affPackOne4x(ig, n);
            const au = try self.affPackOne4x(iu, n);
            const qp = try self.alloc.alloc(u8, n * 2); // E*2I*H
            const sp = try self.alloc.alloc(u8, n / 8); // E*2I*H/32 f16 elems * 2B
            const qb: usize = @intCast(I * H);
            const sb: usize = @intCast(@divTrunc(I * H, 16));
            for (0..@intCast(E)) |e| {
                @memcpy(qp[e * 2 * qb ..][0..qb], ag.q[e * qb ..][0..qb]);
                @memcpy(qp[e * 2 * qb + qb ..][0..qb], au.q[e * qb ..][0..qb]);
                @memcpy(sp[e * 2 * sb ..][0..sb], ag.sc[e * sb ..][0..sb]);
                @memcpy(sp[e * 2 * sb + sb ..][0..sb], au.sc[e * sb ..][0..sb]);
            }
            self.alloc.free(ag.q);
            self.alloc.free(ag.sc);
            self.alloc.free(au.q);
            self.alloc.free(au.sc);
            aff4x.* = .{ .q = qp, .sc = sp };
        }
        if (emit_packed5) {
            // Q5_K byte codes (13.6b): same interleave as Q4_K, 1 B/code.
            const ag = try self.affPackOne5(ig, n);
            const au = try self.affPackOne5(iu, n);
            const qp = try self.alloc.alloc(u8, n * 2); // E*2I*H
            const sp = try self.alloc.alloc(u8, n / 8); // E*2I*H/32 f16 elems * 2B
            const mp = try self.alloc.alloc(u8, n / 8);
            const qb: usize = @intCast(I * H);
            const sb: usize = @intCast(@divTrunc(I * H, 16));
            for (0..@intCast(E)) |e| {
                @memcpy(qp[e * 2 * qb ..][0..qb], ag.q[e * qb ..][0..qb]);
                @memcpy(qp[e * 2 * qb + qb ..][0..qb], au.q[e * qb ..][0..qb]);
                @memcpy(sp[e * 2 * sb ..][0..sb], ag.sc[e * sb ..][0..sb]);
                @memcpy(sp[e * 2 * sb + sb ..][0..sb], au.sc[e * sb ..][0..sb]);
                @memcpy(mp[e * 2 * sb ..][0..sb], ag.mn[e * sb ..][0..sb]);
                @memcpy(mp[e * 2 * sb + sb ..][0..sb], au.mn[e * sb ..][0..sb]);
            }
            self.alloc.free(ag.q);
            self.alloc.free(ag.sc);
            self.alloc.free(ag.mn);
            self.alloc.free(au.q);
            self.alloc.free(au.sc);
            self.alloc.free(au.mn);
            aff5.* = .{ .q = qp, .sc = sp, .mn = mp };
        }
        if (emit_packed) {
            const ag = try self.affPackOne(ig, n);
            const au = try self.affPackOne(iu, n);
            const qp = try self.alloc.alloc(u8, n); // E*2I*H/2
            const sp = try self.alloc.alloc(u8, n / 8); // E*2I*H/32*2
            const mp = try self.alloc.alloc(u8, n / 8);
            const qb: usize = @intCast(@divTrunc(I * H, 2));
            const sb: usize = @intCast(@divTrunc(I * H, 16));
            for (0..@intCast(E)) |e| {
                @memcpy(qp[e * 2 * qb ..][0..qb], ag.q[e * qb ..][0..qb]);
                @memcpy(qp[e * 2 * qb + qb ..][0..qb], au.q[e * qb ..][0..qb]);
                @memcpy(sp[e * 2 * sb ..][0..sb], ag.sc[e * sb ..][0..sb]);
                @memcpy(sp[e * 2 * sb + sb ..][0..sb], au.sc[e * sb ..][0..sb]);
                @memcpy(mp[e * 2 * sb ..][0..sb], ag.mn[e * sb ..][0..sb]);
                @memcpy(mp[e * 2 * sb + sb ..][0..sb], au.mn[e * sb ..][0..sb]);
            }
            self.alloc.free(ag.q);
            self.alloc.free(ag.sc);
            self.alloc.free(ag.mn);
            self.alloc.free(au.q);
            self.alloc.free(au.sc);
            self.alloc.free(au.mn);
            aff.* = .{ .q = qp, .sc = sp, .mn = mp };
        }
        if (!emit_ref) {
            if (emit_packed4x) self.gu4x_packed_only += 1 else if (emit_packed5) self.gu5_packed_only += 1 else self.gu_packed_only += 1;
            return null;
        }
        self.exp_f16_bytes += n * 4;
        const dg = self.deq(ng);
        const bg = try self.castF16(dg[0..n]);
        defer self.alloc.free(bg);
        const du = self.deq(nu);
        const bu = try self.castF16(du[0..n]);
        defer self.alloc.free(bu);
        const bytes = try self.alloc.alloc(u8, n * 4);
        const Ctx = struct { bg: []const u8, bu: []const u8, bytes: []u8, h: usize, i: usize };
        const W = struct {
            fn f(c: Ctx, elo: usize, ehi: usize) void {
                const h = c.h;
                const i = c.i;
                for (elo..ehi) |ei| {
                    const sb = ei * h * i;
                    const db = ei * h * 2 * i;
                    var hb: usize = 0;
                    while (hb < h) : (hb += 32) {
                        var ib: usize = 0;
                        while (ib < i) : (ib += 32) {
                            for (ib..@min(ib + 32, i)) |ii| {
                                for (hb..@min(hb + 32, h)) |hi| {
                                    const src = (sb + ii * h + hi) * 2;
                                    const dst = (db + hi * 2 * i + ii) * 2;
                                    @memcpy(c.bytes[dst..][0..2], c.bg[src..][0..2]);
                                    @memcpy(c.bytes[dst + i * 2 ..][0..2], c.bu[src..][0..2]);
                                }
                            }
                        }
                    }
                }
            }
        };
        parallelChunks(Ctx, .{ .bg = bg, .bu = bu, .bytes = bytes, .h = @intCast(H), .i = @intCast(I) }, @intCast(E), 1, W.f);
        return .{ .q = try self.emit(.init(.{ E, H, 2 * I }, .f16), bytes), .s = null };
    }

    /// Down experts: GGUF (I, H, E) -> Wick [E, I, H].
    /// 13.6: packed affine-int5 IS the weight for Q5_K; f16 copy per exp_storage.
    fn expertsDown(self: *Loader, name: []const u8, E: i64, I: i64, H: i64, aff: *?AffPack, aff6: *?SymPack6) !?q4.QW {
        aff.* = null;
        aff6.* = null;
        const id = self.find(name);
        const emit_packed = id.dtype == .q5_K and self.exp_storage != .reference;
        const emit_packed6 = id.dtype == .q6_K and self.exp_storage != .reference;
        const emit_ref = !(emit_packed or emit_packed6) or self.exp_storage == .dual;
        if (emit_packed) {
            const n: usize = @intCast(E * I * H);
            const a = try self.affPackOne5(id, n);
            aff.* = .{ .q = a.q, .sc = a.sc, .mn = a.mn };
        }
        if (emit_packed6) {
            const n: usize = @intCast(E * I * H);
            aff6.* = try self.affPackOne6(id, n);
        }
        if (!emit_ref) {
            if (emit_packed6) self.dn6_packed_only += 1 else self.dn_packed_only += 1;
            return null;
        }
        self.exp_f16_bytes += @intCast(E * I * H * 2);
        const data = self.deq(name);
        const bytes = try self.alloc.alloc(u8, data.len * 2);
        const Ctx = struct { data: []const f32, bytes: []u8, h: usize, i: usize };
        const W = struct {
            fn f(c: Ctx, elo: usize, ehi: usize) void {
                const h = c.h;
                const i = c.i;
                for (elo..ehi) |ei| {
                    const sb = ei * h * i;
                    const db = ei * i * h;
                    var hb: usize = 0;
                    while (hb < h) : (hb += 32) {
                        var ib: usize = 0;
                        while (ib < i) : (ib += 32) {
                            for (ib..@min(ib + 32, i)) |ii| {
                                for (hb..@min(hb + 32, h)) |hi| {
                                    const v = c.data[sb + hi * i + ii];
                                    const hv: f16 = @floatCast(v);
                                    std.mem.writeInt(u16, c.bytes[(db + ii * h + hi) * 2 ..][0..2], @bitCast(hv), .little);
                                }
                            }
                        }
                    }
                }
            }
        };
        parallelChunks(Ctx, .{ .data = data, .bytes = bytes, .h = @intCast(H), .i = @intCast(I) }, @intCast(E), 1, W.f);
        return .{ .q = try self.emit(.init(.{ E, I, H }, .f16), bytes), .s = null };
    }
};

/// Load a full Qwen4-35B-A3B from GGUF shards (skips PLE / MTP / n-gram).
pub fn loadQwen4(alloc: std.mem.Allocator, io: std.Io, files: []const File, cfg: q4.Config, use_i8: bool) !Loaded {
    const H = cfg.hidden_size;
    const V = cfg.vocab_size;
    const E = cfg.num_experts;
    const I = cfg.moe_intermediate_size;
    const Is = cfg.shared_expert_intermediate_size;
    const hc = cfg.hc_count;
    const lr = cfg.hc_lowrank;
    const nk = cfg.linear_num_key_heads;
    const nv = cfg.linear_num_value_heads;
    const dk = cfg.linear_key_head_dim;
    const dv = cfg.linear_value_head_dim;
    const key_dim = nk * dk;
    const value_dim = nv * dv;
    const conv_dim = 2 * key_dim + value_dim;
    const K = cfg.linear_conv_kernel_dim;
    const heads = cfg.num_attention_heads;
    const kv = cfg.num_key_value_heads;
    const hd = cfg.head_dim;
    const nq = cfg.indexer_n_heads;
    const idh = cfg.indexer_head_dim;

    var ld: Loader = .{
        .alloc = alloc,
        .io = io,
        .files = files,
        .i8 = use_i8,
        .affine = std.c.getenv("WICK_AFFINE") != null or std.c.getenv("WICK_I8WMMA") != null,
        .sym = std.c.getenv("WICK_I8DENSE") != null,
        .aff_dense = std.c.getenv("WICK_Q4KDENSE") != null,
        .aff_only = if (std.c.getenv("WICK_Q4KDENSE_ONLY")) |z| std.mem.span(z) else null,
        .exp_storage = if (std.c.getenv("WICK_EXPERT_STORAGE")) |z| std.meta.stringToEnum(ExpertStorage, std.mem.span(z)) orelse @panic("WICK_EXPERT_STORAGE must be reference|dual|packed") else .@"packed",
        .scratch = try alloc.alloc(f32, @intCast(V * H)),
        .rawbuf = try alloc.alloc(u8, @intCast(@divTrunc(V * H, 32) * 34 + 4096)),
    };
    defer alloc.free(ld.scratch);
    defer alloc.free(ld.rawbuf);

    var m: q4.Model = undefined;
    m.cfg = cfg;
    // Emission order MUST match declaration order, because uploadTree and the
    // zml flatten consume leaves in declaration order:
    //   Model: embed, layers, final_mix, lm_head
    //   Layer: mixer, moe, attn_hc, mlp_hc
    m.embed = try ld.direct("token_embd.weight", .init(.{ V, H }, .f16));
    const layers = try alloc.alloc(q4.Layer, cfg.num_layers);
    var namebuf: [128]u8 = undefined;
    for (layers, 0..) |*layer, li| {
        const p = try std.fmt.bufPrint(&namebuf, "blk.{d}.", .{li});
        const N = struct {
            fn f(buf: []u8, prefix: []const u8, suffix: []const u8) []const u8 {
                const r = std.fmt.bufPrint(buf, "{s}{s}", .{ prefix, suffix }) catch @panic("name too long");
                return r;
            }
        }.f;
        var nb2: [128]u8 = undefined;
        var nb3: [128]u8 = undefined;
        if (cfg.isFullAttention(li)) {
            layer.mixer = .{ .full = .{
                .q_proj = try ld.t2(N(&nb2, p, "attn_q.weight"), H, heads * 2 * hd),
                .k_proj = try ld.t2(N(&nb2, p, "attn_k.weight"), H, kv * hd),
                .v_proj = try ld.t2(N(&nb2, p, "attn_v.weight"), H, kv * hd),
                .o_proj = try ld.t2(N(&nb2, p, "attn_output.weight"), heads * hd, H),
                .q_norm_w = try ld.direct(N(&nb2, p, "attn_q_norm.weight"), .init(.{hd}, .f16)),
                .k_norm_w = try ld.direct(N(&nb2, p, "attn_k_norm.weight"), .init(.{hd}, .f16)),
                .indexer = .{
                    .qk_proj = try ld.t2cat(N(&nb2, p, "indexer.q_proj.weight"), N(&nb3, p, "indexer.k_proj.weight"), H, nq * idh, idh),
                    .q_norm_w = try ld.direct(N(&nb2, p, "indexer.q_norm.weight"), .init(.{idh}, .f16)),
                    .k_norm_w = try ld.direct(N(&nb2, p, "indexer.k_norm.weight"), .init(.{idh}, .f16)),
                },
            } };
        } else {
            layer.mixer = .{ .linear = .{
                .in_proj_qkv = try ld.t2part(N(&nb2, p, "attn_qkv_gate.weight"), H, conv_dim + value_dim, 0, conv_dim),
                .in_proj_z = try ld.t2part(N(&nb2, p, "attn_qkv_gate.weight"), H, conv_dim + value_dim, conv_dim, value_dim),
                .in_proj_b = try ld.t2part(N(&nb2, p, "ssm_beta_alpha.weight"), H, 2 * nv, 0, nv),
                .in_proj_a = try ld.t2part(N(&nb2, p, "ssm_beta_alpha.weight"), H, 2 * nv, nv, nv),
                .conv_w = try ld.direct(N(&nb2, p, "ssm_conv1d.weight"), .init(.{ conv_dim, K }, .f16)),
                .dt_bias = try ld.direct(N(&nb2, p, "ssm_dt.bias"), .init(.{nv}, .f16)),
                .A_log = try ld.aLog(N(&nb2, p, "ssm_a"), .init(.{nv}, .f16)),
                .norm_w = try ld.direct(N(&nb2, p, "ssm_norm.weight"), .init(.{dv}, .f16)),
                .out_proj = try ld.t2(N(&nb2, p, "ssm_out.weight"), value_dim, H),
            } };
        }
        var guaff: ?Loader.AffPack = null;
        var guaff5: ?Loader.AffPack = null;
        var guaff4x: ?Loader.SymPack = null;
        var dnaff: ?Loader.AffPack = null;
        var dnaff6: ?Loader.SymPack6 = null;
        layer.moe = .{
            .router_w = try ld.t2t(N(&nb2, p, "ffn_gate_inp.weight"), H, E),
            .gate_up = try ld.expertsGU(N(&nb2, p, "ffn_gate_exps.weight"), N(&nb3, p, "ffn_up_exps.weight"), E, H, I, &guaff, &guaff5, &guaff4x),
            .down = try ld.expertsDown(N(&nb2, p, "ffn_down_exps.weight"), E, I, H, &dnaff, &dnaff6),
            .shared_gate = try ld.t2(N(&nb2, p, "ffn_gate_shexp.weight"), H, Is),
            .shared_up = try ld.t2(N(&nb2, p, "ffn_up_shexp.weight"), H, Is),
            .shared_down = try ld.t2(N(&nb2, p, "ffn_down_shexp.weight"), Is, H),
            .shared_gate_w = try ld.direct(N(&nb2, p, "ffn_gate_inp_shexp.weight"), .init(.{ H, 1 }, .f16)),
        };
        if (guaff) |a| {
            layer.moe.gu_q = try ld.emit(.init(.{ E, 2 * I, @divExact(H, 2) }, .i8), a.q);
            layer.moe.gu_sc = try ld.emit(.init(.{ E, 2 * I, @divExact(H, 32) }, .f16), a.sc);
            layer.moe.gu_mn = try ld.emit(.init(.{ E, 2 * I, @divExact(H, 32) }, .f16), a.mn);
            layer.moe.gu_qp = try ld.emit(.init(.{ E, @divExact(I, 64), @divExact(H, 32), 4, 2, 16, 16 }, .i8), try ld.guQpBytes(a.q, E, I, H));
        }
        if (guaff5) |a| {
            layer.moe.gu5_q = try ld.emit(.init(.{ E, 2 * I, H }, .i8), a.q);
            layer.moe.gu5_sc = try ld.emit(.init(.{ E, 2 * I, @divExact(H, 32) }, .f16), a.sc);
            layer.moe.gu5_mn = try ld.emit(.init(.{ E, 2 * I, @divExact(H, 32) }, .f16), a.mn);
        }
        if (guaff4x) |a| {
            layer.moe.gu4x_q = try ld.emit(.init(.{ E, 2 * I, H }, .i8), a.q);
            layer.moe.gu4x_sc = try ld.emit(.init(.{ E, 2 * I, @divExact(H, 32) }, .f16), a.sc);
        }
        if (dnaff) |a| {
            layer.moe.dn_q = try ld.emit(.init(.{ E, H, I }, .i8), a.q);
            layer.moe.dn_sc = try ld.emit(.init(.{ E, H, @divExact(I, 32) }, .f16), a.sc);
            layer.moe.dn_mn = try ld.emit(.init(.{ E, H, @divExact(I, 32) }, .f16), a.mn);
        }
        if (dnaff6) |a| {
            layer.moe.dn6_q = try ld.emit(.init(.{ E, H, I }, .i8), a.q);
            layer.moe.dn6_sc8 = try ld.emit(.init(.{ E, H, @divExact(I, 16) }, .i8), a.sc8);
            layer.moe.dn6_d = try ld.emit(.init(.{ E, H, @divExact(I, 256) }, .f16), a.d);
        }
        layer.attn_hc = .{
            .norm_w = try ld.direct(N(&nb2, p, "hc_attn_norm.weight"), .init(.{hc * H}, .f16)),
            .mix_down = try ld.t2part(N(&nb2, p, "hc_attn_down_inject.weight"), hc * H, lr + hc, 0, lr),
            .mix_up = try ld.t2(N(&nb2, p, "hc_attn_up.weight"), lr, hc * H),
            .inject_w = try ld.t2partTQW(N(&nb2, p, "hc_attn_down_inject.weight"), hc * H, lr + hc, lr, hc),
        };
        layer.mlp_hc = .{
            .norm_w = try ld.direct(N(&nb2, p, "hc_ffn_norm.weight"), .init(.{hc * H}, .f16)),
            .mix_down = try ld.t2part(N(&nb2, p, "hc_ffn_down_inject.weight"), hc * H, lr + hc, 0, lr),
            .mix_up = try ld.t2(N(&nb2, p, "hc_ffn_up.weight"), lr, hc * H),
            .inject_w = try ld.t2partTQW(N(&nb2, p, "hc_ffn_down_inject.weight"), hc * H, lr + hc, lr, hc),
        };
        if (li % 10 == 0) log.info("loaded layer {d}/{d} ({d:.1} GB f16 so far)", .{ li, cfg.num_layers, @as(f64, @floatFromInt(ld.total_bytes)) / 1e9 });
    }
    m.layers = layers;
    m.final_mix = .{
        .norm_w = try ld.direct("output_hc_norm.weight", .init(.{hc * H}, .f16)),
        .mix_down = try ld.t2("output_hc_down.weight", hc * H, lr),
        .mix_up = try ld.t2("output_hc_up.weight", lr, hc * H),
        .inject_w = null,
    };
    m.lm_head = try ld.t2q("output.weight", H, V);

    // PLE (per-layer n-gram embeddings): present only in some checkpoints.
    // Emitted AFTER the Model leaves so uploadTree(Model) then uploadTree(Ple)
    // consume the flat slice array in order.
    var ple_spec: ?q4.Ple = null;
    var ple_meta: ?PleMeta = null;
    var ple_table: ?Info = null;
    for (files) |f| {
        if (f.ple) |pm| {
            ple_meta = pm;
            var nb: [128]u8 = undefined;
            const pp = try std.fmt.bufPrint(&nb, "blk.{d}.", .{pm.layer});
            const N = struct {
                fn mk(buf: []u8, prefix: []const u8, suffix: []const u8) []const u8 {
                    return std.fmt.bufPrint(buf, "{s}{s}", .{ prefix, suffix }) catch @panic("name too long");
                }
            }.mk;
            var nb2: [128]u8 = undefined;
            ple_spec = .{
                .key = try ld.t2t(N(&nb2, pp, "ple_key.weight"), H, hc * H),
                .value = try ld.t2t(N(&nb2, pp, "ple_value.weight"), H, H),
                .norm_key = try ld.direct(N(&nb2, pp, "ple_norm_key.weight"), .init(.{hc * H}, .f16)),
                .norm_query = try ld.direct(N(&nb2, pp, "ple_norm_query.weight"), .init(.{hc * H}, .f16)),
                .norm_conv = try ld.direct(N(&nb2, pp, "ple_norm_conv.weight"), .init(.{hc * H}, .f16)),
                .conv_w = try ld.direct(N(&nb2, pp, "ple_conv1d.weight"), .init(.{ hc * H, cfg.ple_conv_kernel }, .f16)),
            };
            ple_table = ld.find("per_layer_token_embd.weight");
            log.info("PLE active at layer {d}: ngram={d} heads={d} head_dim={d}", .{ pm.layer, pm.ngram_size, pm.n_heads, pm.head_dim });
            break;
        }
    }
    // MTP head (blk.{num_layers}.nextn): a full QSA layer + eh_proj/enorm/hnorm
    // + head mixer. Emitted AFTER PLE so uploadTree(Model), uploadTree(Ple),
    // uploadTree(Mtp) consume the flat slice array in order.
    var mtp_spec: ?q4.Mtp = null;
    {
        var nb0: [128]u8 = undefined;
        const ehname = try std.fmt.bufPrint(&nb0, "blk.{d}.nextn.eh_proj.weight", .{cfg.num_layers});
        var has_mtp = false;
        for (files) |f| {
            if (f.get(ehname) != null) has_mtp = true;
        }
        if (has_mtp) {
            var nb: [128]u8 = undefined;
            const p = try std.fmt.bufPrint(&nb, "blk.{d}.", .{cfg.num_layers});
            const N = struct {
                fn mk(buf: []u8, prefix: []const u8, suffix: []const u8) []const u8 {
                    return std.fmt.bufPrint(buf, "{s}{s}", .{ prefix, suffix }) catch @panic("name too long");
                }
            }.mk;
            var nb2: [128]u8 = undefined;
            var nb3: [128]u8 = undefined;
            var ml: q4.Layer = undefined;
            ml.mixer = .{ .full = .{
                .q_proj = try ld.t2(N(&nb2, p, "attn_q.weight"), H, heads * 2 * hd),
                .k_proj = try ld.t2(N(&nb2, p, "attn_k.weight"), H, kv * hd),
                .v_proj = try ld.t2(N(&nb2, p, "attn_v.weight"), H, kv * hd),
                .o_proj = try ld.t2(N(&nb2, p, "attn_output.weight"), heads * hd, H),
                .q_norm_w = try ld.direct(N(&nb2, p, "attn_q_norm.weight"), .init(.{hd}, .f16)),
                .k_norm_w = try ld.direct(N(&nb2, p, "attn_k_norm.weight"), .init(.{hd}, .f16)),
                .indexer = .{
                    .qk_proj = try ld.t2cat(N(&nb2, p, "indexer.q_proj.weight"), N(&nb3, p, "indexer.k_proj.weight"), H, nq * idh, idh),
                    .q_norm_w = try ld.direct(N(&nb2, p, "indexer.q_norm.weight"), .init(.{idh}, .f16)),
                    .k_norm_w = try ld.direct(N(&nb2, p, "indexer.k_norm.weight"), .init(.{idh}, .f16)),
                },
            } };
            var mguaff: ?Loader.AffPack = null;
            var mguaff5: ?Loader.AffPack = null;
            var mguaff4x: ?Loader.SymPack = null;
            var mdnaff: ?Loader.AffPack = null;
            var mdnaff6: ?Loader.SymPack6 = null;
            ml.moe = .{
                .router_w = try ld.t2t(N(&nb2, p, "ffn_gate_inp.weight"), H, E),
                .gate_up = try ld.expertsGU(N(&nb2, p, "ffn_gate_exps.weight"), N(&nb3, p, "ffn_up_exps.weight"), E, H, I, &mguaff, &mguaff5, &mguaff4x),
                .down = try ld.expertsDown(N(&nb2, p, "ffn_down_exps.weight"), E, I, H, &mdnaff, &mdnaff6),
                .shared_gate = try ld.t2(N(&nb2, p, "ffn_gate_shexp.weight"), H, Is),
                .shared_up = try ld.t2(N(&nb2, p, "ffn_up_shexp.weight"), H, Is),
                .shared_down = try ld.t2(N(&nb2, p, "ffn_down_shexp.weight"), Is, H),
                .shared_gate_w = try ld.direct(N(&nb2, p, "ffn_gate_inp_shexp.weight"), .init(.{ H, 1 }, .f16)),
            };
            if (mguaff) |a| {
                ml.moe.gu_q = try ld.emit(.init(.{ E, 2 * I, @divExact(H, 2) }, .i8), a.q);
                ml.moe.gu_sc = try ld.emit(.init(.{ E, 2 * I, @divExact(H, 32) }, .f16), a.sc);
                ml.moe.gu_mn = try ld.emit(.init(.{ E, 2 * I, @divExact(H, 32) }, .f16), a.mn);
                ml.moe.gu_qp = try ld.emit(.init(.{ E, @divExact(I, 64), @divExact(H, 32), 4, 2, 16, 16 }, .i8), try ld.guQpBytes(a.q, E, I, H));
            }
            if (mguaff5) |a| {
                ml.moe.gu5_q = try ld.emit(.init(.{ E, 2 * I, H }, .i8), a.q);
                ml.moe.gu5_sc = try ld.emit(.init(.{ E, 2 * I, @divExact(H, 32) }, .f16), a.sc);
                ml.moe.gu5_mn = try ld.emit(.init(.{ E, 2 * I, @divExact(H, 32) }, .f16), a.mn);
            }
            if (mguaff4x) |a| {
                ml.moe.gu4x_q = try ld.emit(.init(.{ E, 2 * I, H }, .i8), a.q);
                ml.moe.gu4x_sc = try ld.emit(.init(.{ E, 2 * I, @divExact(H, 32) }, .f16), a.sc);
            }
            if (mdnaff) |a| {
                ml.moe.dn_q = try ld.emit(.init(.{ E, H, I }, .i8), a.q);
                ml.moe.dn_sc = try ld.emit(.init(.{ E, H, @divExact(I, 32) }, .f16), a.sc);
                ml.moe.dn_mn = try ld.emit(.init(.{ E, H, @divExact(I, 32) }, .f16), a.mn);
            }
            if (mdnaff6) |a| {
                ml.moe.dn6_q = try ld.emit(.init(.{ E, H, I }, .i8), a.q);
                ml.moe.dn6_sc8 = try ld.emit(.init(.{ E, H, @divExact(I, 16) }, .i8), a.sc8);
                ml.moe.dn6_d = try ld.emit(.init(.{ E, H, @divExact(I, 256) }, .f16), a.d);
            }
            ml.attn_hc = .{
                .norm_w = try ld.direct(N(&nb2, p, "hc_attn_norm.weight"), .init(.{hc * H}, .f16)),
                .mix_down = try ld.t2part(N(&nb2, p, "hc_attn_down_inject.weight"), hc * H, lr + hc, 0, lr),
                .mix_up = try ld.t2(N(&nb2, p, "hc_attn_up.weight"), lr, hc * H),
                .inject_w = try ld.t2partTQW(N(&nb2, p, "hc_attn_down_inject.weight"), hc * H, lr + hc, lr, hc),
            };
            ml.mlp_hc = .{
                .norm_w = try ld.direct(N(&nb2, p, "hc_ffn_norm.weight"), .init(.{hc * H}, .f16)),
                .mix_down = try ld.t2part(N(&nb2, p, "hc_ffn_down_inject.weight"), hc * H, lr + hc, 0, lr),
                .mix_up = try ld.t2(N(&nb2, p, "hc_ffn_up.weight"), lr, hc * H),
                .inject_w = try ld.t2partTQW(N(&nb2, p, "hc_ffn_down_inject.weight"), hc * H, lr + hc, lr, hc),
            };
            mtp_spec = .{
                .layer = ml,
                .eh_proj = try ld.t2(N(&nb2, p, "nextn.eh_proj.weight"), 2 * H, H),
                .enorm = try ld.direct(N(&nb2, p, "nextn.enorm.weight"), .init(.{H}, .f16)),
                .hnorm = try ld.direct(N(&nb2, p, "nextn.hnorm.weight"), .init(.{hc * H}, .f16)),
                .head = .{
                    .norm_w = try ld.direct(N(&nb2, p, "nextn.hc_head_norm.weight"), .init(.{hc * H}, .f16)),
                    .mix_down = try ld.t2(N(&nb2, p, "nextn.hc_head_down.weight"), hc * H, lr),
                    .mix_up = try ld.t2(N(&nb2, p, "nextn.hc_head_up.weight"), lr, hc * H),
                    .inject_w = null,
                },
            };
            log.info("MTP head loaded (blk.{d}.nextn)", .{cfg.num_layers});
        }
    }
    log.info("loadQwen4: {d:.2} GB emitted, sym dense: {d}, aff Q4_K dense: {d}, experts packed-only gu/gu5/gu4x/dn/dn6: {d}/{d}/{d}/{d}/{d} ({s}), expert f16: {d:.2} GB", .{ @as(f64, @floatFromInt(ld.total_bytes)) / 1e9, ld.sym_count, ld.aff_count, ld.gu_packed_only, ld.gu5_packed_only, ld.gu4x_packed_only, ld.dn_packed_only, ld.dn6_packed_only, @tagName(ld.exp_storage), @as(f64, @floatFromInt(ld.exp_f16_bytes)) / 1e9 });
    return .{
        .spec = m,
        .ple = ple_spec,
        .ple_meta = ple_meta,
        .ple_table = ple_table,
        .mtp = mtp_spec,
        .slices = try ld.slices.toOwnedSlice(alloc),
        .total_bytes = ld.total_bytes,
        .total_params = ld.total_params,
    };
}

// ---- buffer upload (spec tree + flat host slices -> Buffer tree) ----

pub fn BufTree(comptime T: type) type {
    @setEvalBranchQuota(100000);
    return zml.meta.MapType(Tensor, zml.Buffer).map(T);
}

/// Upload host slices into a Buffer tree mirroring `tmpl` (the spec Model).
/// Leaves are consumed in the same order loadQwen4 emitted them.
pub fn uploadTree(comptime T: type, alloc: std.mem.Allocator, tmpl: T, slices: []const zml.Slice, cur: *usize, io: std.Io, plat: *const zml.Platform) !BufTree(T) {
    if (T == Tensor) {
        const s = slices[cur.*];
        cur.* += 1;
        const buf = zml.Buffer.fromSlice(io, plat, s);
        // fromSlice copies to device synchronously; release the host copy so
        // peak residency stays ~weight-size (not 2x) on the unified box.
        alloc.free(s.bytes);
        return buf;
    }
    switch (@typeInfo(T)) {
        .@"struct" => |s| {
            var out: BufTree(T) = undefined;
            inline for (s.field_names) |fname| {
                @field(out, fname) = try uploadTree(@TypeOf(@field(tmpl, fname)), alloc, @field(tmpl, fname), slices, cur, io, plat);
            }
            return out;
        },
        .pointer => |p| {
            if (p.size != .slice) @compileError("uploadTree: only slices supported");
            const out = try std.heap.page_allocator.alloc(BufTree(p.child), tmpl.len);
            for (tmpl, 0..) |elem, i| out[i] = try uploadTree(p.child, alloc, elem, slices, cur, io, plat);
            return out;
        },
        .optional => |o| {
            if (tmpl) |payload| return try uploadTree(o.child, alloc, payload, slices, cur, io, plat);
            return null;
        },
        .@"union" => {
            switch (tmpl) {
                inline else => |payload, tag| return @unionInit(BufTree(T), @tagName(tag), try uploadTree(@TypeOf(payload), alloc, payload, slices, cur, io, plat)),
            }
        },
        else => return tmpl,
    }
}

// ---- PLE host-side n-gram hash + row gather ----

/// Compute the PLE gathered embedding for positions hist[lo..hi] as f16 bytes
/// [(hi-lo), n_heads*head_dim] (head dimension slowest, matching ggml get_rows
/// + reshape_2d). The n-gram hash and IQ4_NL row dequant run on the host; only
/// the small gathered embedding is uploaded, never the 11.5GB table. Missing
/// or EOS predecessors reset the n-gram window to EOS (ggml set_input).
/// Host cache of dequantized PLE table rows (keyed by row index). The 11.5GB
/// IQ4_NL table is read with random preads (~1.8ms/token cold); n-gram rows
/// repeat heavily across a generation, so caching the f16 rows turns repeats
/// into memcpy. Persists across pleEmbed calls for the whole decode.
pub const PleCache = struct {
    map: std.AutoHashMap(u64, [128]f16),
    pub fn init(alloc: std.mem.Allocator) PleCache {
        return .{ .map = std.AutoHashMap(u64, [128]f16).init(alloc) };
    }
    pub fn deinit(self: *PleCache) void {
        self.map.deinit();
    }
};

pub fn pleEmbed(alloc: std.mem.Allocator, io: std.Io, files: []const File, table: Info, meta: PleMeta, hist: []const i32, lo: usize, hi: usize, cache: ?*PleCache) ![]u8 {
    std.debug.assert(table.dtype == .iq4_nl);
    var tfile: ?File = null;
    for (files) |f| {
        for (f.infos) |i| {
            if (i.name.ptr == table.name.ptr) {
                tfile = f;
                break;
            }
        }
        if (tfile != null) break;
    }
    const f = tfile orelse return error.TableNotFound;
    const n_heads = meta.n_heads;
    const hd = meta.head_dim;
    const ng = meta.ngram_size;
    const per_gram = meta.heads_per_ngram;
    const eos: i64 = meta.eos_token_id;
    std.debug.assert(ng <= 8 and hd <= 128 and n_heads <= 64);
    const T = hi - lo;
    const out = try alloc.alloc(u8, T * n_heads * hd * 2);
    const row_bytes = hd / 32 * 18;
    var rowbuf: [72]u8 = undefined;
    var vals: [128]f32 = undefined;
    std.debug.assert(row_bytes <= rowbuf.len);
    const fake: Info = .{ .name = table.name, .dims = &.{@intCast(hd)}, .dtype = .iq4_nl, .offset = 0 };
    for (lo..hi) |p| {
        var ctx: [8]i64 = undefined;
        ctx[0] = hist[p];
        var cut = false;
        for (1..ng) |s| {
            var t: i64 = -1;
            if (!cut and p >= s) t = hist[p - s];
            cut = cut or t < 0 or t == eos;
            ctx[s] = if (cut) eos else t;
        }
        for (2..ng + 1) |n| {
            var mixed: u64 = @as(u64, @intCast(ctx[0])) *% meta.multipliers[0];
            for (1..n) |j| mixed ^= @as(u64, @intCast(ctx[j])) *% meta.multipliers[j];
            const base = (n - 2) * per_gram;
            for (0..per_gram) |g| {
                const h = base + g;
                const row = mixed % meta.vocabs[h] + meta.offsets[h];
                var fvals: [128]f16 = undefined;
                if (cache) |c| {
                    if (c.map.get(row)) |rv| {
                        fvals = rv;
                    } else {
                        const off = f.data_offset + table.offset + row * row_bytes;
                        const nr = try f.file.readPositionalAll(io, rowbuf[0..row_bytes], off);
                        if (nr != row_bytes) return error.ShortRead;
                        dequantN(fake, rowbuf[0..row_bytes], vals[0..hd]);
                        for (0..hd) |e| fvals[e] = @floatCast(vals[e]);
                        c.map.put(row, fvals) catch {};
                    }
                } else {
                    const off = f.data_offset + table.offset + row * row_bytes;
                    const nr = try f.file.readPositionalAll(io, rowbuf[0..row_bytes], off);
                    if (nr != row_bytes) return error.ShortRead;
                    dequantN(fake, rowbuf[0..row_bytes], vals[0..hd]);
                    for (0..hd) |e| fvals[e] = @floatCast(vals[e]);
                }
                const dst = ((p - lo) * n_heads + h) * hd;
                for (0..hd) |e| {
                    std.mem.writeInt(u16, out[(dst + e) * 2 ..][0..2], @bitCast(fvals[e]), .little);
                }
            }
        }
    }
    return out;
}
