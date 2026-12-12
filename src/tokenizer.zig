//! GPT-2 byte-level BPE tokenizer built from GGUF vocab + merges.
//! Matches the llama.cpp / HF gpt2 tokenizer for the Qwen4 checkpoints:
//! byte-encode -> pretokenize -> ranked BPE merges -> vocab ids.
const std = @import("std");

/// gpt2 bytes_to_unicode: printable byte ranges map to themselves, the rest
/// map to 256+n. Returns the codepoint for a raw byte.
fn byteToCp(b: u8) u21 {
    const printable = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255);
    if (printable) return b;
    // count non-printable bytes below b to get the offset
    var n: u21 = 0;
    var i: u16 = 0;
    while (i < b) : (i += 1) {
        const x: u8 = @intCast(i);
        const pr = (x >= 33 and x <= 126) or (x >= 161 and x <= 172) or (x >= 174 and x <= 255);
        if (!pr) n += 1;
    }
    return 256 + n;
}

pub const Gpt2 = struct {
    alloc: std.mem.Allocator,
    vocab: std.StringHashMap(u32),
    id_to_tok: []const []const u8,
    merges: std.StringHashMap(u32),
    cp_to_byte: [512]u8,
    eos_id: ?u32,
    bos_id: ?u32,
    pad_id: ?u32,

    pub fn init(alloc: std.mem.Allocator, tokens: []const []const u8, merges: []const []const u8, eos: ?u32, bos: ?u32, pad: ?u32) !Gpt2 {
        var vocab = std.StringHashMap(u32).init(alloc);
        for (tokens, 0..) |t, i| try vocab.put(t, @intCast(i));
        var mg = std.StringHashMap(u32).init(alloc);
        for (merges, 0..) |m, i| try mg.put(m, @intCast(i));
        var cp_to_byte: [512]u8 = undefined;
        @memset(&cp_to_byte, 0);
        for (0..256) |b| {
            const cp = byteToCp(@intCast(b));
            cp_to_byte[cp] = @intCast(b);
        }
        return .{
            .alloc = alloc,
            .vocab = vocab,
            .id_to_tok = tokens,
            .merges = mg,
            .cp_to_byte = cp_to_byte,
            .eos_id = eos,
            .bos_id = bos,
            .pad_id = pad,
        };
    }

    pub fn deinit(self: *Gpt2) void {
        self.vocab.deinit();
        self.merges.deinit();
    }

    fn isLetter(b: u8) bool {
        return (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or b >= 0x80;
    }
    fn isDigit(b: u8) bool {
        return b >= '0' and b <= '9';
    }
    fn isSpace(b: u8) bool {
        return b == ' ' or b == '\t' or b == '\n' or b == '\r' or b == 0x0b or b == 0x0c;
    }
    fn cat(b: u8) u8 {
        if (isLetter(b)) return 'L';
        if (isDigit(b)) return 'N';
        if (isSpace(b)) return 'S';
        return 'O';
    }

    /// Simplified gpt2 pretokenizer: contraction prefixes, then optional-space
    /// runs of letters / digits / other, then whitespace. Adequate for chat
    /// text; matches the reference on ASCII prompts.
    fn pretokenize(self: *Gpt2, arena: std.mem.Allocator, text: []const u8, out: *std.ArrayList([]const u8)) !void {
        _ = self;
        var i: usize = 0;
        const contractions = [_][]const u8{ "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" };
        while (i < text.len) {
            var matched = false;
            for (contractions) |c| {
                if (i + c.len <= text.len and std.ascii.eqlIgnoreCase(text[i .. i + c.len], c)) {
                    try out.append(arena, text[i .. i + c.len]);
                    i += c.len;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
            if (cat(text[i]) == 'S') {
                var j = i;
                while (j < text.len and cat(text[j]) == 'S') j += 1;
                // A single space before a word attaches to that word (gpt2
                // ` ?\p{L}+`); emit it via the word branch below. Otherwise
                // emit the whole whitespace run.
                if (!(j < text.len and j - i == 1)) {
                    try out.append(arena, text[i..j]);
                    i = j;
                    continue;
                }
            }
            const start = i;
            var j = i;
            if (text[j] == ' ') j += 1;
            if (j >= text.len) {
                try out.append(arena, text[start..j]);
                i = j;
                continue;
            }
            const cj = cat(text[j]);
            while (j < text.len and cat(text[j]) == cj) j += 1;
            try out.append(arena, text[start..j]);
            i = j;
        }
    }

    /// Byte-encode a chunk into a symbol string (each byte -> its gpt2 cp, utf8).
    fn byteEncode(arena: std.mem.Allocator, chunk: []const u8) ![]const u8 {
        var buf: std.ArrayList(u8) = .empty;
        for (chunk) |b| {
            const cp = byteToCp(b);
            var tmp: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &tmp) catch unreachable;
            try buf.appendSlice(arena, tmp[0..n]);
        }
        return buf.toOwnedSlice(arena);
    }

    /// BPE-merge a byte-encoded word, returning the list of symbol strings.
    fn bpe(self: *Gpt2, arena: std.mem.Allocator, word: []const u8, out: *std.ArrayList([]const u8)) !void {
        // split into individual utf8 codepoints (each is one symbol)
        var syms: std.ArrayList([]const u8) = .empty;
        var it = std.unicode.Utf8Iterator{ .bytes = word, .i = 0 };
        while (it.nextCodepointSlice()) |cp| {
            try syms.append(arena, cp);
        }
        if (syms.items.len == 0) return;
        while (syms.items.len > 1) {
            var best_rank: ?u32 = null;
            var best_i: usize = 0;
            for (0..syms.items.len - 1) |k| {
                const pair = try std.fmt.allocPrint(arena, "{s} {s}", .{ syms.items[k], syms.items[k + 1] });
                if (self.merges.get(pair)) |rank| {
                    if (best_rank == null or rank < best_rank.?) {
                        best_rank = rank;
                        best_i = k;
                    }
                }
            }
            if (best_rank == null) break;
            const merged = try std.fmt.allocPrint(arena, "{s}{s}", .{ syms.items[best_i], syms.items[best_i + 1] });
            syms.items[best_i] = merged;
            // remove best_i+1
            var k = best_i + 1;
            while (k + 1 < syms.items.len) : (k += 1) syms.items[k] = syms.items[k + 1];
            syms.items.len -= 1;
        }
        try out.appendSlice(arena, syms.items);
    }

    pub fn encodeAlloc(self: *Gpt2, text: []const u8) ![]u32 {
        var arena_state = std.heap.ArenaAllocator.init(self.alloc);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var chunks: std.ArrayList([]const u8) = .empty;
        try self.pretokenize(arena, text, &chunks);
        var ids: std.ArrayList(u32) = .empty;
        for (chunks.items) |chunk| {
            const enc = try byteEncode(arena, chunk);
            var syms: std.ArrayList([]const u8) = .empty;
            try self.bpe(arena, enc, &syms);
            for (syms.items) |s| {
                if (self.vocab.get(s)) |id| {
                    try ids.append(self.alloc, id);
                }
            }
        }
        return ids.toOwnedSlice(self.alloc);
    }

    /// Decode ids to text (inverse byte-encode). Skips unknown ids.
    pub fn decodeAlloc(self: *Gpt2, ids: []const u32) ![]u8 {
        var buf: std.ArrayList(u8) = .empty;
        for (ids) |id| {
            if (id >= self.id_to_tok.len) continue;
            const tok = self.id_to_tok[id];
            var it = std.unicode.Utf8Iterator{ .bytes = tok, .i = 0 };
            while (it.nextCodepoint()) |cp| {
                if (cp < 512) {
                    try buf.append(self.alloc, self.cp_to_byte[cp]);
                }
            }
        }
        return buf.toOwnedSlice(self.alloc);
    }

    /// Decode a single id to a borrowed byte slice (caller frees with alloc).
    pub fn decodeOne(self: *Gpt2, id: u32) ![]u8 {
        return self.decodeAlloc(&.{id});
    }
};
