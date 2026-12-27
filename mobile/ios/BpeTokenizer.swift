import Foundation

/// Port of bpe/bpe_tokenizer.cpp (BPEEncoder) for Tier A 1.37B 6-language vocab_10.
///
/// This model's BPE is NOT GPT-2 compatible, so llama.cpp cannot encode prompts
/// for it. Encode here, then hand the ids to `LlamaRunner`.
///
/// Exact rules matching bpe/bpe_tokenizer.cpp & scripts/bpe_reference.py:
///  1. Pre-tokenizer splits on runs of bytes <= 0x20 and KEEPS whitespace verbatim;
///     at most ONE space (0x20) fuses to the following word (GPT-2 style).
///  2. Words > 512 byte-encoded bytes are SPLIT at UTF-8 lead boundaries (never truncated).
///  3. Word seeding is greedy longest-match over up to 8 BYTES.
///  4. Merges are repeated left-to-right passes, not lowest-rank-first.
///  5. "<|...|>" known specials are split out first; unknown "<|" stays verbatim.
///  6. Only the leading '#version:' line in merges.txt is a comment; real '#' merges are kept.
public final class BpeTokenizer {

    private let tokens: [String]
    private var tokenToId: [String: Int] = [:]
    /// byte-view -> id, used by the longest-match seeding pass
    private var byteKeyToId: [[UInt8]: Int] = [:]
    private var merges: [UInt64: Int] = [:]

    public let bosId: Int
    public let eosId: Int
    public let padId: Int
    private let nSpecial = 16

    private static let maxMatchBytes = 8
    private static let maxWordBytes = 512

    /// GPT-2 bytes_to_unicode(): index = byte value, value = glyph.
    public static let byteEncoder: [String] = {
        var bs: [Int] = Array(0x21...0x7E) + Array(0xA1...0xAC) + Array(0xAE...0xFF)
        var cs = bs
        var n = 0
        let present = Set(bs)
        for b in 0...255 where !present.contains(b) {
            bs.append(b); cs.append(256 + n); n += 1
        }
        var out = [String](repeating: "", count: 256)
        for i in 0..<bs.count { out[bs[i]] = String(UnicodeScalar(cs[i])!) }
        return out
    }()

    public static let byteDecoder: [Character: UInt8] = {
        var m: [Character: UInt8] = [:]
        for (b, g) in byteEncoder.enumerated() { m[Character(g)] = UInt8(b) }
        return m
    }()

    @inline(__always)
    private static func key(_ a: Int, _ b: Int) -> UInt64 {
        (UInt64(UInt32(a)) << 32) | UInt64(UInt32(b))
    }

    public init(vocabURL: URL, mergesURL: URL) throws {
        let vocabText = try String(contentsOf: vocabURL, encoding: .utf8)
            .replacingOccurrences(of: "\r\n", with: "\n")
        var lines = vocabText.components(separatedBy: "\n").map {
            $0.hasSuffix("\r") ? String($0.dropLast()) : $0
        }
        if lines.last == "" { lines.removeLast() }
        tokens = lines

        tokenToId.reserveCapacity(tokens.count * 2)
        byteKeyToId.reserveCapacity(tokens.count * 2)
        for (i, t) in tokens.enumerated() {
            tokenToId[t] = i
            byteKeyToId[Array(t.utf8)] = i
        }

        let mergesText = try String(contentsOf: mergesURL, encoding: .utf8)
            .replacingOccurrences(of: "\r\n", with: "\n")
        merges.reserveCapacity(100000)
        for rawLine in mergesText.split(separator: "\n", omittingEmptySubsequences: true) {
            let line = rawLine.hasSuffix("\r") ? rawLine.dropLast() : rawLine
            if line.isEmpty || line.hasPrefix("#version:") { continue }
            guard let sp = line.firstIndex(of: " ") else { continue }
            let l = String(line[line.startIndex..<sp])
            let r = String(line[line.index(after: sp)...])
            guard let li = tokenToId[l], let ri = tokenToId[r],
                  let mi = tokenToId[l + r] else { continue }
            merges[Self.key(li, ri)] = mi
        }

        bosId = tokenToId["<|endoftext|>"] ?? 0
        eosId = tokenToId["<|end|>"] ?? 4
        padId = tokenToId["<|pad|>"] ?? 15
    }

    /// Stage 1: whitespace pre-tokenizer over raw bytes.
    ///
    /// Whitespace runs are kept verbatim rather than collapsed to one space;
    /// collapsing flattens multi-line Python onto a single line so generated
    /// code cannot parse. Must match the C++ trainer exactly.
    private func pretokenize(_ b: [UInt8], _ from: Int, _ to: Int) -> [[UInt8]] {
        var out: [[UInt8]] = []
        var p = from
        while p < to {
            let wsStart = p
            while p < to && b[p] <= 0x20 { p += 1 }
            let wsEnd = p
            let wordStart = p
            while p < to && b[p] > 0x20 { p += 1 }
            let wordEnd = p
            if wsStart == wsEnd && wordStart == wordEnd { break }

            // GPT-2 convention: at most ONE space fuses to the following word,
            // the rest of the run is its own token. Fusing the whole run makes
            // every word distinct per indentation depth.
            var wsTail = wsEnd
            if wordStart != wordEnd && wsEnd > wsStart && b[wsEnd - 1] == 0x20 {
                wsTail = wsEnd - 1
            }

            if wsTail > wsStart {
                var ws: [UInt8] = []
                for i in wsStart..<wsTail {
                    ws.append(contentsOf: Array(Self.byteEncoder[Int(b[i])].utf8))
                }
                out.append(ws)
            }
            var word: [UInt8] = []
            for i in wsTail..<wsEnd {
                word.append(contentsOf: Array(Self.byteEncoder[Int(b[i])].utf8))
            }
            for i in wordStart..<wordEnd {
                word.append(contentsOf: Array(Self.byteEncoder[Int(b[i])].utf8))
            }
            if !word.isEmpty { out.append(word) }
        }
        return out
    }

    /// Stage 2a: longest-match seeding + left-to-right merge passes on <= 512-byte chunk.
    private func encodeChunk(_ wb: ArraySlice<UInt8>, into out: inout [Int]) {
        var seq: [Int] = []
        seq.reserveCapacity(wb.count)
        var pos = wb.startIndex
        let endIdx = wb.endIndex
        while pos < endIdx {
            var hit = false
            var len = min(endIdx - pos, Self.maxMatchBytes)
            while len >= 1 {
                if let id = byteKeyToId[Array(wb[pos..<(pos + len)])] {
                    seq.append(id); pos += len; hit = true; break
                }
                len -= 1
            }
            if !hit { pos += 1 }          // C++ skips the unmatched byte
        }

        var changed = true
        while changed && seq.count > 1 {
            changed = false
            var next: [Int] = []
            next.reserveCapacity(seq.count)
            var i = 0
            while i < seq.count {
                if i + 1 < seq.count, let m = merges[Self.key(seq[i], seq[i + 1])] {
                    next.append(m); i += 2; changed = true; continue
                }
                next.append(seq[i]); i += 1
            }
            seq = next
        }
        out.append(contentsOf: seq)
    }

    /// Stage 2b: split long pre-tokens (> 512 byte-encoded bytes) at UTF-8 lead boundaries.
    private func encodeWord(_ wordIn: [UInt8], into out: inout [Int]) {
        if wordIn.count <= Self.maxWordBytes {
            encodeChunk(wordIn[...], into: &out)
            return
        }
        var pos = 0
        while pos < wordIn.count {
            var take = min(Self.maxWordBytes, wordIn.count - pos)
            if pos + take < wordIn.count {
                while take > 1 && (wordIn[pos + take] & 0xC0) == 0x80 {
                    take -= 1
                }
            }
            encodeChunk(wordIn[pos..<(pos + take)], into: &out)
            pos += take
        }
    }

    /// Stage 3: split "<|...|>" specials, encode the rest (preserving unknown "<|").
    public func encode(_ text: String, addBos: Bool = false, addEos: Bool = false) -> [Int32] {
        var res: [Int] = []
        if addBos { res.append(bosId) }

        let bb = Array(text.utf8)
        let end = bb.count
        var p = 0
        let lt: UInt8 = 0x3C, pipe: UInt8 = 0x7C, gt: UInt8 = 0x3E

        while p < end {
            if end - p >= 3 && bb[p] == lt && bb[p + 1] == pipe {
                let scanEnd = (end - p < 128) ? end : p + 128
                var spEnd = -1
                var q = p + 2
                while q + 1 < scanEnd {
                    if bb[q] == pipe && bb[q + 1] == gt { spEnd = q + 2; break }
                    q += 1
                }
                if spEnd > 0,
                   let s = String(bytes: bb[p..<spEnd], encoding: .utf8),
                   let id = tokenToId[s] {
                    res.append(id); p = spEnd; continue
                }
            }
            let segStart = p
            // Preserve unmatched "<|" as ordinary text while still advancing scan.
            if end - p >= 2 && bb[p] == lt && bb[p + 1] == pipe { p += 2 }
            while p < end {
                if end - p >= 2 && bb[p] == lt && bb[p + 1] == pipe { break }
                p += 1
            }
            for w in pretokenize(bb, segStart, p) { encodeWord(w, into: &res) }
        }

        if addEos { res.append(eosId) }
        return res.map { Int32($0) }
    }

    /// Map ids back to raw UTF-8 bytes (for stateful streaming decode).
    public func decodeBytes(_ ids: [Int32], skipSpecial: Bool = true) -> [UInt8] {
        var glyphs = ""
        for id in ids {
            let i = Int(id)
            if i < 0 || i >= tokens.count { continue }
            if skipSpecial && i < nSpecial { continue }
            glyphs += tokens[i]
        }
        var bytes: [UInt8] = []
        bytes.reserveCapacity(glyphs.count)
        for c in glyphs { if let b = Self.byteDecoder[c] { bytes.append(b) } }
        return bytes
    }

    /// Map ids back to text (byte-level decode).
    public func decode(_ ids: [Int32], skipSpecial: Bool = true) -> String {
        String(decoding: decodeBytes(ids, skipSpecial: skipSpecial), as: UTF8.self)
    }

    /// Single token -> text (use `Utf8StreamDecoder` when streaming CJK/Arabic).
    public func decodeToken(_ id: Int32) -> String { decode([id]) }

    /// Stateful streaming UTF-8 decoder buffering incomplete multi-byte sequences
    /// across byte-BPE tokens so JA/KO/ZH/AR never split into U+FFFD.
    public final class Utf8StreamDecoder {
        private let tokenizer: BpeTokenizer
        private let skipSpecial: Bool
        private var pending: [UInt8] = []

        public init(tokenizer: BpeTokenizer, skipSpecial: Bool = true) {
            self.tokenizer = tokenizer
            self.skipSpecial = skipSpecial
        }

        public func push(_ id: Int32) -> String {
            let chunk = tokenizer.decodeBytes([id], skipSpecial: skipSpecial)
            if chunk.isEmpty { return "" }
            pending.append(contentsOf: chunk)
            let validLen = Self.utf8CompletePrefixLen(pending)
            if validLen == 0 { return "" }
            let out = String(decoding: pending[0..<validLen], as: UTF8.self)
            pending.removeFirst(validLen)
            return out
        }

        public func flush() -> String {
            if pending.isEmpty { return "" }
            let out = String(decoding: pending, as: UTF8.self)
            pending.removeAll(keepingCapacity: false)
            return out
        }

        private static func utf8CompletePrefixLen(_ b: [UInt8]) -> Int {
            var i = 0
            let n = b.count
            while i < n {
                let c = b[i]
                let need: Int
                if c < 0x80 { need = 1 }
                else if (c & 0xE0) == 0xC0 { need = 2 }
                else if (c & 0xF0) == 0xE0 { need = 3 }
                else if (c & 0xF8) == 0xF0 { need = 4 }
                else { i += 1; continue }
                if i + need > n { break }
                var valid = true
                for k in 1..<need where (b[i + k] & 0xC0) != 0x80 {
                    valid = false; break
                }
                i += valid ? need : 1
            }
            return i
        }
    }
}
