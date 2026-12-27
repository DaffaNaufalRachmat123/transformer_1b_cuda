package com.example.trilingual

import java.io.InputStream

/**
 * Port of bpe/bpe_tokenizer.cpp (BPEEncoder) for Tier A 1.37B 6-language vocab_10.
 *
 * This model's BPE is NOT GPT-2 compatible, so llama.cpp cannot encode prompts
 * for it. Encode here, then pass the token ids to LlamaBridge.
 *
 * Exact rules matching bpe/bpe_tokenizer.cpp & scripts/bpe_reference.py:
 *  1. Pre-tokenizer splits on runs of bytes <= 0x20 and KEEPS whitespace verbatim;
 *     at most ONE space (0x20) fuses to the following word (GPT-2 style).
 *  2. Words > 512 byte-encoded bytes are SPLIT at UTF-8 lead boundaries (never truncated).
 *  3. Word seeding is greedy longest-match over up to 8 BYTES.
 *  4. Merges are repeated left-to-right passes, not lowest-rank-first.
 *  5. '<|...|>' known specials are split out first; unknown '<|' sequences stay verbatim.
 *  6. Only the leading '#version:' line in merges.txt is a comment; real '#' merges are kept.
 *
 * Bytes are held as ISO-8859-1 strings so that 1 char == 1 byte, which makes the
 * byte-level longest-match cheap and hashable.
 */
class BpeTokenizer(vocabStream: InputStream, mergesStream: InputStream) {

    private val tokens: List<String>
    private val tokenToId: HashMap<String, Int>
    /** byte-view (ISO-8859-1) -> id, for the longest-match seeding pass */
    private val byteKeyToId: HashMap<String, Int>
    private val merges: HashMap<Long, Int>

    val bosId: Int
    val eosId: Int
    val padId: Int
    private val nSpecial = 16

    companion object {
        private const val MAX_MATCH_BYTES = 8
        private const val MAX_WORD_BYTES = 512

        /** GPT-2 bytes_to_unicode(); index = byte value, value = glyph. */
        val BYTE_ENCODER: Array<String> = buildByteEncoder()
        val BYTE_DECODER: HashMap<Char, Int> = HashMap<Char, Int>().apply {
            BYTE_ENCODER.forEachIndexed { b, g -> this[g[0]] = b }
        }

        private fun buildByteEncoder(): Array<String> {
            val bs = ArrayList<Int>()
            (0x21..0x7E).forEach { bs.add(it) }
            (0xA1..0xAC).forEach { bs.add(it) }
            (0xAE..0xFF).forEach { bs.add(it) }
            val cs = ArrayList(bs)
            var n = 0
            for (b in 0..255) if (!bs.contains(b)) { bs.add(b); cs.add(256 + n); n++ }
            val out = arrayOfNulls<String>(256)
            for (i in bs.indices) out[bs[i]] = cs[i].toChar().toString()
            @Suppress("UNCHECKED_CAST")
            return out as Array<String>
        }

        private fun key(a: Int, b: Int): Long = (a.toLong() shl 32) or (b.toLong() and 0xFFFFFFFFL)
    }

    init {
        tokens = vocabStream.bufferedReader(Charsets.UTF_8).readLines()
        tokenToId = HashMap(tokens.size * 2)
        byteKeyToId = HashMap(tokens.size * 2)
        tokens.forEachIndexed { i, t ->
            tokenToId[t] = i
            byteKeyToId[String(t.toByteArray(Charsets.UTF_8), Charsets.ISO_8859_1)] = i
        }

        merges = HashMap(100000)
        mergesStream.bufferedReader(Charsets.UTF_8).forEachLine { line ->
            if (line.isEmpty() || line.startsWith("#version:")) return@forEachLine
            val sp = line.indexOf(' ')
            if (sp < 0) return@forEachLine
            val l = tokenToId[line.substring(0, sp)] ?: return@forEachLine
            val r = tokenToId[line.substring(sp + 1)] ?: return@forEachLine
            val m = tokenToId[line.substring(0, sp) + line.substring(sp + 1)] ?: return@forEachLine
            merges[key(l, r)] = m
        }

        bosId = tokenToId["<|endoftext|>"] ?: 0
        eosId = tokenToId["<|end|>"] ?: 4
        padId = tokenToId["<|pad|>"] ?: 15
    }

    /**
     * Stage 1: whitespace pre-tokenizer over raw bytes.
     *
     * Whitespace runs are kept verbatim rather than collapsed to one space;
     * collapsing flattens multi-line Python onto a single line so generated
     * code cannot parse. Must match the C++ trainer exactly.
     */
    private fun pretokenize(seg: ByteArray, from: Int, to: Int): List<String> {
        val out = ArrayList<String>()
        var p = from
        while (p < to) {
            val wsStart = p
            while (p < to && (seg[p].toInt() and 0xFF) <= 0x20) p++
            val wsEnd = p
            val wordStart = p
            while (p < to && (seg[p].toInt() and 0xFF) > 0x20) p++
            val wordEnd = p
            if (wsStart == wsEnd && wordStart == wordEnd) break

            // GPT-2 convention: at most ONE space fuses to the following word,
            // the rest of the run is its own token. Fusing the whole run makes
            // every word distinct per indentation depth.
            var wsTail = wsEnd
            if (wordStart != wordEnd && wsEnd > wsStart &&
                (seg[wsEnd - 1].toInt() and 0xFF) == 0x20) wsTail = wsEnd - 1

            if (wsTail > wsStart) {
                val ws = StringBuilder()
                for (i in wsStart until wsTail) ws.append(BYTE_ENCODER[seg[i].toInt() and 0xFF])
                out.add(ws.toString())
            }
            val sb = StringBuilder()
            for (i in wsTail until wsEnd) sb.append(BYTE_ENCODER[seg[i].toInt() and 0xFF])
            for (i in wordStart until wordEnd) sb.append(BYTE_ENCODER[seg[i].toInt() and 0xFF])
            if (sb.isNotEmpty()) out.add(sb.toString())
        }
        return out
    }

    /** Stage 2a: longest-match seeding + left-to-right merge passes on <= 512-byte chunk. */
    private fun encodeChunk(wb: String, out: MutableList<Int>) {
        var seq = ArrayList<Int>(wb.length)
        var pos = 0
        while (pos < wb.length) {
            var hit = false
            var len = minOf(wb.length - pos, MAX_MATCH_BYTES)
            while (len >= 1) {
                val id = byteKeyToId[wb.substring(pos, pos + len)]
                if (id != null) { seq.add(id); pos += len; hit = true; break }
                len--
            }
            if (!hit) pos++              // C++ skips the unmatched byte
        }

        var changed = true
        while (changed && seq.size > 1) {
            changed = false
            val next = ArrayList<Int>(seq.size)
            var i = 0
            while (i < seq.size) {
                if (i + 1 < seq.size) {
                    val m = merges[key(seq[i], seq[i + 1])]
                    if (m != null) { next.add(m); i += 2; changed = true; continue }
                }
                next.add(seq[i]); i++
            }
            seq = next
        }
        out.addAll(seq)
    }

    /** Stage 2b: split long pre-tokens (> 512 byte-encoded bytes) at UTF-8 lead boundaries. */
    private fun encodeWord(word: String, out: MutableList<Int>) {
        val wb = String(word.toByteArray(Charsets.UTF_8), Charsets.ISO_8859_1)
        if (wb.length <= MAX_WORD_BYTES) {
            encodeChunk(wb, out)
            return
        }
        var pos = 0
        while (pos < wb.length) {
            var take = minOf(MAX_WORD_BYTES, wb.length - pos)
            if (pos + take < wb.length) {
                while (take > 1 && (wb[pos + take].code and 0xC0) == 0x80) {
                    take--
                }
            }
            encodeChunk(wb.substring(pos, pos + take), out)
            pos += take
        }
    }

    /** Stage 3: split '<|...|>' specials, encode the rest (preserving unknown '<|'). */
    fun encode(text: String, addBos: Boolean = false, addEos: Boolean = false): IntArray {
        val res = ArrayList<Int>(text.length / 2 + 8)
        if (addBos) res.add(bosId)

        val bb = text.toByteArray(Charsets.UTF_8)
        val end = bb.size
        var p = 0
        val lt = '<'.code.toByte(); val pipe = '|'.code.toByte(); val gt = '>'.code.toByte()

        while (p < end) {
            if (end - p >= 3 && bb[p] == lt && bb[p + 1] == pipe) {
                val scanEnd = if (end - p < 128) end else p + 128
                var spEnd = -1
                var q = p + 2
                while (q + 1 < scanEnd) {
                    if (bb[q] == pipe && bb[q + 1] == gt) { spEnd = q + 2; break }
                    q++
                }
                if (spEnd > 0) {
                    val id = tokenToId[String(bb, p, spEnd - p, Charsets.UTF_8)]
                    if (id != null) { res.add(id); p = spEnd; continue }
                }
            }
            val segStart = p
            // Preserve unmatched '<|' as ordinary text while still advancing scan.
            if (end - p >= 2 && bb[p] == lt && bb[p + 1] == pipe) p += 2
            while (p < end) {
                if (end - p >= 2 && bb[p] == lt && bb[p + 1] == pipe) break
                p++
            }
            for (w in pretokenize(bb, segStart, p)) encodeWord(w, res)
        }

        if (addEos) res.add(eosId)
        return res.toIntArray()
    }

    /** Map ids back to raw UTF-8 bytes (for stateful streaming decode). */
    fun decodeBytes(ids: IntArray, skipSpecial: Boolean = true): ByteArray {
        val sb = StringBuilder()
        for (id in ids) {
            if (id < 0 || id >= tokens.size) continue
            if (skipSpecial && id < nSpecial) continue
            sb.append(tokens[id])
        }
        val bytes = ByteArray(sb.length)
        var n = 0
        for (c in sb) BYTE_DECODER[c]?.let { bytes[n++] = it.toByte() }
        return bytes.copyOf(n)
    }

    /** Map ids back to text (byte-level decode). */
    fun decode(ids: IntArray, skipSpecial: Boolean = true): String =
        String(decodeBytes(ids, skipSpecial), Charsets.UTF_8)

    /** Single token -> text (use [Utf8StreamDecoder] when streaming CJK/Arabic). */
    fun decodeToken(id: Int): String = decode(intArrayOf(id))

    fun isSpecial(id: Int): Boolean = id in 0 until nSpecial

    /**
     * Stateful streaming UTF-8 decoder that buffers trailing incomplete multi-byte
     * sequences across byte-BPE tokens so JA/KO/ZH/AR never split into U+FFFD.
     */
    inner class Utf8StreamDecoder(private val skipSpecial: Boolean = true) {
        private var pending = ByteArray(0)

        fun push(id: Int): String {
            val chunk = decodeBytes(intArrayOf(id), skipSpecial)
            if (chunk.isEmpty()) return ""
            val combined = ByteArray(pending.size + chunk.size)
            System.arraycopy(pending, 0, combined, 0, pending.size)
            System.arraycopy(chunk, 0, combined, pending.size, chunk.size)
            val validLen = utf8CompletePrefixLen(combined)
            pending = if (validLen < combined.size) {
                combined.copyOfRange(validLen, combined.size)
            } else {
                ByteArray(0)
            }
            return if (validLen > 0) String(combined, 0, validLen, Charsets.UTF_8) else ""
        }

        fun flush(): String {
            if (pending.isEmpty()) return ""
            val out = String(pending, Charsets.UTF_8)
            pending = ByteArray(0)
            return out
        }

        private fun utf8CompletePrefixLen(b: ByteArray): Int {
            var i = 0
            val n = b.size
            while (i < n) {
                val c = b[i].toInt() and 0xFF
                val need = when {
                    c < 0x80 -> 1
                    (c and 0xE0) == 0xC0 -> 2
                    (c and 0xF0) == 0xE0 -> 3
                    (c and 0xF8) == 0xF0 -> 4
                    else -> { i++; continue }
                }
                if (i + need > n) break
                var valid = true
                for (k in 1 until need) {
                    if ((b[i + k].toInt() and 0xC0) != 0x80) { valid = false; break }
                }
                i += if (valid) need else 1
            }
            return i
        }
    }
}
