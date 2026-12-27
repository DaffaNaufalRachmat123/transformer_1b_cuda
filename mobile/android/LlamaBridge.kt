package com.example.trilingual

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File

/** Thin Kotlin wrapper over llama_jni.cpp. Synchronized via [TrilingualAssistant] Mutex. */
class LlamaBridge {

    private var handle: Long = 0L

    private external fun nativeInit()
    private external fun nativeLoad(path: String, nCtx: Int, nThreads: Int): Long
    private external fun nativeBeginPrompt(handle: Long, ids: IntArray): Int
    private external fun nativeNextToken(handle: Long, decodeNext: Boolean): Int
    private external fun nativeIsEog(handle: Long, token: Int): Boolean
    private external fun nativeFree(handle: Long)

    companion object {
        init { System.loadLibrary("trilingual") }

        /** Big cores only; more threads than that usually hurts on phones. */
        fun recommendedThreads(): Int =
            (Runtime.getRuntime().availableProcessors() / 2).coerceIn(2, 4)
    }

    fun load(modelFile: File, nCtx: Int = 2048, nThreads: Int = recommendedThreads()) {
        require(modelFile.exists()) { "model not found: ${modelFile.absolutePath}" }
        require(nCtx > 1) { "nCtx must be > 1 (got $nCtx)" }
        require(nThreads >= 1) { "nThreads must be >= 1 (got $nThreads)" }
        // Prevent native Session leak when load() is called repeatedly.
        close()
        nativeInit()
        handle = nativeLoad(modelFile.absolutePath, nCtx, nThreads)
        check(handle != 0L) { "failed to load ${modelFile.name}" }
    }

    fun beginPrompt(ids: IntArray) {
        check(handle != 0L) { "model not loaded" }
        require(ids.isNotEmpty()) { "prompt token ids must not be empty" }
        val rc = nativeBeginPrompt(handle, ids)
        check(rc == 0) { "prompt decode failed (rc=$rc)" }
    }

    fun nextToken(decodeNext: Boolean = true): Int {
        check(handle != 0L) { "model not loaded" }
        return nativeNextToken(handle, decodeNext)
    }

    fun isEog(token: Int): Boolean {
        if (handle == 0L) return true
        return nativeIsEog(handle, token)
    }

    fun close() {
        if (handle != 0L) { nativeFree(handle); handle = 0L }
    }
}

/**
 * End-to-end assistant: our BPE for encoding, llama.cpp for the math.
 *
 * The chat template must match SFT exactly or quality collapses:
 *   <|endoftext|><|system|>{system}<|user|>{user}<|assistant|>
 */
class TrilingualAssistant(
    private val tokenizer: BpeTokenizer,
    private val llama: LlamaBridge,
) {
    private val inferMutex = Mutex()

    companion object {
        const val SYS_FACT_EN = "You are a helpful, accurate multilingual assistant."
        const val SYS_FACT_JA = "あなたは多言語AIアシスタントです。親切で正直で正確に回答します。"
        const val SYS_TRANSLATE_TO_JA = "You are a helpful translation engine. Output only the translation."
        const val SYS_TRANSLATE_TO_EN = "You are a multilingual translation assistant."

        fun create(context: Context, modelName: String): TrilingualAssistant {
            val tok = context.assets.open("vocab.txt").use { vStream ->
                context.assets.open("merges.txt").use { mStream ->
                    BpeTokenizer(vStream, mStream)
                }
            }
            // mmap needs a real file, so assets are copied into filesDir once.
            val model = File(context.filesDir, modelName)
            if (!model.exists()) {
                context.assets.open(modelName).use { input ->
                    model.outputStream().use { input.copyTo(it) }
                }
            }
            val bridge = LlamaBridge().apply { load(model) }
            return TrilingualAssistant(tok, bridge)
        }
    }

    fun buildPrompt(system: String, user: String) = "<|system|>$system<|user|>$user<|assistant|>"

    fun askFact(question: String, japanese: Boolean = false) =
        generate(buildPrompt(if (japanese) SYS_FACT_JA else SYS_FACT_EN, question))

    fun translateToJapanese(text: String) =
        generate(buildPrompt(SYS_TRANSLATE_TO_JA, "日本語に翻訳: $text"))

    fun translateToEnglish(text: String) =
        generate(buildPrompt(SYS_TRANSLATE_TO_EN, "Translate to English: $text"))

    /** Streams UTF-8-safe decoded text pieces as they are produced (serialized via Mutex). */
    fun generate(prompt: String, maxTokens: Int = 64): Flow<String> = flow {
        inferMutex.withLock {
            // Training always prepends BOS (<|endoftext|>), so addBos = true is required.
            val ids = tokenizer.encode(prompt, addBos = true)
            if (ids.isEmpty()) return@withLock
            llama.beginPrompt(ids)
            val decoder = tokenizer.Utf8StreamDecoder(skipSpecial = true)
            for (step in 0 until maxTokens) {
                currentCoroutineContext().ensureActive()
                val decodeNext = (step + 1 < maxTokens)
                val id = llama.nextToken(decodeNext)
                if (id < 0 || llama.isEog(id)) break
                val piece = decoder.push(id)
                if (piece.isNotEmpty()) emit(piece)
            }
            val tail = decoder.flush()
            if (tail.isNotEmpty()) emit(tail)
        }
    }.flowOn(Dispatchers.Default)

    fun close() = llama.close()
}
