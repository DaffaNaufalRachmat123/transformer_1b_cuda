#!/usr/bin/env python3
"""ask.py — Quick local test driver for the quantized Tier A 1.37B GGUF models.

Wraps the three steps (build chat prompt -> encode with our BPE -> run
llama_runner) into one command across all 6 supported languages
(EN, JA, ID, KO, ZH, AR).

    python3 scripts/ask.py fact    "What is the capital of Japan?"
    python3 scripts/ask.py fact-ja "フランスの首都はどこですか？"
    python3 scripts/ask.py to-ja   "Good evening, everyone."
    python3 scripts/ask.py to-en   "私は毎朝コーヒーを飲みます。"

    python3 scripts/ask.py fact --repl          # interactive
    python3 scripts/ask.py to-en --file in.txt  # one input per line
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
EOT = "<<<EOT>>>"

SYS_FACT_EN = "You are a helpful, accurate multilingual assistant."
SYS_FACT_JA = "あなたは多言語AIアシスタントです。親切で正直で正確に回答します。"
SYS_FACT_ID = "Anda adalah asisten AI multibahasa yang membantu dan akurat."
SYS_FACT_KO = "당신은 도움이 되고 정확한 다국어 AI 어시스턴트입니다."
SYS_FACT_ZH = "你是一个有帮助且准确的多语言AI助手。"
SYS_FACT_AR = "أنت مساعد ذكاء اصطناعي متعدد اللغات دقيق ومفيد."
SYS_TR      = "You are a helpful multilingual translation assistant. Output only the translation."

DEFAULT_MODEL = "gguf/model-1374m-Q4_K_M.gguf"

# mode -> (system prompt, user-text template, default model)
MODES = {
    "fact":    (SYS_FACT_EN, "{t}",                                  DEFAULT_MODEL),
    "fact-ja": (SYS_FACT_JA, "{t}",                                  DEFAULT_MODEL),
    "fact-id": (SYS_FACT_ID, "{t}",                                  DEFAULT_MODEL),
    "fact-ko": (SYS_FACT_KO, "{t}",                                  DEFAULT_MODEL),
    "fact-zh": (SYS_FACT_ZH, "{t}",                                  DEFAULT_MODEL),
    "fact-ar": (SYS_FACT_AR, "{t}",                                  DEFAULT_MODEL),
    "to-ja":   (SYS_TR,      "日本語に翻訳: {t}",                     DEFAULT_MODEL),
    "to-en":   (SYS_TR,      "Translate to English: {t}",            DEFAULT_MODEL),
    "to-id":   (SYS_TR,      "Terjemahkan ke bahasa Indonesia: {t}", DEFAULT_MODEL),
    "to-ko":   (SYS_TR,      "한국어로 번역: {t}",                    DEFAULT_MODEL),
    "to-zh":   (SYS_TR,      "翻译成中文: {t}",                       DEFAULT_MODEL),
    "to-ar":   (SYS_TR,      "ترجم إلى العربية: {t}",                DEFAULT_MODEL),
}


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (ROOT / path)


def main():
    ap = argparse.ArgumentParser(
        description="Local test driver for the quantized 6-language 1.37B model.")
    ap.add_argument("mode", choices=sorted(MODES))
    ap.add_argument("text", nargs="*", help="input text (omit with --repl/--file)")
    ap.add_argument("--model", default="", help="override the .gguf model")
    ap.add_argument("--vocab", default="vocab_10")
    ap.add_argument("--runner", default="build_infer/llama_runner")
    ap.add_argument("--no_bos", action="store_true",
                    help="do not prepend <|endoftext|> (training always does)")
    ap.add_argument("--n-predict", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gpu", action="store_true", help="use GPU/Metal offload (default: CPU)")
    ap.add_argument("--file", default="", help="read one input per line")
    ap.add_argument("--repl", action="store_true", help="interactive loop")
    ap.add_argument("--show-prompt", action="store_true")
    args = ap.parse_args()

    system, tmpl, default_model = MODES[args.mode]
    model = _resolve(args.model or default_model)
    runner = _resolve(args.runner)
    vocab = _resolve(args.vocab)
    if not model.exists():
        sys.exit(f"model not found: {model}\n"
                 f"convert one first: python3 scripts/convert_to_gguf.py")
    if not runner.exists():
        sys.exit(f"runner not found: {runner}  (see mobile/README.md to build it)")

    from bpe_reference import BPEReference
    enc = BPEReference(vocab)

    cmd = [str(runner), "--model", str(model),
           "--n-predict", str(args.n_predict), "--ctx", str(args.ctx),
           "--threads", str(args.threads),
           "-ngl", "99" if args.gpu else "0", "--eot-marker"]

    def build(text):
        return f"<|system|>{system}<|user|>{tmpl.format(t=text)}<|assistant|>"

    def run(texts):
        prompts = [build(t) for t in texts]
        if args.show_prompt:
            for p in prompts:
                print(f"  prompt: {p}", file=sys.stderr)
        ids = "\n".join(" ".join(str(i) for i in enc.encode(p, add_bos=not args.no_bos)) for p in prompts)
        proc = subprocess.run(cmd, input=(ids + "\n").encode("utf-8"),
                              capture_output=True)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", "replace").strip()
            print(f"[ask.py] runner failed (rc={proc.returncode}):\n{err}", file=sys.stderr)
            sys.exit(proc.returncode)
        outs = proc.stdout.decode("utf-8", "replace").split(EOT)
        return [o.strip() for o in outs][:len(prompts)]

    if args.repl:
        print(f"[{args.mode}] {model.name} — Ctrl-D to quit")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                print()
                break
            if line:
                print(run([line])[0])
        return

    if args.file:
        with open(_resolve(args.file), encoding="utf-8") as fh:
            texts = [l.strip() for l in fh if l.strip()]
    elif args.text:
        texts = [" ".join(args.text)]
    else:
        texts = [l.strip() for l in sys.stdin if l.strip()]

    for t, out in zip(texts, run(texts)):
        if len(texts) > 1:
            print(f"IN : {t}")
            print(f"OUT: {out}\n")
        else:
            print(out)


if __name__ == "__main__":
    main()
