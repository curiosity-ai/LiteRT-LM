"""Records tokenizer golden data for the C# port of LiteRT-LM.

For every SentencePiece model in the test data (and the tokenizer sections of the .litertlm test models) it stores
the ids that upstream produces for a fixed corpus, the text that decoding those ids gives, and the text of a few
id sequences that do not come from encoding (byte pieces, control tokens, unknown ids). .litertlm tokenizers are
recorded through upstream's own engine (litert_lm, the litert-lm-api wheel); the standalone models through the
sentencepiece wheel, which is checked against the engine on the models both can read.

Usage: python make_tokenizer_golden.py <repo root> <output dir>
"""
import json
import os
import random
import sys
import zlib

import sentencepiece as spm

CORPUS = [
    "Hello world, this is a test.",
    "",
    " ",
    "   leading and trailing spaces   ",
    "multiple    internal   spaces",
    "tabs\tand\nnew\nlines\r\n",
    "naïve café résumé façade",
    "Ｆｕｌｌｗｉｄｔｈ ＡＢＣ １２３ ｶﾀｶﾅ",
    "日本語のテキストと中文文本",
    "한국어 텍스트",
    "emoji 👍🏽 🇺🇸 👨‍👩‍👧 ✨",
    "math ∑ ∫ √ ≠ ≤ ∞ ½ ²",
    "<start_of_turn>user\nWhat is 2+2?<end_of_turn>\n<start_of_turn>model\n",
    "<bos><eos><pad><unk><mask>",
    "code: def f(x):\n    return x**2  # comment",
    "URL https://example.com/a/b?c=d&e=f",
    "numbers 1234567890 3.14159 -42 1e10",
    "ALL CAPS and MiXeD CaSe",
    "a" * 300,
    "ab" * 100 + " " + "abc" * 50,
    "\u0000 null and \u0001 control chars \u007f",
    "zero\u200bwidth\u200cjoiner\u200d and bom \ufeff",
    "combining e\u0301 o\u0308 n\u0303",
    "Ελληνικά Русский עברית العربية हिन्दी",
    "☃☄★☆☎☏",
    "\U0001F600\U0001F64F\U0001F680\U0001F6FF",
    "‘quotes’ “double” — dash – en … ellipsis",
]


def random_texts(seed, n=40):
    rnd = random.Random(seed)
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJ 0123456789 .,;:!?-_'\"()[]{}<>/\\@#$%^&*+=~`|\n\tàéîõüñçßøåæœ日本語中文한국어😀👍▁"
    return ["".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 80))) for _ in range(n)]


def id_sequences(vocab, seed, n=30):
    rnd = random.Random(seed)
    seqs = [list(range(min(vocab, 300)))]
    for _ in range(n):
        seqs.append([rnd.randrange(vocab) for _ in range(rnd.randint(1, 40))])
    return seqs


def record(name, encode, decode, vocab, out_dir, extra=None):
    texts = CORPUS + random_texts(zlib.crc32(name.encode()))
    cases = []
    for t in texts:
        ids = encode(t)
        cases.append({"text": t, "ids": ids, "decoded": decode(ids)})
    decodes = [{"ids": s, "decoded": decode(s)} for s in id_sequences(vocab, 7)]
    data = {"name": name, "vocab_size": vocab, "encode": cases, "decode": decodes}
    if extra:
        data.update(extra)
    with open(os.path.join(out_dir, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=0)
    print(f"{name}: {len(cases)} encodings, {len(decodes)} decodings")


def main():
    root, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for rel in ["support/tokenizer/testdata/sentencepiece.model", "support/tokenizer/testdata/gemma3_sentencepiece.model"]:
        sp = spm.SentencePieceProcessor(model_file=os.path.join(root, rel))
        name = os.path.splitext(os.path.basename(rel))[0]
        record(name, lambda t: sp.encode(t), lambda ids: sp.decode(ids), sp.get_piece_size(), out_dir, {"model": rel})

    import litert_lm
    for rel in ["runtime/testdata/fake_gemma4.litertlm"]:
        engine = litert_lm.Engine(os.path.join(root, rel), backend=litert_lm.Backend.CPU, max_num_tokens=64)
        name = os.path.splitext(os.path.basename(rel))[0] + "_tokenizer"
        vocab = 262144
        # The binding passes text to and from the engine as C strings, so both stop at the first NUL
        # (tokenize("a\0b") == tokenize("a")); the C++ API takes string_view. The tests skip inputs with a NUL
        # and compare decoded text up to its first NUL.
        extra = {"model": rel, "truncated_at_nul": True}
        record(name, lambda t: list(engine.tokenize(t)), lambda ids: engine.detokenize(ids), vocab, out_dir, extra)


if __name__ == "__main__":
    main()
