"""Records HuggingFace tokenizer goldens with the `tokenizers` wheel 0.21.0 (the crate version upstream pins).

For the repository's test tokenizer.json and a set of small tokenizers trained here (one per family of components:
GPT-2 / Llama-3 byte-level BPE, Llama-2-style byte-fallback BPE, Metaspace + Unigram, BERT WordPiece, WordLevel,
suffix BPE, added tokens with every flag), writes the tokenizer.json and the encodings (add_special_tokens=False, as
upstream calls it), decodings (with and without skip_special_tokens), token <-> id lookups and the vocabulary.

Usage: python make_hf_tokenizer_golden.py <litert-lm root> <output dir>   (pip install tokenizers==0.21.0)
"""
import json
import os
import random
import sys

import tokenizers
from tokenizers import Tokenizer, AddedToken, decoders, models, normalizers, pre_tokenizers, trainers

assert tokenizers.__version__ == "0.21.0", tokenizers.__version__

TEXTS = [
    "",
    " ",
    "   ",
    "Hello world",
    "How's it going?",
    "I'm sure you're right, they've said we'll do it; don't stop!",
    "Numbers: 12345, 3.14159 and 1,000,000 or 2024-12-22.",
    "a   b\n\n c\t d  \r\n e   ",
    "Café naïve résumé İstanbul ÀÉÎÕÜ ß ﬁ",
    "e\u0301 a\u0308 n\u0303 Hangul \u1100\u1161",
    "日本語のテキスト 中文字符 한국어 텍스트",
    "Emoji: 😀👍🏽 🇫🇷 ❤️ 🙂🙂🙂",
    "Math: 𝐀𝐁𝐂 𝟏𝟐𝟑 𝔸𝕓 𠀀𠀁 (astral letters and digits)",
    "Arabic: مرحبا بالعالم ١٢٣ Hebrew: שלום Devanagari: नमस्ते ०१२",
    "Tabs\tand\vvertical\fform feed\u0085next line\u2028line sep\u3000ideographic space",
    "Symbols: $100 €50 ¥20 £5 ±∞ ≤≥ → ← © ® ™ § ¶ • … — – \u00ad",
    "Code: def f(x):\n    return x**2 + 1  # comment\n\nprint(f(3))",
    "<|endoftext|>Hello<|im_start|>user\nHi there<|im_end|>\n",
    "special<mask>tokens <mask> around<mask> [SEP][CLS] and [UNK]",
    "my token: the myword is ony and onyx; Yesterday was yesterday.",
    "▁already▁has▁metaspace and  double  spaces",
    "ZERO WIDTH\u200bJOINER\u200d and BOM\ufeff and replacement \ufffd and NUL\u0000end",
    "A" * 120,
    "supercalifragilisticexpialidocious antidisestablishmentarianism",
]

CORPUS = [t for t in TEXTS if t] * 3 + [
    "the quick brown fox jumps over the lazy dog",
    "The Quick Brown Fox Jumps Over The Lazy Dog.",
    "hello hello hello world world tokenizer tokenizers tokenization",
    "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod",
    "0 1 2 3 4 5 6 7 8 9 10 11 12 100 1000 2024",
] * 5

LLAMA3_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
                  r"\s*[\r\n]+|\s+(?!\S)|\s+")


def trained(model, trainer, normalizer=None, pre_tokenizer=None, decoder=None):
    tok = Tokenizer(model)
    if normalizer is not None:
        tok.normalizer = normalizer
    if pre_tokenizer is not None:
        tok.pre_tokenizer = pre_tokenizer
    if decoder is not None:
        tok.decoder = decoder
    tok.train_from_iterator(CORPUS, trainer=trainer)
    return tok


def with_byte_tokens(tok):
    """Adds <0x00>..<0xFF> to a BPE vocabulary (as Llama / Gemma tokenizers have) and enables byte_fallback."""
    j = json.loads(tok.to_str())
    vocab = j["model"]["vocab"]
    for b in range(256):
        key = f"<0x{b:02X}>"
        if key not in vocab:
            vocab[key] = len(vocab)
    j["model"]["byte_fallback"] = True
    j["model"]["fuse_unk"] = True
    return Tokenizer.from_str(json.dumps(j))


# HF_Tokenizer_Zlib sections of the repository's test models ([begin, end) byte ranges, as litertlm_peek prints them):
# a little-endian uint64 size, then zlib data. Their goldens are checked against the tokenizer the C# reader extracts.
LITERTLM_SECTIONS = [
    ("litertlm_test_hf_tokenizer", "runtime/testdata/test_hf_tokenizer.litertlm", 16384, 609288),
    ("litertlm_deepseek", "runtime/testdata/test_lm_deepseek_metadata_tokenizer.litertlm", 32768, 2000870),
]


def section_json(root, rel, begin, end):
    import zlib
    with open(os.path.join(root, rel), "rb") as f:
        f.seek(begin)
        data = f.read(end - begin)
    return zlib.decompress(data[8:]).decode("utf-8")


def builders():
    yield "repo_smollm", Tokenizer.from_file(os.path.join(sys.argv[1], "support/tokenizer/testdata/tokenizer.json"))
    for name, rel, begin, end in LITERTLM_SECTIONS:
        yield name, Tokenizer.from_str(section_json(sys.argv[1], rel, begin, end))

    t = trained(models.BPE(), trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>", "<mask>"],
                                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False),
                normalizer=normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()]),
                pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=True), decoder=decoders.ByteLevel())
    t.add_special_tokens([AddedToken("<mask>", lstrip=True, rstrip=False, single_word=False, normalized=False)])
    t.add_tokens([AddedToken("myword", single_word=True), AddedToken("ony", single_word=True, normalized=True),
                  AddedToken(" my token", lstrip=True, rstrip=True, normalized=False),
                  AddedToken("yesterday", normalized=True)])
    yield "gpt2_bytelevel_added", t

    t = trained(models.BPE(ignore_merges=True), trainers.BpeTrainer(vocab_size=400, special_tokens=["<|begin_of_text|>", "<|eot_id|>"],
                                                                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False),
                pre_tokenizer=pre_tokenizers.Sequence([
                    pre_tokenizers.Split(tokenizers.Regex(LLAMA3_PATTERN), behavior="isolated"),
                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]),
                decoder=decoders.ByteLevel())
    yield "llama3_split_bytelevel", t

    t = trained(models.BPE(unk_token="<unk>"), trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<s>", "</s>"], show_progress=False),
                normalizer=normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]),
                decoder=decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(" ", 1, 0)]))
    yield "llama2_bytefallback", with_byte_tokens(t)

    t = trained(models.Unigram(), trainers.UnigramTrainer(vocab_size=250, unk_token="<unk>", special_tokens=["<unk>", "<pad>"], show_progress=False),
                normalizer=normalizers.Sequence([normalizers.Nmt(), normalizers.NFKC()]),
                pre_tokenizer=pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first"),
                decoder=decoders.Metaspace(replacement="▁", prepend_scheme="first"))
    yield "unigram_metaspace", t

    t = trained(models.WordPiece(unk_token="[UNK]"), trainers.WordPieceTrainer(vocab_size=300, special_tokens=["[UNK]", "[CLS]", "[SEP]", "[MASK]"],
                                                                              show_progress=False),
                normalizer=normalizers.BertNormalizer(lowercase=True), pre_tokenizer=pre_tokenizers.BertPreTokenizer(),
                decoder=decoders.WordPiece())
    yield "bert_wordpiece", t

    t = trained(models.WordLevel(unk_token="<unk>"), trainers.WordLevelTrainer(vocab_size=200, special_tokens=["<unk>"], show_progress=False),
                normalizer=normalizers.Sequence([normalizers.NFD(), normalizers.StripAccents(), normalizers.Strip()]),
                pre_tokenizer=pre_tokenizers.Sequence([pre_tokenizers.Whitespace(), pre_tokenizers.Punctuation(behavior="isolated"),
                                                       pre_tokenizers.Digits(individual_digits=False)]))
    yield "wordlevel_whitespace", t

    t = trained(models.BPE(unk_token="<unk>", continuing_subword_prefix="##", end_of_word_suffix="</w>"),
                trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>"], continuing_subword_prefix="##", end_of_word_suffix="</w>",
                                    show_progress=False),
                pre_tokenizer=pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.CharDelimiterSplit("-"),
                                                       pre_tokenizers.Digits(individual_digits=True)]),
                decoder=decoders.BPEDecoder(suffix="</w>"))
    yield "bpe_suffix_prefix", t

    t = trained(models.Unigram(), trainers.UnigramTrainer(vocab_size=200, unk_token="<unk>", special_tokens=["<unk>"], show_progress=False,
                                                          initial_alphabet=["<", ">"]),
                normalizer=normalizers.NFC(), pre_tokenizer=pre_tokenizers.Metaspace(prepend_scheme="always", split=False),
                decoder=decoders.Sequence([decoders.Metaspace(prepend_scheme="always", split=False), decoders.CTC()]))
    j = json.loads(t.to_str())
    vocab = j["model"]["vocab"]
    for b in range(256):
        vocab.append([f"<0x{b:02X}>", -20.0])
    j["model"]["byte_fallback"] = True
    yield "unigram_bytefallback_ctc", Tokenizer.from_str(json.dumps(j))


def main():
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rng = random.Random(1234)
    for name, tok in builders():
        if name != "repo_smollm" and not name.startswith("litertlm_"):
            with open(os.path.join(out, name + ".tokenizer.json"), "w", encoding="utf-8") as f:
                f.write(tok.to_str())
        size = tok.get_vocab_size(with_added_tokens=True)
        encodings = [{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids} for t in TEXTS]
        decodes = []
        special_ids = [i for i in range(size) if tok.id_to_token(i) in {a.content for a in tok.get_added_tokens_decoder().values() if a.special}]
        for e in encodings:
            for skip in (False, True):
                decodes.append({"ids": e["ids"], "skip": skip, "text": tok.decode(e["ids"], skip_special_tokens=skip)})
        for _ in range(30):
            ids = [rng.randrange(size + 3) for _ in range(rng.randrange(1, 12))] + rng.sample(special_ids, min(len(special_ids), 1))
            rng.shuffle(ids)
            for skip in (False, True):
                decodes.append({"ids": ids, "skip": skip, "text": tok.decode(ids, skip_special_tokens=skip)})
        tokens = [tok.id_to_token(i) for i in range(size)]
        lookups = [{"token": t, "id": tok.token_to_id(t)} for t in [tokens[0], tokens[min(17, size - 1)], tokens[-1], "NON_EXISTENT_TOKEN", "", "<mask>", "the"]]
        tokens = [t if t is not None else "" for t in tokens]
        # Large vocabularies: the first and last 50 tokens and every 97th one, by id.
        sample = sorted(set(range(min(50, size))) | set(range(max(0, size - 50), size)) | set(range(0, size, 97)))
        golden = {"name": name, "vocab_size": size, "token_samples": [[i, tokens[i]] for i in sample],
                  "encodings": encodings, "decodes": decodes, "lookups": lookups}
        with open(os.path.join(out, name + ".golden.json"), "w", encoding="utf-8") as f:
            json.dump(golden, f, ensure_ascii=False)
        print(f"{name}: vocab {size}, {len(encodings)} encodings, {len(decodes)} decodes")


if __name__ == "__main__":
    main()
