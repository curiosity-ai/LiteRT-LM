"""Records HuggingFace tokenizer goldens with the `tokenizers` wheel 0.21.0 (the crate version upstream pins).

For the repository's test tokenizer.json and a set of small tokenizers trained here (one per family of components:
GPT-2 / Llama-3 byte-level BPE, Llama-2-style byte-fallback BPE, Metaspace + Unigram, BERT WordPiece, WordLevel,
suffix BPE, added tokens with every flag, UnicodeScripts, BPE dropout 1.0) and the repository's test SentencePiece
model converted like transformers 4.x's T5 / ALBERT converters (the Precompiled normalizer), writes the tokenizer.json and the encodings (add_special_tokens=False, as
upstream calls it), decodings (with and without skip_special_tokens), token <-> id lookups and the vocabulary.

The converted SentencePiece tokenizers are written with "precompiled_charsmap" set to SPM_CHARSMAP_PLACEHOLDER; the
test puts back the charsmap of runtime/components/testdata/sentencepiece.model (keeps 300 KB of base64 out of the
repository).

Usage: python make_hf_tokenizer_golden.py <litert-lm root> <output dir>   (pip install tokenizers==0.21.0 sentencepiece)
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

SPM_MODEL = "runtime/components/testdata/sentencepiece.model"
SPM_CHARSMAP_PLACEHOLDER = "@" + SPM_MODEL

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


def spm_converted(root, flavor):
    """The repository's Unigram SentencePiece model as transformers 4.x's T5Converter (SpmConverter) / AlbertConverter convert it."""
    from sentencepiece import sentencepiece_model_pb2
    m = sentencepiece_model_pb2.ModelProto()
    with open(os.path.join(root, SPM_MODEL), "rb") as f:
        m.ParseFromString(f.read())
    vocab = [(p.piece, p.score) for p in m.pieces]
    unk_id = m.trainer_spec.unk_id
    model = models.Unigram(vocab, unk_id, byte_fallback=False)
    tok = Tokenizer(model)
    charsmap = normalizers.Precompiled(m.normalizer_spec.precompiled_charsmap)
    if flavor == "t5":
        # SpmConverter.normalizer: Precompiled, then collapse runs of spaces.
        tok.normalizer = normalizers.Sequence([charsmap, normalizers.Replace(tokenizers.Regex(" {2,}"), " ")])
    else:
        # AlbertConverter.normalizer (keep_accents=False, do_lower_case=True).
        tok.normalizer = normalizers.Sequence([
            normalizers.Replace("``", '"'), normalizers.Replace("''", '"'), normalizers.NFKD(), normalizers.StripAccents(),
            normalizers.Lowercase(), charsmap, normalizers.Replace(tokenizers.Regex(" {2,}"), " ")])
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    return tok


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

    yield "spm_t5_precompiled", spm_converted(sys.argv[1], "t5")
    yield "spm_albert_precompiled", spm_converted(sys.argv[1], "albert")

    t = trained(models.Unigram(), trainers.UnigramTrainer(vocab_size=300, unk_token="<unk>", special_tokens=["<unk>"], show_progress=False),
                normalizer=normalizers.NFKC(),
                pre_tokenizer=pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.UnicodeScripts(),
                                                       pre_tokenizers.Metaspace(prepend_scheme="always")]),
                decoder=decoders.Metaspace(prepend_scheme="always"))
    yield "unigram_unicode_scripts", t

    # Dropout 1.0 skips every merge (deterministic); the BPE is otherwise llama2_bytefallback's.
    t = trained(models.BPE(unk_token="<unk>", dropout=1.0), trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>"], show_progress=False),
                pre_tokenizer=pre_tokenizers.Whitespace())
    yield "bpe_dropout_full", t


def write_golden(name, tok, out, rng, write_tokenizer=True):
    if write_tokenizer:
        text = tok.to_str()
        if name.startswith("spm_"):
            j = json.loads(text)
            for n in j["normalizer"]["normalizers"]:
                if n["type"] == "Precompiled":
                    n["precompiled_charsmap"] = SPM_CHARSMAP_PLACEHOLDER
            text = json.dumps(j, ensure_ascii=False)
        with open(os.path.join(out, name + ".tokenizer.json"), "w", encoding="utf-8") as f:
            f.write(text)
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


def component_texts():
    """Texts for the component golden: TEXTS, a sweep of the BMP and astral planes, and grapheme cluster edge cases."""
    texts = [t for t in TEXTS if t]
    bmp = [c for c in range(0x20, 0x10000) if not 0xD800 <= c <= 0xDFFF]
    for i in range(0, len(bmp), 7 * 64):
        texts.append("".join(chr(c) for c in bmp[i:i + 7 * 64:7]))
    texts.append("".join(chr(c) for c in range(0x10000, 0x30000, 331)))
    texts += [
        "e\u0301\u0302 o\u0308\u0304 \u1100\u1161\u11a8 \uac00\u11a8 \u0915\u094d\u0937 \u0e01\u0e33",
        "\U0001f468\u200d\U0001f469\u200d\U0001f467 \U0001f1ef\U0001f1f5\U0001f1fa \U0001f44d\U0001f3fd \u2764\ufe0f",
        "\r\n\n\r a\u200db \u00ad\u200b x\u0300\u0301\u0302\u0303\u0304 \uff21\uff22\uff23 \u2460\u2461 \u3300 \ufb01\ufb02",
        "\u2122\x1eg \u3042\u3099 \u30ab\u309a \u30fc\u30fc \u0041\u030a\u212b",
    ]
    return texts


def write_components_golden(root, out):
    """Precompiled (the repository's SentencePiece charsmap) normalize_str and UnicodeScripts pre_tokenize_str."""
    from sentencepiece import sentencepiece_model_pb2
    m = sentencepiece_model_pb2.ModelProto()
    with open(os.path.join(root, SPM_MODEL), "rb") as f:
        m.ParseFromString(f.read())
    precompiled = normalizers.Precompiled(m.normalizer_spec.precompiled_charsmap)
    scripts = pre_tokenizers.UnicodeScripts()
    cases = [{"text": t, "precompiled": precompiled.normalize_str(t),
              "unicode_scripts": [piece for piece, _ in scripts.pre_tokenize_str(t)]} for t in component_texts()]
    with open(os.path.join(out, "components.json"), "w", encoding="utf-8") as f:
        json.dump({"charsmap": SPM_CHARSMAP_PLACEHOLDER, "cases": cases}, f, ensure_ascii=False)
    print(f"components: {len(cases)} texts")


def main():
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rng = random.Random(1234)
    write_components_golden(sys.argv[1], out)
    for name, tok in builders():
        write_golden(name, tok, out, rng, write_tokenizer=name != "repo_smollm" and not name.startswith("litertlm_"))

if __name__ == "__main__":
    main()
