"""Builds the Gemma 4-like SentencePiece tokenizer of the ported llg_fc_tool_calls_test.cc.

Upstream's test loads runtime/components/testdata/gemma4_sentencepiece.model, which this checkout doesn't have. The
tests only depend on the ids of <eos> (1), <|tool_response> (50) and <turn|> (106) and on the Gemma 4 control tokens
being single pieces, so this trains a small BPE model (no dummy prefix, no whitespace folding, identity normalization,
byte fallback, like Gemma's) with Gemma 4's control tokens as user-defined symbols at those ids.

The trainer spec records the temporary input path, so rebuilds differ only there.

Usage: python make_gemma4_like_tokenizer.py <output .model>   (needs the sentencepiece package)
"""
import os
import shutil
import sys
import tempfile

import sentencepiece as spm

CORPUS = """The quick brown fox jumps over the lazy dog.
Sure, I will check the weather in Paris, London and Tokyo for you.
This is just plain text. Some html tags <div>some text</div> and more.
call:get_weather{location:Paris,unit:celsius} call:find_movies{genre:Action}
The answer is 42, and 1000.0 or 1e3 are numbers too; true, false and null are values.
I planted them. Done. It is sunny in Tokyo. Then Rome. First Paris.
Hello, how are you doing today? I am fine, thank you.
Let me check the stock price of GOOG and the time in New York.
{"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}
"""

# Gemma 4's control tokens at the ids the tests use; the other ids up to 106 are unused pieces.
SPECIAL = {48: "<|tool_call>", 49: "<tool_call|>", 50: "<|tool_response>", 51: "<tool_response|>", 52: '<|"|>',
           100: "<|channel>", 101: "<channel|>", 105: "<|turn>", 106: "<turn|>"}
VOCAB = 1200


def main():
    out = sys.argv[1]
    user_defined = [SPECIAL.get(i, f"<unused{i}>") for i in range(4, 107)]
    work = tempfile.mkdtemp()
    try:
        corpus = os.path.join(work, "corpus.txt")
        with open(corpus, "w", encoding="utf-8") as f:
            for _ in range(20):
                f.write(CORPUS)
        prefix = os.path.join(work, "tok")
        spm.SentencePieceTrainer.train(
            input=corpus, model_prefix=prefix, model_type="bpe", vocab_size=VOCAB, character_coverage=1.0,
            byte_fallback=True, pad_id=0, eos_id=1, bos_id=2, unk_id=3, pad_piece="<pad>", eos_piece="<eos>",
            bos_piece="<bos>", unk_piece="<unk>", user_defined_symbols=user_defined, split_digits=True,
            num_threads=1, hard_vocab_limit=False, add_dummy_prefix=False, remove_extra_whitespaces=False,
            normalization_rule_name="identity", minloglevel=2)
        sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
        for i, piece in SPECIAL.items():
            assert sp.id_to_piece(i) == piece, (i, sp.id_to_piece(i))
        assert sp.id_to_piece(1) == "<eos>"
        shutil.copy(prefix + ".model", out)
        print(f"{sp.vocab_size()} pieces -> {out}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
