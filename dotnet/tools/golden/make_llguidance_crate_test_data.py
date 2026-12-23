#!/usr/bin/env python3
"""Records the tokenizer data of the ported llguidance 1.9.1 crate tests (tests/LLGuidance/LlgCrate*Tests.cs).

The crate's integration tests (parser/tests/test_json_*.rs, test_raw_parser.rs, test_stop.rs, test_bias_cache.rs) run
over llg_test_utils' token env: microsoft/Phi-3.5-mini-instruct's tokenizer.json through toktrie_hf_tokenizers'
ByteTokenizer, into_tok_env(Some(35000)). The llguidance 1.9.1 wheel's LLTokenizer(path, n_vocab=35000) builds the same
env, so it is the oracle for the C# port of that env (HfByteTokenizerEnv in LlgTestUtils.cs).

Output (in the given directory):
  phi35_tokenizer.json.gz  - the tokenizer.json (MIT license), gzip-compressed
  phi35_tok_env.json       - vocab size, EOS tokens, an md5 of every token's bytes and special flag, and the
                             tokenizations (tokenize_str) of probe strings, among them every input string of
                             test_stop.rs / test_raw_parser.rs / test_bias_cache.rs

Usage:
  python3 -m venv /tmp/llgvenv && /tmp/llgvenv/bin/pip install llguidance==1.9.1 tokenizers
  curl -L -o /tmp/phi35_tokenizer.json \
      https://huggingface.co/microsoft/Phi-3.5-mini-instruct/resolve/main/tokenizer.json
  /tmp/llgvenv/bin/python -I dotnet/tools/golden/make_llguidance_crate_test_data.py dotnet/tests/golden/llguidance \
      /tmp/phi35_tokenizer.json
"""

import gzip
import hashlib
import json
import os
import sys

from llguidance import LLTokenizer

PROBES = [
    # test_stop.rs
    "hello", "hello world", "\U0001FAE0", "hello\U0001FAE0\U0001FAB1world", "h e l l o w o r l d h e l l a",
    "heLLo world heLLa", "heLL\U0001FAE0world heLLa", "heLLo world heXLa", "heLLo wOrLd heXLa",
    "heLLLLLLL\U0001FAE0world heLLLLLLLLLLLa", "heQLo world heLLa", "heLLo world heQLa", "heLLo wOr[123]ld heQLa",
    "heLLo world he+La", "<|end|><|user|>", "hello<|system|><|end|>", "heLLo world heXL<|user|>",
    "he<|system|>LLo world heXLa",
    # test_raw_parser.rs
    ",,,,,,,", "fobarbazqu123", "fobarbazqu", "#", "?", "a#", "blahblahblahblahstopblah", "a",
    '{"someLongPropertyName":"123"}', '{"path":"/contributions/foo"}',
    '{"location":"https://example.com/firmware.bin","retrieveDate":"2022-01-01T12:00:00Z","retryInterval":300}',
    '{"foo":123,"baz":"hello"}', '{"bar":123}',
    # test_bias_cache.rs
    "abcdefghijklmnopEND", "abc", "hello world", "aaaaaaaaaa", "abcabc", "123", "-42", "3.14", '{"a":1}',
    '["x","y"]', "true", "null", '"hello"',
    # assorted JSON / text
    '{"a":1,"b":[true,false,null],"c":"\\u00e9\\n"}', "  leading spaces", "trailing  ", "tab\there", "new\nline",
    "\u00e9t\u00e9 \u4e2d\u6587 \U0001F600", "<s>x</s>", "-1.61e28", "8.231e-2", "1e-4", "-2e23",
]


def main():
    out_dir, tok_path = sys.argv[1], sys.argv[2]
    with open(tok_path, "rb") as f:
        raw = f.read()
    with gzip.GzipFile(os.path.join(out_dir, "phi35_tokenizer.json.gz"), "wb", compresslevel=9, mtime=0) as g:
        g.write(raw)
    tok = LLTokenizer(tok_path, n_vocab=35000)
    h = hashlib.md5()
    for i in range(tok.vocab_size):
        b = tok.decode_bytes([i])
        h.update(len(b).to_bytes(4, "little"))
        h.update(b)
        h.update(b"\x01" if tok.is_special_token(i) else b"\x00")
    data = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "vocab_size": tok.vocab_size,
        "eos_tokens": tok.eos_tokens,
        "token_bytes_md5": h.hexdigest(),
        "probes": [{"s": s, "tokens": tok.tokenize_str(s)} for s in PROBES],
    }
    with open(os.path.join(out_dir, "phi35_tok_env.json"), "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
