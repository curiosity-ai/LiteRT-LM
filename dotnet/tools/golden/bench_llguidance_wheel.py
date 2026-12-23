#!/usr/bin/env python3
"""Mask-computation timing of the llguidance 1.9.1 wheel for the setup of LLGuidanceMatcherTests.JsonSchemaMaskPerformance
(the 49152-token BPE vocabulary of runtime/components/testdata/tokenizer.json padded with LCG-generated words to 128000
tokens, a small JSON schema, one walk along a fixed JSON text). Usage:

  /tmp/lmvenv/bin/python -I dotnet/tools/golden/bench_llguidance_wheel.py <repo root>
"""
import json
import os
import sys
import time

from llguidance import LLMatcher, LLTokenizer, TokenizerWrapper


class Tok:
    def __init__(self, toks, specials):
        self.tokens = toks
        self.eos_token_id = 0
        self.bos_token_id = None
        self.special_token_ids = specials
        self._ids = {}
        for i, t in enumerate(toks):
            if i not in specials:
                self._ids.setdefault(t, i)
        self._max = max(len(t) for t in toks)

    def __call__(self, s):
        # greedy longest match (the C# side uses TokTrie.GreedyTokenize as its tokenize function)
        if isinstance(s, str):
            s = s.encode("utf-8")
        out = []
        i = 0
        while i < len(s):
            for n in range(min(self._max, len(s) - i), 0, -1):
                t = self._ids.get(s[i:i + n])
                if t is not None:
                    out.append(t)
                    i += n
                    break
            else:
                raise ValueError("untokenizable")
        return out


def main():
    repo = sys.argv[1]
    base = LLTokenizer(os.path.join(repo, "runtime", "components", "testdata", "tokenizer.json"), eos_token=0)
    words = []
    specials = []
    for i in range(base.vocab_size):
        b = base.decode_bytes([i])
        if base.is_special_token(i):
            specials.append(i)
        words.append(b)
    x = 3
    mask64 = (1 << 64) - 1

    def nxt(n):
        nonlocal x
        x = (x * 6364136223846793005 + 1442695040888963407) & mask64
        return (x >> 33) % n

    alpha = "abcdefghijklmnopqrstuvwxyz _\"{}:,0123456789ABCDEFGHIJ"
    while len(words) < 128000:
        n = 2 + nxt(7)
        words.append("".join(alpha[nxt(len(alpha))] for _ in range(n)).encode())
    tok = LLTokenizer(TokenizerWrapper(Tok(words, specials)))
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
                                               "tags": {"type": "array", "items": {"type": "string"}}},
              "required": ["name", "age", "tags"], "additionalProperties": False}
    text = '{"name": "Bob Smith", "age": 42, "tags": ["alpha", "beta gamma"]}'
    toks = tok.greedy_tokenize(text)
    g = LLMatcher.grammar_from_json_schema(json.dumps(schema, separators=(",", ":")))
    proto = LLMatcher(tok, g, log_level=0)

    def walk(warm):
        best = 1e9
        for _ in range(6):
            m = proto.deep_copy() if warm else LLMatcher(tok, g, log_level=0)
            t0 = time.perf_counter()
            for t in toks:
                m.compute_bitmask()
                assert m.consume_token(t), m.get_error()
            best = min(best, (time.perf_counter() - t0) / len(toks))
        return best

    cold = walk(False)
    warm = walk(True)
    print(f"wheel: JSON schema mask over {len(words)} tokens: cold {cold * 1e6:.0f} us/mask, "
          f"deep_copy {warm * 1e6:.0f} us/mask ({len(toks)} masks)")


if __name__ == "__main__":
    main()
