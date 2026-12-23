#!/usr/bin/env python3
"""Records golden data for the C# llguidance port, stage 2 (Earley parser, lark, JSON schema, Matcher).

The oracle is the llguidance 1.9.1 Python wheel (LLMatcher / LLTokenizer). Output (gzip-compressed JSON):

  matcher_cases.json.gz  - for many lark / regex / JSON-schema grammars (hand-written, plus the grammar and input
                           strings of the crate's own tests/test_lark.rs and tests/test_ll.rs calls of
                           lark_str_test*, lark_err_test, lark_ok): construction errors, validate_grammar results,
                           and walks over the stage-1 557-token vocabulary (greedy tokenizer) recording at every step
                           the mask (md5 of the bitmask bytes; full hex for some), is_accepting, is_stopped,
                           compute_ff_tokens, the consumed token and errors; random walks and walks along
                           tokenized input strings (accept / reject), and rollbacks.
  matcher_real_tok.json.gz - a few walks with the 49152-token BPE tokenizer from runtime/components/testdata
                           (full masks), to check the slicer and forced-token tokenization on a real vocabulary.

Usage:
  /tmp/lmvenv/bin/python -I dotnet/tools/golden/make_llguidance_matcher_golden.py dotnet/tests/golden/llguidance \
      path/to/llguidance-1.9.1   # crate source (tests/*.rs are read as data)
"""

import gzip
import hashlib
import json
import os
import random
import re
import sys

from llguidance import LLMatcher, LLTokenizer, TokenizerWrapper

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


class Tok:
    """Greedy longest-match tokenizer over a fixed vocabulary of byte strings; EOS is special."""

    def __init__(self, toks, eos):
        self.tokens = toks
        self.eos_token_id = eos
        self.bos_token_id = None
        self.special_token_ids = [eos]
        self._ids = {}
        for i, t in enumerate(toks):
            if i != eos:
                self._ids.setdefault(t, i)
        self._max = max(len(t) for t in toks)

    def __call__(self, s):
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


def load_vocab(golden_dir):
    d = json.load(open(os.path.join(golden_dir, "token_masks.json")))
    return [bytes.fromhex(x) for x in d["vocab"]]


def mk_tokenizer(vocab):
    toks = list(vocab) + [b"<|eos|>"]
    wrapped = Tok(toks, len(toks) - 1)
    return LLTokenizer(TokenizerWrapper(wrapped)), wrapped, len(toks) - 1


def short_err(e):
    if e is None:
        return None
    for cut in ("\n<backtrace>", "\n<state>"):
        i = e.find(cut)
        if i >= 0:
            e = e[:i]
    return e


def md5(b):
    return hashlib.md5(bytes(b)).hexdigest()[:16]


def bits(bm, n):
    return [i for i in range(n) if (bm[i // 8] >> (i % 8)) & 1]


def step_info(m, n_tok, full):
    bm = m.compute_bitmask()
    r = {"m": md5(bm), "a": int(m.is_accepting()), "s": int(m.is_stopped())}
    if full:
        r["h"] = bytes(bm).hex()
    ff = m.compute_ff_tokens()
    if ff:
        r["ff"] = ff
    if m.is_error():
        r["e"] = short_err(m.get_error())
    return r, bits(bm, n_tok)


def walk_tokens(tok, grammar, tokens, n_tok, full=False, rollback=True):
    """Walk along a token list; stop at the first rejected token (recording the error)."""
    m = LLMatcher(tok, grammar, log_level=0)
    steps = []
    for t in tokens:
        info, _ = step_info(m, n_tok, full)
        info["t"] = t
        ok = m.consume_tokens([t])
        if not ok:
            info["x"] = 1
            info["e"] = short_err(m.get_error())
            steps.append(info)
            return {"tokens": tokens, "steps": steps}
        steps.append(info)
    info, _ = step_info(m, n_tok, full)
    steps.append(info)
    res = {"tokens": tokens, "steps": steps}
    if rollback and len(tokens) >= 2 and not m.is_error():
        k = min(3, len(tokens) - 1)
        ok = m.rollback(k)
        info, _ = step_info(m, n_tok, full)
        info["ok"] = int(bool(ok))
        info["n"] = k
        if m.is_error():
            info["e"] = short_err(m.get_error())
        res["rb"] = info
    return res


def random_walk(tok, grammar, n_tok, rng, max_steps, full=False):
    m = LLMatcher(tok, grammar, log_level=0)
    steps = []
    tokens = []
    for _ in range(max_steps):
        info, allowed = step_info(m, n_tok, full)
        if m.is_stopped() or m.is_error():
            steps.append(info)
            break
        ff = info.get("ff")
        if ff and rng.random() < 0.5:
            t = ff[0]
        else:
            choices = [t for t in allowed]
            if not choices:
                steps.append(info)
                break
            t = rng.choice(choices)
        info["t"] = t
        tokens.append(t)
        ok = m.consume_tokens([t])
        if not ok:
            info["x"] = 1
            info["e"] = short_err(m.get_error())
            steps.append(info)
            break
        steps.append(info)
    else:
        info, _ = step_info(m, n_tok, full)
        steps.append(info)
    res = {"tokens": tokens, "steps": steps, "random": 1}
    if len(tokens) >= 2 and not m.is_error():
        k = min(2, len(tokens) - 1)
        ok = m.rollback(k)
        info, _ = step_info(m, n_tok, full)
        info["ok"] = int(bool(ok))
        info["n"] = k
        if m.is_error():
            info["e"] = short_err(m.get_error())
        res["rb"] = info
    return res


# ---------------------------------------------------------------- grammars

LARK = [
    # (grammar, [inputs])
    ('start: "hello" | "world" NUM\nNUM: /[0-9]+/', ["hello", "world12", "world", "worldx", "hel"]),
    ('start: /a+b/', ["ab", "aaab", "b", "aaa"]),
    ('start: foo bar\nfoo: "foo"\nbar: "bar" | "baz"', ["foobar", "foobaz", "fooba", "foobax"]),
    ('start: item+\nitem: "a" | "b" "c"', ["abcabc", "aaa", "bcbc", "ba"]),
    ('start: "A" "!"\n%ignore /[ \\t]+/', ["A!", "A  !", " A!", "A\t!"]),
    ('%llguidance { "allow_initial_skip": true }\nstart: "A" "!"\n%ignore /[ \\t]+/', [" A!", "A !"]),
    ('%llguidance { "ignore_once": true }\nstart: "A" "!"\n%ignore /[ \\t]{1,2}/', ["A!", "A !", "A  !", "A   !"]),
    ('start: "A: " NUMBER\nNUMBER: /[0-9]+/\n%ignore /[ \\t]+/', ["A: 5", "A:  56", "A: 5x"]),
    ('start: x x\nx: /[a-z]+/ | /[0-9]+/\n%ignore " "', ["ab 12", "ab cd", "12 34", "ab"]),
    ('start: "a"~3', ["aaa", "aa", "aaaa"]),
    ('start: "a"~2..4 "b"', ["aab", "aaaab", "ab", "aaaaab"]),
    ('start: "x"{2,} "y"', ["xxy", "xy", "xxxxxxy"]),
    ('start: "x"{,3} "y"', ["y", "xxxy", "xxxxy"]),
    ('start: "x"{3} "y"', ["xxxy", "xxy"]),
    ('start: ("ab" | "cd")* "e"', ["e", "abcde", "abe", "ace"]),
    ('start: ["opt"] "end"', ["end", "optend", "opend"]),
    ('start: "abc"i', ["abc", "ABC", "aBc", "abd"]),
    ('start: /(?i)hello/ " " /[0-9]{2,3}/', ["HeLLo 12", "hello 1234", "hello 1"]),
    ('start: "a".."f"+', ["abcdef", "fab", "g"]),
    ('start: /[^"\\\\]*/ "\\""', ['abc"', '"', 'a\\"']),
    ('start: A B\nA: "a" | "aa"\nB: "b" | "ab"', ["ab", "aab", "aaab"]),
    ('start: KEYWORD | IDENT\nKEYWORD: "while"\nIDENT: /[a-z]+/', ["while", "whilex", "foo"]),
    ('start: (KEYWORD | IDENT) " "\nKEYWORD: "if"\nIDENT: /[a-z]+/', ["if ", "iff ", "i "]),
    ('start: FOO\nFOO: /[a-z]+/ & /.*a.*/', ["bab", "bbb", "a"]),
    ('start: FOO\nFOO: /[a-z]+/ & ~/.*q.*/', ["abc", "aqb"]),
    ('start: /[a-z]+/ ~/x/', ["ab"]),
    ('start: text\ntext[stop="END"]: /.*/', ["helloEND", "END", "hello"]),
    ('start: text "!"\ntext[stop="END"]: /[a-z ]*/', ["ab END!", "abEND!"]),
    ('start: text "!"\ntext[suffix="END"]: /[a-z ]*/', ["ab END!", "abEND!"]),
    ('start: text\ntext[stop=/[.!]/]: /[a-z ]*/', ["ab cd.", "ab!", "ab"]),
    ('start: text\ntext[lazy]: /a+b?/', ["a", "ab", "aab"]),
    ('start: "x" text "y"\ntext[stop="", max_tokens=3]: /[a-z]*/', ["xabcy", "xy"]),
    ('start: foo\nfoo[capture]: "abc"', ["abc"]),
    ('start: foo "." bar\nfoo[capture="F"]: /[a-z]+/\nbar[capture]: /[0-9]+/', ["ab.12"]),
    ('start: gen\ngen[stop="\\n", max_tokens=5]: /.*/', ["hello\n", "aaaaaaaaaaaaaaaaaaaaaa\n"]),
    ('start: num\nnum[temperature=0.5]: /[0-9]+/', ["12"]),
    ('start: "a" sub\nsub[temperature=0.7]: %lark { start: "b" "c" }', ["abc"]),
    ('start: "[" @sub "]"\n', []),  # unknown grammar -> error
    ('start: "pre " %json { "type": "integer" } " post"', ["pre 12 post", "pre -1 post", "pre x post"]),
    ('start: "x=" %json { "type": "boolean" }', ["x=true", "x=false", "x=null"]),
    ('start: "data: " d\nd: %json { "type": "object", "properties": { "a": { "type": "integer" } }, "required": ["a"] }',
     ['data: {"a":1}', 'data: {"a": 12}', 'data: {}']),
    ('start: %lark {\n  start: "a" | "b"\n} "!"', ["a!", "b!", "c!"]),
    ('start: "{" %lark { start: x ("," x)*\nx: /[0-9]+/ } "}"', ["{1,2}", "{1}", "{}"]),
    ('start: <[100-110]>*', []),
    ('start: "a" <[*]>', []),
    ('start: <[^97]>+', []),
    ('start: %regex { "substring_words": "the quick brown fox jumps" }', ["quick brown", "the", "fox jump", ""]),
    ('start: %regex { "substring_chars": "abcdef" }', ["bcd", "ace", "abcdef"]),
    ('start: %regex { "substring_chunks": ["ab", "cd", "ef"] }', ["abcd", "cdef", "bc"]),
    ('start: q::0x0\nq::_: "a" q::incr(_) %if lt(_, 3) | "b" %if eq(_, 3)', ["aaab", "ab", "aaaab"]),
    ('start: s::0x0\ns::_: "(" s::incr(_) ")" s::_ %if lt(_, 2) | ""', ["()", "(())", "((()))", "()()"]),
    ('start: r::0\nr::_: "x" r::set_bit(0) %if bit_clear(0) | "y" %if bit_set(0)', ["xy", "y", "xxy"]),
    ('start: /\\d+/ "." /\\d+/', ["12.5", "١.٢", "1."]),
    ('start: /\\w+/', ["abc", "żółw", "a b"]),
    ('start: /./ /./', ["ab", "ąę", "😀a"]),
    ('start: "😀" | "żółw"', ["😀", "żółw", "żó"]),
    ('start: "a" | "a" "b"', ["a", "ab"]),
    ('start: x\nx: x "a" | "a"', ["a", "aaaa"]),
    ('start: x\nx: "a" x | "a"', ["a", "aaaa"]),
    ('start: e\ne: e "+" t | t\nt: t "*" f | f\nf: "(" e ")" | /[0-9]+/', ["1+2*3", "(1+2)*3", "1+", "((1))"]),
    ('start: "ab" "cd" "ef"', ["abcdef", "abcd"]),
    ('start: "abc" x\nx: "def" | "deg"', ["abcdef", "abcdeg"]),
    ('start: "a" /b+/ "c"', ["abbbc", "ac"]),
    ('start: WORD ("," WORD)*\n%import common.WORD\n%ignore " "', ["a, bc,d", "a,", "a b"]),
    ('start: NUMBER\n%import common.NUMBER', ["12", "1.5e3", ".5", "1."]),
    ('start: SIGNED_FLOAT\n%import common.SIGNED_FLOAT', ["-1.5", "+2e5", "3"]),
    ('start: ESCAPED_STRING\n%import common.ESCAPED_STRING', ['"ab\\"c"', '"abc', 'abc']),
    ('start: CNAME | INT\n%import common (CNAME, INT)', ["_ab1", "12", "1a"]),
    ('start: "<|eos|>"', []),
    ('start: <|eos|> "a"', []),
    ('start: "x" <|eos|>', []),
    ('start: /[a-c]{1,3}/ "|" /[0-9]{1,2}/', ["abc|12", "a|1", "abcd|1"]),
    ('start: "id: " /[0-9a-f]{8}/', ["id: 0123abcd", "id: 012"]),
    ('start: list\nlist: "[" [item ("," item)*] "]"\nitem: /[0-9]+/ | list', ["[]", "[1,[2,[]],3]", "[1,]"]),
    ('start: ws "x" ws\nws: /[ \\n]*/', ["x", "  x\n", " \n x"]),
    ('start: line+\nline: /[a-z]*/ "\\n"', ["ab\ncd\n", "\n\n", "ab"]),
    ('start: "a" b\nb: "" | "b"', ["a", "ab"]),
    ('start: x+\nx[max_tokens=2]: /[a-z]+/ " "', ["ab cd ", "abcdefgh "]),
    ('start: "say:" quoted\nquoted[stop="\\"", stop_capture="q"]: /[a-z]*/', ['say:abc"']),
    ('start: /[0-9]/ /[0-9]/ /[0-9]/', ["123", "12"]),
    ('start: "true" | "false" | "null"', ["true", "fal", "nul"]),
    ('start: A\nA: "ab" | "abc" | "abcd"', ["ab", "abc", "abcd", "abcde"]),
    ('start: A "d"\nA: "ab" | "abc"', ["abd", "abcd"]),
    ('start: /(ab)*/ "c"', ["c", "ababc", "abac"]),
    ('start: /a{3,5}/', ["aaa", "aaaaa", "aaaaaa"]),
    ('start: /[\\u0100-\\u017f]+/', ["łż", "ab"]),
    ('start: /(?s:.)*X/', ["abc\nX", "X"]),
    ('start: "x"+ "y"+', ["xxyy", "xy", "yx"]),
]

LARK_ERRORS = [
    'root: "abc" "def"',
    'start: foo\nfoo: bar',
    'start: FOO\nFOO: "a" | BAR',
    'start: /[abc/',
    'start: /[abc]/l',
    'start: "d".."a"',
    'start: <[100-200-300]>',
    'start: <[,]>',
    'start: <[200-100]>',
    'start: <[^*]>',
    'start: <[1,*]>',
    'start: <|nosuchtoken|>',
    'start: %json {',
    'start: %json []',
    'start: %json { "if": {} }',
    '%llguidance { "no_forcing": "yadda-dada"}\nstart: "a" | "b"',
    'start: %regex { "foobar": true }',
    'start: %regex { "substring_words": "aa", "substring_chars": "bb" }',
    'start: %regex {  }',
    'start: foo\nfoo[stop="a", suffix="b"]: /.*/',
    'start: foo\nfoo[bar=1]: /.*/',
    'start: foo\nfoo: "a"\nfoo: "b"',
    'start: A\nA: "a"\nA: "b"',
    'start: A\nA: A "x"',
    'start: "a" & "b"',
    'start: A\nA: "a" %if eq(_, 1)',
    'start: x::1\nx: "a"',
    'start: x\nx::_: "a"',
    'start: @123',
    'start: "a"~5..2',
    'start: "a"{0}',
    'start: foo{1,2}\nfoo: "a"',
    '%import common.FOO\nstart: FOO',
    'start: "a"\n%declare foo',
    'start: "abc" (',
    'start: "a\\qb"',
    'start: "a" | ',
    'start: foo\nfoo[capture, stop_capture="x"]: /.*/',
    'start: "' + 'a' * 10 + '" @@@',
]

REGEXES = [
    ("[a-z]+@[a-z]+\\.(com|org)", ["foo@bar.com", "a@b.org", "foo@bar"]),
    ("\\d{3}-\\d{4}", ["123-4567", "12-3456"]),
    ("(true|false|null)", ["true", "null", "nul"]),
    ("[A-Z][a-z]*( [A-Z][a-z]*)*", ["Hello World", "Hello world"]),
    ("a/b/c", ["a/b/c"]),
    ("(?i)abc", ["AbC"]),
    ("x*", ["", "xxx"]),
    ("[^\\n]{0,10}\\n", ["hello\n", "aaaaaaaaaaaaa\n"]),
    ("(ab|a)(bc|c)", ["abc", "abbc"]),
    ("\\p{Greek}+", ["αβ", "ab"]),
]

JSON_SCHEMAS = [
    ({"type": "integer"}, [1, -5, 1.5, "1", 1234567890123]),
    ({"type": "number"}, [1, -1.5, 1e10, 0.001, "x"]),
    ({"type": "string"}, ["abc", "", "with \"quote\"", "\n", 1]),
    ({"type": "boolean"}, [True, False, None]),
    ({"type": "null"}, [None, 0]),
    ({"type": ["integer", "string"]}, [1, "a", 1.5, None]),
    ({"enum": ["red", "green", 3, None, True]}, ["red", 3, None, True, "blue", 4]),
    ({"const": {"a": [1, 2]}}, [{"a": [1, 2]}, {"a": [1]}]),
    ({"const": "x\ny"}, ["x\ny", "xy"]),
    ({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}}, "required": ["a"]},
     [{"a": 1}, {"a": 1, "b": "x"}, {"b": "x"}, {"a": "1"}, {}]),
    ({"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": False},
     [{"a": 1}, {}, {"a": 1, "b": 2}]),
    ({"type": "object", "additionalProperties": {"type": "integer"}}, [{"x": 1, "y": 2}, {"x": "a"}, {}]),
    ({"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": {"type": "boolean"}},
     [{"a": 1, "b": True}, {"b": False, "a": 2}, {"b": 1}]),
    ({"type": "object", "patternProperties": {"^x": {"type": "integer"}}, "additionalProperties": False},
     [{"x1": 1}, {"y": 1}]),
    ({"type": "object", "minProperties": 1, "maxProperties": 2}, [{}, {"a": 1}, {"a": 1, "b": 2, "c": 3}]),
    ({"type": "array", "items": {"type": "integer"}}, [[], [1, 2, 3], [1, "a"]]),
    ({"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3}, [["a"], ["a", "b"], ["a", "b", "c", "d"]]),
    ({"type": "array", "prefixItems": [{"type": "integer"}, {"type": "string"}], "items": False},
     [[1, "a"], [1], [1, "a", 2]]),
    ({"type": "array", "prefixItems": [{"const": 1}], "items": {"type": "boolean"}}, [[1, True, False], [1], [2]]),
    ({"type": "string", "minLength": 2, "maxLength": 4}, ["ab", "abcd", "a", "abcde"]),
    ({"type": "string", "pattern": "^[a-z]+[0-9]$"}, ["abc1", "1"]),
    ({"type": "string", "pattern": "a+"}, ["xaaay", "bbb"]),
    ({"type": "string", "format": "date"}, ["2024-01-31", "2024-13-01"]),
    ({"type": "string", "format": "date-time"}, ["2024-01-31T12:30:00Z", "2024-01-31"]),
    ({"type": "string", "format": "time"}, ["12:30:00Z", "25:00:00Z"]),
    ({"type": "string", "format": "email"}, ["a@b.com", "ab.com"]),
    ({"type": "string", "format": "uuid"}, ["123e4567-e89b-12d3-a456-426614174000", "123"]),
    ({"type": "string", "format": "ipv4"}, ["192.168.0.1", "256.1.1.1"]),
    ({"type": "string", "format": "uri"}, ["https://x.org/a?b=1", "not a uri"]),
    ({"type": "string", "format": "unknown-format"}, ["x"]),
    ({"type": "integer", "minimum": 5, "maximum": 100}, [5, 100, 4, 101, 50]),
    ({"type": "integer", "exclusiveMinimum": 5, "exclusiveMaximum": 10}, [6, 9, 5, 10]),
    ({"type": "integer", "minimum": -20, "maximum": -3}, [-3, -20, -2, -21]),
    ({"type": "number", "minimum": 0.5, "maximum": 2.5}, [0.5, 2.5, 0.4, 3]),
    ({"type": "number", "exclusiveMinimum": 0}, [0.1, 0, -1]),
    ({"type": "integer", "multipleOf": 3}, [9, 10, -6]),
    ({"type": "number", "multipleOf": 0.25}, [1.25, 1.3]),
    ({"anyOf": [{"type": "integer"}, {"type": "string", "maxLength": 2}]}, [1, "ab", "abc"]),
    ({"oneOf": [{"type": "integer"}, {"type": "boolean"}]}, [1, True, "x"]),
    ({"allOf": [{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
                {"properties": {"b": {"type": "string"}}}]}, [{"a": 1, "b": "x"}, {"b": "x"}]),
    ({"$defs": {"pos": {"type": "integer", "minimum": 1}}, "type": "array", "items": {"$ref": "#/$defs/pos"}},
     [[1, 2], [0]]),
    ({"definitions": {"node": {"type": "object", "properties": {"v": {"type": "integer"},
                                                                 "next": {"anyOf": [{"$ref": "#/definitions/node"}, {"type": "null"}]}},
                               "required": ["v", "next"], "additionalProperties": False}},
      "$ref": "#/definitions/node"}, [{"v": 1, "next": None}, {"v": 1, "next": {"v": 2, "next": None}}]),
    ({"type": "object", "properties": {"name": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}},
      "required": ["name", "tags"], "additionalProperties": False}, [{"name": "x", "tags": ["a", "b"]}]),
    ({"x-guidance": {"whitespace_flexible": False}, "type": "object", "properties": {"a": {"type": "integer"}}},
     [{"a": 1}]),
    ({"x-guidance": {"item_separator": ", ", "key_separator": ": ", "whitespace_flexible": False},
      "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "array", "items": {"type": "integer"}}}},
     [{"a": 1, "b": [1, 2]}]),
    ({"x-guidance": {"whitespace_pattern": "[ ]?"}, "type": "array", "items": {"type": "integer"}}, [[1, 2]]),
    ({"x-guidance": {"lenient": True}, "type": "string", "format": "weird"}, ["x"]),
    ({"x-guidance": {"coerce_one_of": True}, "oneOf": [{"type": "integer"}, {"type": "number"}]}, [1]),
    ({"type": "object", "properties": {"a": {"type": "string", "enum": ["x", "y"]}, "b": {"const": 5}},
      "required": ["a", "b"]}, [{"a": "x", "b": 5}]),
    ({}, [1, "a", {"b": [None]}]),
    (True, [1]),
    ({"type": "object"}, [{}, {"k": "v"}]),
    ({"type": "array"}, [[], [1, "a"]]),
    ({"not": {"type": "integer"}}, []),
    ({"type": "string", "enum": ["a\"b", "é"]}, ["a\"b", "é"]),
    ({"type": "object", "properties": {"a": {"type": "object", "properties": {"b": {"type": "object",
      "properties": {"c": {"type": "integer"}}}}}}}, [{"a": {"b": {"c": 1}}}]),
    ({"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "maxItems": 2}, [[[1.5], []]]),
    ({"type": "integer", "minimum": 0, "maximum": 0}, [0, 1]),
    ({"type": "number", "minimum": 1e3}, [1000, 999.9]),
    ({"type": "string", "minLength": 3}, ["abc", "ab"]),
    ({"type": "string", "maxLength": 0}, ["", "a"]),
    ({"anyOf": [{"$ref": "#/$defs/a"}, {"$ref": "#/$defs/b"}], "$defs": {"a": {"type": "string"}, "b": {"type": "integer"}}},
     ["x", 2]),
    ({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a", "b"]}, [{"a": 1, "b": 2}]),
    ({"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
      "properties": {"a": {"type": "array", "items": [{"type": "integer"}], "additionalItems": False}}},
     [{"a": [1]}]),
]

JSON_ERRORS = [
    {"type": "foo"},
    {"$ref": "#/$defs/missing"},
    {"type": "integer", "minimum": 10, "maximum": 5},
    {"type": "string", "minLength": 5, "maxLength": 2},
    {"type": "array", "minItems": 3, "maxItems": 1},
    {"allOf": [{"type": "integer"}, {"type": "string"}]},
    {"type": "string", "pattern": "[a-"},
    {"if": {"type": "integer"}},
    {"type": "integer", "multipleOf": 0},
    {"x-guidance": {"foo": 1}},
    {"type": "object", "required": ["a"], "properties": {"a": False}},
    {"enum": []},
    [],
    {"type": "number", "exclusiveMinimum": 5, "exclusiveMaximum": 5},
]


# serde_json error messages / positions (IoRead positions for %json and %regex in lark)
SERDE_REGEX = ['{"foobar":1}', '{"foobar" :1}', '{ "foobar"  :  1}', '{"substring_words":true}', '{"substring_words": 1}',
               '{"substring_words": [1,2]}', '{"substring_words": {"a":1}}', '[1]', '5', '"x"', '{"substring_words": -1}',
               '{"substring_words": 1.5}', '{"substring_words":1e3}', '{"substring_words":"a","substring_words":"b"}',
               '{"substring_words":"a",}', '{"substring_words":"\\q"}', '{"substring_words"}', '{"substring_words":',
               '{"substring_words": "a"', '{"substring_words": tru}', 'true', 'null', '[]', '["a"]', '[["a"], 5]',
               '[["a"], "b", "c", 1]', '{"substring_chunks": ["a", true]}', '{"substring_chunks": ["a", "b"}',
               '{"substring_words":-}', '{"substring_words":1e400}', '{"substring_chunks":["a",]}',
               '{"substring_chunks": "a"}', '{"substring_chunks": {}}']
SERDE_JSON = ['{', '{ foo', '[1,', '[1 2]', '{"a":1,}', '[1,]', '"abc', '"a\\qb"', 'tru', '01', '1.', '-', '1e',
              '{"a" 1}', '{"a":}', '[}', '"\\ud800"', '"\\u12"', '1e999', '"\x01"', '[\n1,\n  x]', '{1:2}', ']', 'nul',
              '"\\ud800\\u0041"', '"\\udc00"', '-x', '[[[[', '{"a":1 "b":2}', '5x', '[' * 130 + ']' * 130,
              '{"a":1.5e-400}', '{"a":123456789012345678901234567890}']
LARK_ERRORS += ['start: %regex ' + r for r in SERDE_REGEX] + ['start: %json ' + j for j in SERDE_JSON]

JSON_ERRORS += [
    {"$schema": "https://json-schema.org/draft-04/schema#", "type": "integer"},
    {"$schema": "http://json-schema.org/schema#", "type": "integer"},
    {"$schema": "http://json-schema.org/draft-07/schema#", "type": "integer", "contains": {}},
    {"$schema": "https://json-schema.org/draft/2019-09/schema", "type": "array", "unevaluatedItems": False},
    {"type": "array", "prefixItems": [{"type": "integer"}], "dependencies": {}},
    {"type": "object", "properties": {"a": {}}, "dependentRequired": {}, "propertyNames": {}},
    {"$defs": {"x": {"$ref": "http://e.com/a"}}, "type": "integer"},
    {"$id": "http://x.com/r.json", "$ref": "#/$defs/a",
     "$defs": {"a": {"$id": "sub/", "$ref": "b.json"}, "b": {"$id": "http://x.com/sub/b.json", "type": "string"}}},
    {"$ref": "#/$defs/a", "$defs": {"a": {"$ref": "#/$defs/missing"}}},
    {"$ref": "#foo"},
    {"$ref": "#/items/x", "items": [1]},
    {"$ref": "#", "type": "object"},
    {"$ref": 5},
    {"type": "number", "minimum": 1.7976931348623157e308},
    {"type": "number", "minimum": 123456789012345678901234567890},
]


# referencing: $id-relative refs, $anchor, draft-04 ids, pointer escapes
JSON_SCHEMAS += [
    ({"$ref": "#a", "$defs": {"x": {"$anchor": "a", "type": "integer", "maximum": 50}}}, [7]),
    ({"$id": "http://ex.com/root.json", "type": "object", "properties": {"p": {"$ref": "item.json"}},
      "$defs": {"it": {"$id": "item.json", "type": "string", "maxLength": 3}}}, [{"p": "ab"}]),
    ({"$schema": "http://json-schema.org/draft-04/schema#", "definitions": {"x": {"id": "#xx", "type": "boolean"}},
      "type": "array", "items": {"$ref": "#xx"}}, [[True, False]]),
    ({"$defs": {"a/b": {"type": "integer"}, "c~d": {"type": "null"}, "e f": {"type": "boolean"}},
      "anyOf": [{"$ref": "#/$defs/a~1b"}, {"$ref": "#/$defs/c~0d"}, {"$ref": "#/$defs/e%20f"}]}, [1, None, True]),
    ({"$ref": "#/$defs/n", "$defs": {"n": {"type": "object", "properties": {"next": {"$ref": "#/$defs/n"}, "v": {"type": "integer"}}}}},
     [{"v": 1, "next": {"v": 2}}]),
    ({"type": "object", "patternProperties": {"^x": {"type": "integer"}}, "properties": {"xa": {"minimum": 3}},
      "additionalProperties": False}, [{"xa": 5, "xb": 1}]),
    ({"type": "number", "minimum": 0.1, "maximum": 2.5e1, "multipleOf": 0.5}, [0.5, 25]),
]


# ---------------------------------------------------------------- crate tests as data

def parse_rust_string(s, i):
    """Parse a Rust string literal at s[i]; returns (value, new_index) or None."""
    if s.startswith("r#\"", i):
        j = s.index("\"#", i + 3)
        return s[i + 3:j], j + 2
    if s.startswith("r\"", i):
        j = s.index("\"", i + 2)
        return s[i + 2:j], j + 1
    if s[i] == "\"":
        out = []
        j = i + 1
        while s[j] != "\"":
            c = s[j]
            if c == "\\":
                n = s[j + 1]
                if n == "n":
                    out.append("\n")
                elif n == "t":
                    out.append("\t")
                elif n == "r":
                    out.append("\r")
                elif n == "0":
                    out.append("\0")
                elif n in "\\\"'":
                    out.append(n)
                elif n == "u":
                    k = s.index("}", j)
                    out.append(chr(int(s[j + 3:k], 16)))
                    j = k + 1
                    continue
                elif n == "x":
                    out.append(chr(int(s[j + 2:j + 4], 16)))
                    j += 4
                    continue
                elif n == "\n":
                    j += 2
                    while s[j] in " \t\n":
                        j += 1
                    continue
                else:
                    return None
                j += 2
            else:
                out.append(c)
                j += 1
        return "".join(out), j + 1
    return None


def parse_args(s, i):
    """Parse call arguments starting after '('; supports string literals, bools and &[...] string lists."""
    args = []
    while True:
        while s[i] in " \t\n,":
            i += 1
        if s[i] == ")":
            return args, i + 1
        r = parse_rust_string(s, i)
        if r:
            args.append(r[0])
            i = r[1]
            continue
        if s.startswith("true", i):
            args.append(True)
            i += 4
            continue
        if s.startswith("false", i):
            args.append(False)
            i += 5
            continue
        if s.startswith("&[", i):
            i += 2
            lst = []
            while True:
                while s[i] in " \t\n,":
                    i += 1
                if s[i] == "]":
                    i += 1
                    break
                r = parse_rust_string(s, i)
                if not r:
                    return None, i
                lst.append(r[0])
                i = r[1]
            args.append(lst)
            continue
        return None, i


def extract_crate_tests(crate_dir):
    out = []
    for fn in ["test_lark.rs", "test_ll.rs"]:
        src = open(os.path.join(crate_dir, "tests", fn)).read()
        for mt in re.finditer(r"\b(lark_str_test_many|lark_str_test_many_quiet|lark_str_test|lark_err_test|lark_ok)\(", src):
            name = mt.group(1)
            try:
                args, _ = parse_args(src, mt.end())
            except (ValueError, IndexError):
                continue
            if args is None or not args or not isinstance(args[0], str):
                continue
            g = args[0]
            if name in ("lark_str_test_many", "lark_str_test_many_quiet") and len(args) >= 3:
                acc = [x for x in args[1]]
                rej = [x[len("FINAL_REJECT:"):] if x.startswith("FINAL_REJECT:") else x for x in args[2]]
                out.append({"src": fn, "fn": name, "g": g, "accept": acc, "reject": rej})
            elif name == "lark_str_test" and len(args) >= 3 and isinstance(args[1], bool) and isinstance(args[2], str):
                out.append({"src": fn, "fn": name, "g": g, "accept": [args[2]] if args[1] else [],
                            "reject": [] if args[1] else [args[2]]})
            elif name == "lark_err_test" and len(args) >= 2 and isinstance(args[1], str):
                out.append({"src": fn, "fn": name, "g": g, "err_substr": args[1]})
            elif name == "lark_ok":
                out.append({"src": fn, "fn": name, "g": g})
    return out


# ---------------------------------------------------------------- driver

def tokenize_input(wtok, s):
    try:
        return wtok(s.encode("utf-8"))
    except ValueError:
        return None


def make_case(tok, wtok, n_tok, grammar, inputs, rng, kind, extra=None):
    m = LLMatcher(tok, grammar, log_level=0)
    case = {"kind": kind, "g": grammar}
    if extra:
        case.update(extra)
    v = LLMatcher.validate_grammar_with_warnings(grammar, tok)
    case["v"] = [int(v[0]), [short_err(x) for x in v[1]]]
    if m.is_error():
        case["err"] = short_err(m.get_error())
        return case
    walks = []
    for s in inputs:
        toks = tokenize_input(wtok, s)
        if toks is None:
            continue
        w = walk_tokens(tok, grammar, toks, n_tok, full=len(walks) == 0)
        w["input"] = s
        # accepted = all tokens consumed and accepting at the end
        last = w["steps"][-1]
        w["acc"] = int("x" not in last and bool(last["a"]))
        walks.append(w)
    for k in range(2):
        walks.append(random_walk(tok, grammar, n_tok, rng, 12))
    case["walks"] = walks
    return case


def main():
    golden_dir = sys.argv[1]
    crate_dir = sys.argv[2]
    rng = random.Random(1234)
    vocab = load_vocab(golden_dir)
    tok, wtok, eos = mk_tokenizer(vocab)
    n_tok = eos + 1
    cases = []
    for g, inputs in LARK:
        cases.append(make_case(tok, wtok, n_tok, g, inputs, rng, "lark"))
    for g in LARK_ERRORS:
        cases.append(make_case(tok, wtok, n_tok, g, [], rng, "lark"))
    for rx, inputs in REGEXES:
        cases.append(make_case(tok, wtok, n_tok, LLMatcher.grammar_from_regex(rx), inputs, rng, "regex"))
    for schema, values in JSON_SCHEMAS + [(s, []) for s in JSON_ERRORS]:
        g = LLMatcher.grammar_from_json_schema(json.dumps(schema)) if isinstance(schema, dict) else \
            '{ "grammars": [{ "json_schema": ' + json.dumps(schema) + ' }] }'
        inputs = []
        for v in values:
            inputs.append(json.dumps(v, separators=(",", ":"), ensure_ascii=False))
            inputs.append(json.dumps(v, ensure_ascii=False))
        cases.append(make_case(tok, wtok, n_tok, g, inputs, rng, "json"))
    crate = extract_crate_tests(crate_dir)
    for t in crate:
        inputs = t.get("accept", []) + t.get("reject", [])
        extra = {"src": t["src"], "fn": t["fn"]}
        if "err_substr" in t:
            extra["err_substr"] = t["err_substr"]
        if "accept" in t:
            extra["rust_accept"] = t["accept"]
            extra["rust_reject"] = t["reject"]
        cases.append(make_case(tok, wtok, n_tok, t["g"], inputs, rng, "crate", extra))
    n_walks = sum(len(c.get("walks", [])) for c in cases)
    n_steps = sum(len(w["steps"]) for c in cases for w in c.get("walks", []))
    n_err = sum(1 for c in cases if "err" in c)
    print(f"{len(cases)} grammars ({n_err} errors), {n_walks} walks, {n_steps} steps; {len(crate)} from the crate tests")
    with gzip.open(os.path.join(golden_dir, "matcher_cases.json.gz"), "wt", encoding="utf-8") as f:
        json.dump({"vocab_from": "token_masks.json", "eos": eos, "cases": cases}, f, ensure_ascii=False)

    # real tokenizer
    tj = os.path.join(REPO, "runtime", "components", "testdata", "tokenizer.json")
    rtok = LLTokenizer(tj, eos_token=0)
    n_r = rtok.vocab_size
    rcases = []
    real = [
        ({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
                                           "tags": {"type": "array", "items": {"type": "string"}}},
          "required": ["name", "age"], "additionalProperties": False}, ['{"name": "Bob", "age": 42, "tags": ["a"]}']),
        ({"type": "array", "items": {"type": "number"}}, ["[1.5, -2, 300]"]),
        ({"type": "string", "pattern": "^[A-Z]{2}[0-9]+$"}, ['"AB123"']),
    ]
    for schema, inputs in real:
        g = LLMatcher.grammar_from_json_schema(json.dumps(schema))
        walks = []
        for s in inputs:
            toks = rtok.tokenize_str(s)
            walks.append(walk_tokens(rtok, g, toks, n_r, full=True))
        walks.append(random_walk(rtok, g, n_r, rng, 8, full=True))
        rcases.append({"g": g, "walks": walks})
    for lark, inputs in [('start: "Hello" " " NAME "!"\nNAME: /[A-Z][a-z]+/', ["Hello World!"]),
                         ('start: <|im_start|> "user" <|im_end|>', [])]:
        walks = [walk_tokens(rtok, lark, rtok.tokenize_str(s), n_r, full=True) for s in inputs]
        walks.append(random_walk(rtok, lark, n_r, rng, 6, full=True))
        rcases.append({"g": lark, "walks": walks})
    with gzip.open(os.path.join(golden_dir, "matcher_real_tok.json.gz"), "wt", encoding="utf-8") as f:
        json.dump({"tokenizer": "runtime/components/testdata/tokenizer.json", "eos": 0, "vocab_size": n_r,
                   "cases": rcases}, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
