#!/usr/bin/env python3
"""Records golden data for the C# llguidance port (stage 1: toktrie, derivre, regex-syntax).

The oracle is the llguidance Python wheel (1.9.1; upstream Rust llguidance + derivre + regex-syntax), driven through
LLMatcher with grammars that are a single regex (`LLMatcher.grammar_from_regex`):

  regex_cases.json      regex -> parse error, or full-match results for strings, plus byte-level random walks with
                        the set of allowed next bytes (a byte tokenizer's mask) and acceptance at each step
  token_masks.json      a small multi-byte vocabulary and, for regex grammars, the token masks llguidance computes
                        along random token walks (the C# side reproduces them with TokTrie.AddBias + derivre)
  unicode_classes.json  code points matched by single-character Unicode classes (\\w, \\p{Greek}, (?i)k, ...),
                        computed with one mask over a vocabulary holding every Unicode scalar value
  fowler_basic.json     derivre's tests/fowler-basic.toml converted to JSON (the derivre fowler test data)
  derivre_internals.json  derivre 0.3.13 (Rust, tools/golden/derivre_golden, built with cargo) internals for the
                        same regexes: ExprSet sizes and root ids, expr_to_string, JSON quoting, search regexes,
                        next_byte and Regex::stats() - checks that the C# port builds identical expressions in the
                        same order (not just the same languages)

Usage:
  python3 -m venv /tmp/lmvenv && /tmp/lmvenv/bin/pip install llguidance==1.9.1
  /tmp/lmvenv/bin/python dotnet/tools/golden/make_llguidance_golden.py dotnet/tests/golden/llguidance \
      [path/to/derivre-0.3.13]   # (crate source, for tests/fowler-basic.toml)
"""

import json
import os
import random
import subprocess
import sys
import tomllib

from llguidance import LLMatcher, LLTokenizer, TokenizerWrapper


class Tok:
    """Minimal tokenizer object for TokenizerWrapper: a fixed vocabulary of byte strings; EOS is special."""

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
        # greedy longest-match tokenization (every single byte is in the vocabulary, except for the
        # all-code-points vocabulary where every scalar value is)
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


def mk_tokenizer(toks):
    toks = list(toks) + [b"<|eos|>"]
    return LLTokenizer(TokenizerWrapper(Tok(toks, len(toks) - 1))), len(toks) - 1


def mask_bits(m, n):
    bm = m.compute_bitmask()
    return [i for i in range(n) if (bm[i // 8] >> (i % 8)) & 1]


def mask_hex(m, n):
    bm = m.compute_bitmask()
    nbytes = (n + 7) // 8
    return bm[:nbytes].hex()


def regex_error(tok, rx):
    m = LLMatcher(tok, LLMatcher.grammar_from_regex(rx), log_level=0)
    err = m.get_error()
    if not err:
        return None, m
    # "at 1(8): invalid regex "..." (in regex): <derivre error>\n   1 | start: ..."
    marker = "(in regex): "
    i = err.find(marker)
    if i >= 0:
        err = err[i + len(marker):]
        j = err.find("\n   1 | start:")
        if j >= 0:
            err = err[:j]
    return err, None


# ---------------------------------------------------------------- regexes

HAND = [
    # literals and escapes
    ("abc", ["abc", "ab", "abcd", ""]),
    ("a\\.b", ["a.b", "axb"]),
    ("\\x41\\x{42}\\u0043\\U00000044", ["ABCD", "abcd"]),
    ("\\x{1F600}+", ["😀", "😀😀", ""]),
    ("\\t\\n\\r\\f\\v\\a", ["\t\n\r\f\v\a"]),
    ("\\-\\#\\&\\~\\%\\ \\!", ["-#&~% !"]),
    ("a\\/b", ["a/b"]),
    ("źółw", ["źółw", "zolw", "źół"]),
    ("[ą-ż]+", ["ąę", "żźł", "a"]),
    # classes
    ("[a-z]+", ["abc", "aBc", ""]),
    ("[^a-z]+", ["ABC", "AbC", "ł"]),
    ("[a-z&&[^aeiou]]+", ["bcd", "bad"]),
    ("[a-z--[aeiou]]+", ["bcd", "bed"]),
    ("[a-z~~[k-p]]+", ["abq", "kl", "abk"]),
    ("[[:alpha:]]+", ["abXY", "a1"]),
    ("[[:^digit:]]+", ["ab", "a1"]),
    ("[[:alnum:][:punct:]]+", ["a1!", "a 1"]),
    ("[[:space:][:cntrl:]]+", [" \t\x01\x7f", "a"]),
    ("[[:xdigit:][:upper:]]+", ["0aF", "XYZ", "g"]),
    ("[\\d\\s]+", ["1 2\t3", "١٢", "a"]),
    ("[^\\W]+", ["abc_1", "ab-c"]),
    ("[]a]+", ["]a]", "b"]),
    ("[^]a]+", ["bc", "]"]),
    ("[-a]+", ["-a-", "b"]),
    ("[a-]+", ["-a-", "b"]),
    ("[\\[\\]]+", ["[]", "a"]),
    ("[\\p{Greek}\\d]+", ["αβ12", "ab"]),
    ("[^\\p{L}]+", ["12 !", "a"]),
    ("[[:loower:]]+", ["lower:", "x"]),
    ("\\pL+", ["abcł", "1"]),
    ("\\PL+", ["123", "a"]),
    ("\\p{^L}+", ["123", "a"]),
    ("\\p{Lu}+", ["ABŁ", "a"]),
    ("\\p{Script=Greek}+", ["αβγ", "a"]),
    ("\\p{sc:Cyrillic}+", ["абв", "a"]),
    ("\\p{scx=Hira}+", ["ひらがな", "カタカナ"]),
    ("\\p{gc!=L}+", ["12", "a"]),
    ("\\p{Alphabetic}+", ["aλ", "1"]),
    ("\\p{Emoji}+", ["😀", "a"]),
    ("\\p{age=1.1}+", ["a", "😀"]),
    ("\\p{Any}", ["a", "\n", "ab"]),
    ("\\p{ASCII}+", ["abc", "ł"]),
    ("\\p{Assigned}+", ["abc"]),
    ("\\p{isAlpha}+", ["abc"]),
    ("\\p{wb=ALetter}+", ["abc", "1"]),
    ("\\p{Lowercase_Letter}+", ["abc", "A"]),
    ("\\p{greek}", ["α"]),
    ("\\p{Foo}", []),
    ("\\p{sc=Foo}", []),
    ("\\p{Foo=Bar}", []),
    ("\\pX", []),
    ("\\w+", ["abc_1", "żółw", "a-b"]),
    ("\\W+", ["-+", "a"]),
    ("\\d+", ["123", "١٢٣", "a"]),
    ("\\D+", ["abc", "1"]),
    ("\\s+", [" \t\n", "\u00a0\u2003", "a"]),
    ("\\S+", ["abc", " "]),
    # case insensitivity
    ("(?i)abc", ["abc", "ABC", "aBc", "abd"]),
    ("(?i)[a-c]+", ["aBC", "d"]),
    ("(?i)ǅ", ["Ǆ", "ǅ", "ǆ"]),
    ("(?i)ß", ["ß", "ẞ", "ss"]),
    ("(?i)ſ", ["s", "S", "ſ"]),
    ("(?i)k", ["k", "K", "\u212a"]),
    ("(?i:a)b", ["Ab", "AB"]),
    ("a(?i)b|c", ["aB", "C", "c"]),
    ("(?i)a(?-i)b", ["Ab", "AB"]),
    ("(?i)[^k]", ["k", "K", "a"]),
    ("(?i)\\p{Lu}+", ["abc", "ABC", "1"]),
    ("(?i)Żółw", ["żÓŁw", "zolw"]),
    ("(?i)[a-z&&[^k]]+", ["abK", "ab"]),
    # repetition
    ("a{3}", ["aaa", "aa", "aaaa"]),
    ("a{2,}", ["aa", "aaaaa", "a"]),
    ("a{2,4}", ["a", "aa", "aaaa", "aaaaa"]),
    ("a{,3}", []),
    ("a{ 2 , 3 }", ["aa", "aaa", "a"]),
    ("a*?b", ["aab", "b"]),
    ("a+?", ["a", "aa", ""]),
    ("(a|b){0}", ["", "a"]),
    ("(){5}", ["", "a"]),
    ("(?:)*", ["", "a"]),
    ("a**", ["", "aaa"]),
    ("(ab){2,5}c", ["ababc", "abc", "ababababababc"]),
    ("x{0,2}y", ["y", "xxy", "xxxy"]),
    ("a{2,1}", []),
    ("a{", []),
    ("a{1", []),
    ("*a", []),
    ("a|*", []),
    ("(?i)*", []),
    ("a{4294967296}", []),
    # anchors
    ("^abc$", ["abc", "abcd"]),
    ("^", [""]),
    ("$", [""]),
    ("\\Aabc\\z", ["abc"]),
    ("(^a|b)", ["a", "b"]),
    ("^(a|b)$", ["a", "b"]),
    ("a|^b", ["a", "b"]),
    ("^$|foo", ["", "foo"]),
    ("a^b", []),
    ("x$y", []),
    ("(?m)^a", []),
    ("\\bx", []),
    ("x\\B", []),
    ("\\<x", []),
    ("x\\b{end}", []),
    ("\\b{foo}", []),
    # dot
    (".", ["a", "\n", "ł", "😀", "ab"]),
    ("(?s).", ["a", "\n"]),
    ("(?R).", ["\r", "\n", "a"]),
    ("(?-u).", []),
    ("(?s-u).", []),
    (".{2}", ["😀😀", "a\n", "ab"]),
    # flags
    ("(?)", []),
    ("(?ii)a", []),
    ("(?--i)a", []),
    ("(?i-)a", []),
    ("(?q)a", []),
    ("(?i", []),
    ("(?x) a b c", ["abc", "a b c"]),
    ("(?x)[ a b ]+", ["ab", " "]),
    ("(?x)a\\ b", ["a b"]),
    ("(?x)a{ 2 }", ["aa"]),
    ("(?U)a+", ["a", "aa"]),
    # groups
    ("(?P<name>a)b", ["ab"]),
    ("(?<n>a)b", ["ab"]),
    ("(?P<1a>x)", []),
    ("(?P<a>b)(?P<a>c)", []),
    ("(?P<>a)", []),
    ("(?P<a", []),
    ("(?=a)", []),
    ("(?<!a)b", []),
    ("(a|b", []),
    ("a)", []),
    ("[a", []),
    ("[a-", []),
    ("[z-a]", []),
    ("[\\d-z]", []),
    ("\\8", []),
    ("\\1", []),
    ("\\0", []),
    ("\\xZZ", []),
    ("\\x{110000}", []),
    ("\\x{D800}", []),
    ("\\x{}", []),
    ("\\x{12", []),
    ("\\q", []),
    ("\\p{", []),
    ("[\\b]", []),
    ("(?-u:\\xff)", []),
    ("(?-u)[^a]", []),
    ("(?-u)\\W", []),
    ("(?-u)\\pL", []),
    ("(?-u)ł", ["ł"]),
    ("(?-u:\\x41)", ["A"]),
    # alternation and empty
    ("a|", ["a", ""]),
    ("|a", ["a", ""]),
    ("(|a)b", ["b", "ab"]),
    ("a||b", ["a", "b", ""]),
    ("foo|far|bar|baz", ["foo", "far", "bar", "baz", "fa"]),
    ("(1a|12a|123a)", ["1a", "12a", "123a", "1234a"]),
    # practical
    ("\"([^\"\\\\]|\\\\.)*\"", ["\"a\\\"b\"", "\"a\"b\"", "\"\""]),
    ("-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?", ["0", "-12.5e+3", "01", "1."]),
    ("\\d{4}-\\d{2}-\\d{2}", ["2024-01-31", "2024-1-31"]),
    ("[a-z0-9._%+-]+@[a-z0-9.-]+\\.[a-z]{2,}", ["a.b@c.de", "a@b"]),
    ("(true|false|null)", ["true", "fals"]),
    ("[A-Za-z_][A-Za-z0-9_]*", ["_x1", "1x"]),
    ("(\\+|-)?\\d+(,\\d{3})*", ["+1,000", "1,00"]),
    ("[\\u0000-\\u001F]", ["\x01", "a"]),
    ("[^\\x00-\\x7F]+", ["ł😀", "a"]),
    ("(?s:.){1,3}", ["a", "\n\n\n", "abcd"]),
    ("[\\x{10000}-\\x{10FFFF}]", ["😀", "a"]),
    ("[\\x{80}-\\x{7FF}]", ["ł", "a", "日"]),
    ("[\\x{800}-\\x{FFFF}]", ["日", "ł"]),
    ("[\\x{D7FF}\\x{E000}]", ["\ud7ff", "\ue000"]),
    ("(a|ab)(c|bcd)", ["abcd", "ac", "abc"]),
    ("((a)|b)+", ["abab", ""]),
]

ALPHA = ["a", "b", "c", "ł", "😀", "1"]


def rand_regex(rng, depth=0):
    r = rng.random()
    if depth > 3 or r < 0.25:
        k = rng.random()
        if k < 0.5:
            return rng.choice(ALPHA)
        if k < 0.65:
            return "."
        if k < 0.8:
            n = rng.randint(1, 3)
            items = "".join(rng.choice(["a", "b", "c", "ł", "1", "a-c", "\\d", "\\w"]) for _ in range(n))
            return "[" + ("^" if rng.random() < 0.3 else "") + items + "]"
        if k < 0.9:
            return rng.choice(["\\d", "\\w", "\\s", "\\pL", "\\p{Greek}", "(?i)a", "(?i:ł)"])
        return "(?:)"
    if r < 0.45:
        return rand_regex(rng, depth + 1) + rand_regex(rng, depth + 1)
    if r < 0.65:
        return "(" + rand_regex(rng, depth + 1) + "|" + rand_regex(rng, depth + 1) + ")"
    op = rng.choice(["*", "+", "?", "{2}", "{1,3}", "{0,2}", "{2,}", "*?"])
    return "(?:" + rand_regex(rng, depth + 1) + ")" + op


def byte_walk(tok, n_vocab, rx, rng, max_steps=10):
    """Random walk over allowed bytes; records (allowed-bytes mask hex, accepting) per step."""
    m = LLMatcher(tok, LLMatcher.grammar_from_regex(rx), log_level=0)
    steps = []
    walked = []
    for _ in range(max_steps):
        allowed = mask_bits(m, n_vocab + 1)
        accepting = n_vocab in allowed
        bits = [0] * 32
        for b in allowed:
            if b < 256:
                bits[b // 8] |= 1 << (b % 8)
        steps.append({"mask": bytes(bits).hex(), "accepting": accepting})
        choices = [b for b in allowed if b < 256]
        if not choices or (accepting and rng.random() < 0.25):
            break
        b = rng.choice(choices)
        walked.append(b)
        if not m.consume_tokens([b]):
            raise RuntimeError("walk rejected")
    return {"bytes": walked, "steps": steps}


def full_match(tok, rx, s):
    m = LLMatcher(tok, LLMatcher.grammar_from_regex(rx), log_level=0)
    data = list(s)
    if data and not m.consume_tokens(data):
        return False
    return m.is_accepting()


def make_regex_cases(rng):
    tok, n_vocab = mk_tokenizer([bytes([i]) for i in range(256)])
    cases = []
    regexes = [(rx, strs) for rx, strs in HAND]
    seen = set(rx for rx, _ in regexes)
    while len(regexes) < len(HAND) + 220:
        rx = rand_regex(rng)
        if rx in seen:
            continue
        seen.add(rx)
        strs = ["".join(rng.choice(ALPHA) for _ in range(rng.randint(0, 5))) for _ in range(4)]
        regexes.append((rx, strs))
    for idx, (rx, strs) in enumerate(regexes):
        assert "\n" not in rx
        err, _ = regex_error(tok, rx)
        case = {"rx": rx}
        if err is not None:
            case["error"] = err
            cases.append(case)
            continue
        bstrs = [s.encode("utf-8") for s in strs]
        case["strings"] = [b.hex() for b in bstrs]
        case["matches"] = [full_match(tok, rx, b) for b in bstrs]
        walks = [byte_walk(tok, n_vocab, rx, rng) for _ in range(2 if idx < len(HAND) else 1)]
        # the walk ends are matching or viable strings; check them as full matches too
        for w in walks:
            b = bytes(w["bytes"])
            case["strings"].append(b.hex())
            case["matches"].append(full_match(tok, rx, b))
        case["walks"] = walks
        cases.append(case)
    return cases


# ---------------------------------------------------------------- token masks

def make_vocab(rng):
    toks = [bytes([i]) for i in range(256)]
    words = [
        "the", " the", "ing", "tion", "ab", "abc", "aaa", "aa", "ba", "bab", "cab", "123", "12", "00", "0.", ".5",
        "-1", "1e", "e+", "\"", "\":", "\",", "{\"", "\"}", "[1", "],", "\\n", "\\\"", "\\u", "\\u00", "  ", "    ",
        "\n", "\n\n", " a", " b", "foo", "bar", "baz", "qux", "Foo", "FOO", "fo", "ar", "az", "ł", "źół", "ó", "😀",
        "a😀", "ąę", "Żółw", "żółw", "ß", "ss", "ſ", "\u212a", "λ", "αβ", "日本", "ひら", "true", "false", "null",
        "tru", "fal", "nul", "1,000", ",000", "-12", "3.14", "e-5", "E+", "@", "a@", ".de", "com", "_x", "x1", "AB",
        "Ab", "aB", "ABC", "--", "a-", "-a", "]a", "[a", "a]", "\\\\", "\\t", " \t", "\t", "١٢", "\u00a0", "abcd",
        "abcabc", "aaaa", "bbbb", "cccc", "ac", "bc", "ca", "cb", "1a", "12a", "123a", "\r\n",
    ]
    for w in words:
        toks.append(w.encode("utf-8"))
    # partial UTF-8 sequences
    toks += [b"\xc5", b"\xf0\x9f", b"\xf0\x9f\x98", b"\x82\xc3", b"a\xc5", b"\x98\x80"]
    alpha = ["a", "b", "c", "1", "2", ".", " ", "\"", "ł", "-"]
    while len(toks) < 256 + 300:
        w = "".join(rng.choice(alpha) for _ in range(rng.randint(2, 4))).encode("utf-8")
        toks.append(w)
    # duplicates are allowed (toktrie supports them), keep a couple on purpose
    toks.append(b"abc")
    return toks


def naive_mask_hex(byte_m, vocab, n_vocab):
    """Mask of tokens whose bytes are all accepted from the current state (the plain toktrie walk), from a
    byte-level matcher positioned at the same prefix."""
    bits = bytearray((n_vocab + 1 + 7) // 8)
    for t, tb in enumerate(vocab):
        m2 = byte_m.deep_copy()
        if m2.try_consume_tokens(list(tb)) == len(tb):
            bits[t // 8] |= 1 << (t % 8)
    if byte_m.is_accepting():
        bits[n_vocab // 8] |= 1 << (n_vocab % 8)
    return bits.hex()


def make_token_masks(rng, cases):
    """Token masks along random walks. Each mask step is the LLMatcher mask (hex); when llguidance's parser-level
    logic (forced bytes are only offered with their canonical tokenization) makes it differ from the plain trie walk,
    the step is {"llg": hex, "naive": hex}."""
    vocab = make_vocab(rng)
    tok, n_vocab = mk_tokenizer(vocab)
    btok, _ = mk_tokenizer([bytes([i]) for i in range(256)])
    regexes = [c["rx"] for c in cases if "error" not in c]
    rng2 = random.Random(7)
    picked = regexes[:len(HAND)] + rng2.sample(regexes[len(HAND):], 60)
    out = []
    ndiff = 0
    for rx in picked:
        g = LLMatcher.grammar_from_regex(rx)
        m = LLMatcher(tok, g, log_level=0)
        bm_ = LLMatcher(btok, g, log_level=0)
        if m.get_error():
            continue
        steps = []
        for _ in range(6):
            allowed = mask_bits(m, n_vocab + 1)
            llg = mask_hex(m, n_vocab + 1)
            naive = naive_mask_hex(bm_, vocab, n_vocab)
            if llg == naive:
                steps.append(llg)
            else:
                ndiff += 1
                steps.append({"llg": llg, "naive": naive})
            choices = [t for t in allowed if t < n_vocab]
            if not choices:
                break
            t = rng.choice(choices)
            steps.append(t)
            if not m.consume_tokens([t]):
                raise RuntimeError("token walk rejected")
            if bm_.try_consume_tokens(list(vocab[t])) != len(vocab[t]):
                raise RuntimeError("byte walk rejected")
        out.append({"rx": rx, "steps": steps})
    print("token mask steps where llguidance differs from the plain trie walk:", ndiff)
    return {"vocab": [t.hex() for t in vocab], "eos": n_vocab, "cases": out}


# ---------------------------------------------------------------- unicode classes

CLASSES = [
    "\\w", "\\d", "\\s", "\\W", ".", "(?s).", "\\pL", "\\p{Lu}", "\\p{Ll}", "\\p{Lt}", "\\p{Lm}", "\\p{Lo}", "\\pM",
    "\\pN", "\\p{Nd}", "\\pP", "\\pS", "\\pZ", "\\pC", "\\p{Greek}", "\\p{Latin}", "\\p{Han}", "\\p{Cyrillic}",
    "\\p{Arabic}", "\\p{Common}", "\\p{Inherited}", "\\p{scx=Hira}", "\\p{Alphabetic}", "\\p{White_Space}",
    "\\p{Emoji}", "\\p{Uppercase}", "\\p{age=6.0}", "\\p{Assigned}", "(?i)k", "(?i)s", "(?i)ß", "(?i)[a-z]",
    "(?i)\\p{Lu}", "(?i)[^a-z]", "[[:alpha:]]", "(?i)ǅ", "(?i)σ", "(?i)θ", "(?i)ı", "(?i)i", "\\p{gc=Mn}",
    "[\\p{L}&&\\p{Greek}]", "[\\w--\\p{Latin}]", "\\p{Extended_Pictographic}", "\\p{Default_Ignorable_Code_Point}",
]


def ranges_of(cps):
    out = []
    for c in cps:
        if out and out[-1][1] + 1 == c:
            out[-1][1] = c
        else:
            out.append([c, c])
    return out


def make_unicode_classes():
    cps = [c for c in range(0x110000) if not (0xD800 <= c <= 0xDFFF)]
    # The single bytes 0x80-0xFF are added so that llguidance can tokenize forced partial UTF-8 prefixes
    # (e.g. [Ǆǅǆ] forces 0xC7); they are not part of the classes.
    tok, n_vocab = mk_tokenizer([chr(c).encode("utf-8") for c in cps] + [bytes([b]) for b in range(0x80, 0x100)])
    res = []
    for rx in CLASSES:
        m = LLMatcher(tok, LLMatcher.grammar_from_regex(rx), log_level=0)
        assert not m.get_error(), (rx, m.get_error())
        bm = m.compute_bitmask()
        sel = [cps[i] for i in range(len(cps)) if (bm[i // 8] >> (i % 8)) & 1]
        res.append({"rx": rx, "ranges": ranges_of(sel)})
    return res


# ---------------------------------------------------------------- fowler

def unescape(s):
    # bstr's Vec::unescape_bytes: \\, \n, \r, \t, \0, \xNN (anything else kept)
    out = bytearray()
    i = 0
    b = s.encode("utf-8")
    while i < len(b):
        c = b[i]
        if c == 0x5C and i + 1 < len(b):
            n = chr(b[i + 1])
            if n == "x" and i + 3 < len(b):
                out.append(int(b[i + 2:i + 4].decode(), 16))
                i += 4
                continue
            m = {"n": 10, "r": 13, "t": 9, "0": 0, "\\": 0x5C}
            if n in m:
                out.append(m[n])
                i += 2
                continue
        out.append(c)
        i += 1
    return bytes(out)


def make_fowler(derivre_dir):
    path = os.path.join(derivre_dir, "tests", "fowler-basic.toml")
    data = tomllib.load(open(path, "rb"))
    out = []
    index = 1
    for t in data["test"]:
        name = t.get("name", "")
        if not name:
            name = str(index)
            index += 1
        hay = t["haystack"]
        hb = unescape(hay) if t.get("unescape") else hay.encode("utf-8")
        out.append({
            "name": "fowler-basic/" + name,
            "regex": t["regex"],
            "haystack": hb.hex(),
            "matches": [m[0] for m in t["matches"]],
            "match_limit": t.get("match-limit"),
            "case_insensitive": t.get("case-insensitive", False),
        })
    return out


# Patterns only the Rust oracle sees (the wheel's regex grammars cannot carry raw newlines, and error spans with
# several lines / auxiliary spans are exercised here).
EXTRA_RUST = [
    ("(?x)\n  a # letter a\n  b+ # b's\n", ["ab", "abbb", "a b"]),
    ("a\nb", ["a\nb", "ab"]),
    ("(?ii)a", []),
    ("(?i-i)a", ["a", "A"]),
    ("(?im-sx)a", ["A"]),
    ("(?P<a>x)(?P<a>y)", []),
    ("(?P<a>x)\n(?P<a>y)", []),
    ("ab\ncd(", []),
    ("ab\n\ncd)", []),
    ("[a\n", []),
    ("(" * 300 + ")" * 300, []),
    ("a{1000}", ["a" * 1000, "a" * 999]),
    ("(?s:.){3}\\\\", ["abc\\", "ab\\"]),
    ("trailing\\", []),
    ("\\x{1F600}{2,3}|\\p{Han}+", ["😀😀", "日本語"]),
    ("(?:a|b|c|d|e|f|g|h|i|j|k|l|m|n|o|p)+z", ["abz", "z"]),
    ("(foo|foobar|foobaz|fo|f)(x|y)?", ["foobarx", "fo", "foobazy"]),
    ("(?i)(straße|STRASSE)", ["STRASSE", "straße", "STRAẞE"]),
    ("[\\p{L}--\\p{Ll}]{2}", ["AB", "ab"]),
    ("\\p{L}{3,5}\\d{0,2}", ["abc12", "ab"]),
    ("(?-u:[\\x00-\\x7F])+", ["abc"]),
]


def make_derivre_internals(cases):
    here = os.path.dirname(os.path.abspath(__file__))
    manifest = os.path.join(here, "derivre_golden", "Cargo.toml")
    subprocess.run(["cargo", "build", "--release", "--manifest-path", manifest], check=True)
    exe = os.path.join(here, "derivre_golden", "target", "release", "derivre_golden")
    inp = []
    for c in cases[:len(HAND) + 80]:
        strings = c.get("strings", [])[:6]
        inp.append({"rx": c["rx"], "strings": strings})
    for rx, strs in EXTRA_RUST:
        inp.append({"rx": rx, "strings": [x.encode("utf-8").hex() for x in strs], "extra": True})
    res = subprocess.run([exe], input=json.dumps(inp), capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def main():
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    rng = random.Random(1234)

    def dump(name, obj):
        with open(os.path.join(outdir, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
            f.write("\n")

    cases = make_regex_cases(rng)
    dump("regex_cases.json", cases)
    dump("derivre_internals.json", make_derivre_internals(cases))
    dump("token_masks.json", make_token_masks(rng, cases))
    dump("unicode_classes.json", make_unicode_classes())
    if len(sys.argv) > 2:
        dump("fowler_basic.json", make_fowler(sys.argv[2]))
    for f in sorted(os.listdir(outdir)):
        print(f, os.path.getsize(os.path.join(outdir, f)))


if __name__ == "__main__":
    main()
