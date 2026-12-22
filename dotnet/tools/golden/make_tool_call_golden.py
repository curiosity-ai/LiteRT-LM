#!/usr/bin/env python3
"""Records upstream's Rust tool-call parser outputs (fc / python / json) for the C# port's golden tests.

The inputs are every string literal in upstream's parser tests (runtime/components/tool_use/*_parser_utils_test.cc)
plus edge cases below; tools/golden/tool_call_golden runs upstream's parsers on them.

Usage: python3 dotnet/tools/golden/make_tool_call_golden.py dotnet/tests/golden/tool_use
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TESTS = {"fc": "fc_parser_utils_test.cc", "python": "python_parser_utils_test.cc", "json": "json_parser_utils_test.cc"}

EXTRA = {
    "fc": [
        "call:f", "call:f{}", "call:f{a:1}", "call:f{a:-0.5e3,b:0,c:007}", "call:f{a:<escape>x<|\"|>}", "call:f{a:<escape>}",
        "call:f{a:<escape>multi\nline<escape>,b:[1,[2,{c:null}]]}", "call:f{a:1,a:2}", "call:a.b-c{x_y:true,z:false}",
        "  call : f { a : 1 }  ", "call:f{a:1,}", "call:f{a:1}call:g{}", "call:f{a:1} trailing", "call:f{a:12345678901234567890}",
        "call:f{a:1e400}", "call:f{a:.5}", "call:f{a:-.5}", "call:f{a:-e5}", "call:f{trueish:truex}", "call:callx{}", "call:call{}",
        "call:f{a:@1}", "call:f{a:<escape>😀<escape>}", "call:f{a:[]}", "call:f{a:{}}", "callf", "call:", "",
        "call:f{a:<|\"|>quote<|\"|>,b:<escape>e<escape>}", "call:f{a:1.}", "call:f{a:0x10}",
    ],
    "python": [
        "f()", "f(a=1)", "f(a=1, b='x', c=\"y\", d=True, e=None, f=1.5, g=-2, h=[1, 2,], i={'k': 1,}, j=Obj(x=1))",
        "[f(), g(a=1)]", "[f(),]", "[]", "f()g()", "f(), g()", "f(a=1, a=2)", "f(a=Obj(x=1, x=2))", "f(a={'k': 1, 'k': 2})",
        "f(a='es\\'c', b=\"es\\\"c\", c='\\n')", "f(a=1.)", "f(a=.5)", "f(a=-.5)", "f(a=99999999999999999999)", "f(a=1e5)",
        "f(a=Nested())", "f(a=[Obj(), 'x', [None]])", "f(a='multi\nline')", "f(\n  a=1,\n)", "default_api.f(a=1)", "f(a=1", "f",
        "print(f(a=1))", "f(a=True1)", "f(a=TrueX)", "f(a=-)", "f(a='😀')", "", "  ", "f(a={1: 2})", "f(a={'k': Obj(y=[1])})",
    ],
    "json": [
        "{\"name\": \"f\", \"arguments\": {\"a\": 1}}", "[{\"name\": \"f\"}, {\"name\": \"g\", \"args\": {\"b\": [1, 2.5, null]}}]",
        "{\"name\": \"f\", \"arguments\": null}", "{\"name\": \"f\", \"arguments\": [1]}", "{\"arguments\": {}}", "[1, \"x\", {\"name\": \"f\"}]",
        "{\"name\": \"\"}", "{\"name\": 1}", "{\"name\": \"f\", \"arguments\": {\"a\": 1, \"a\": 2, \"b\": 3}}",
        "{\"name\": \"f\", \"arguments\": {\"big\": 12345678901234567890, \"f\": 1.0, \"e\": 1e2, \"n\": -0}}", "[]", "{}", "null", "\"x\"",
        "{\"name\": \"f\",}", "{name: \"f\"}", " {\"name\": \"f\"} ", "{\"name\": \"f\"} x", "", "{\"name\": \"f\", \"args\": {}, \"arguments\": {\"a\": 1}}",
        "{\"name\": \"f\", \"arguments\": {\"s\": \"\\u00e9\\n\\\"\"}}",
    ],
}


def cpp_strings(path):
    src = open(path, encoding="utf-8").read()
    out = []
    for m in re.finditer(r'R"([^(]*)\((.*?)\)\1"', src, re.S):
        out.append(m.group(2))
    src_no_raw = re.sub(r'R"([^(]*)\((.*?)\)\1"', '""', src, flags=re.S)
    for m in re.finditer(r'"((?:[^"\\\n]|\\.)*)"', src_no_raw):
        s = m.group(1)
        if not s or s.startswith("runtime/") or s.endswith(".h"):
            continue
        try:
            out.append(bytes(s, "utf-8").decode("unicode_escape").encode("latin-1").decode("utf-8"))
        except (UnicodeDecodeError, UnicodeEncodeError):
            continue
    return out


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    cases = []
    seen = set()
    for syntax, test in TESTS.items():
        texts = cpp_strings(os.path.join(ROOT, "runtime", "components", "tool_use", test)) + EXTRA[syntax]
        for t in texts:
            if (syntax, t) in seen:
                continue
            seen.add((syntax, t))
            cases.append({"syntax": syntax, "text": t})
    tool_dir = os.path.join(HERE, "tool_call_golden")
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=tool_dir, check=True)
    res = subprocess.run([os.path.join(tool_dir, "target", "release", "tool_call_golden")],
                         input=json.dumps(cases).encode(), capture_output=True, check=True)
    results = json.loads(res.stdout)
    golden = [dict(c, **r) for c, r in zip(cases, results)]
    for g in golden:
        g.pop("error", None)  # antlr4rust's error strings are not part of the contract
    path = os.path.join(out_dir, "parsers.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(golden, f, ensure_ascii=False, indent=1)
        f.write("\n")
    ok = sum(1 for g in golden if g["ok"])
    print(f"wrote {path}: {len(golden)} cases ({ok} parsed)")


if __name__ == "__main__":
    main()
