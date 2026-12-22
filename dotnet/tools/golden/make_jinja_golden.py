#!/usr/bin/env python3
"""Records upstream PromptTemplate outputs for the C# port's golden tests.

Runs tools/golden/jinja_golden (upstream's minijinja_template.rs environment with minijinja 3.1.0, plus
EditTemplateForMinijinja) on
  * every chat template in the repository (runtime/components/testdata/*.jinja, models/*/chat_template.jinja) under
    several conversations (system prompt, multi-turn, tools, tool calls and responses, multimodal content, thinking
    flags, empty history), and
  * a battery of small templates covering the lexer, parser, operators, filters, tests and functions.

Usage: python3 dotnet/tools/golden/make_jinja_golden.py dotnet/tests/golden/jinja
Needs cargo (fetches minijinja 3.1.0, serde_json, chrono and regex from crates.io).
"""
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
NOW = 1753790400  # 2025-07-29 12:00 UTC, as in prompt_template_test.cc

TOOL = {
    "type": "function",
    "function": {
        "name": "GetWeather",
        "description": "Get the weather of the location.",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string", "description": "The location to get the weather for."}},
            "required": ["location"],
        },
    },
}
TOOL2 = {
    "type": "function",
    "function": {
        "name": "set_alarm",
        "description": "Sets an alarm.",
        "parameters": {
            "type": "object",
            "properties": {
                "hour": {"type": "integer", "description": "Hour, 0-23."},
                "minute": {"type": "integer"},
                "label": {"type": "string", "enum": ["work", "gym"]},
                "repeat": {"type": "boolean"},
            },
            "required": ["hour"],
        },
    },
}

SYSTEM = {"role": "system", "content": "I am The System!"}
USER1 = {"role": "user", "content": "I need help"}
ASSISTANT = {"role": "assistant", "content": "Hi, what can I do for you?"}
USER2 = {"role": "user", "content": "Write a poem about a cat"}
TOOL_CALL = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"type": "function", "function": {"name": "GetWeather", "arguments": {"location": "Paris"}}}],
}
TOOL_RESPONSE = {"role": "tool", "name": "GetWeather", "content": "{\"temperature\": 21, \"unit\": \"C\"}"}
MULTIMODAL = {
    "role": "user",
    "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image"},
        {"type": "text", "text": "And this audio:"},
        {"type": "audio"},
    ],
}
THINKING = {"role": "assistant", "content": "<think>\nThe user greets.\n</think>\n\nHello!", "reasoning_content": "The user greets."}


def scenario(messages, tools=None, add_generation_prompt=True, extra=None, bos="", eos=""):
    inputs = {"messages": messages, "add_generation_prompt": add_generation_prompt, "now": NOW,
              "bos_token": bos, "eos_token": eos}
    if tools is not None:
        inputs["tools"] = tools
    if extra is not None:
        inputs["extra_context"] = extra
    return inputs


SCENARIOS = {
    "upstream": scenario([SYSTEM, USER1, ASSISTANT, USER2], [TOOL], True, {"enable_thinking": False}),
    "thinking": scenario([USER1, ASSISTANT, USER2], None, True, {"enable_thinking": True}, "<bos>", "<eos>"),
    "single_no_gen": scenario([USER1], None, False),
    "empty": scenario([], None, True),
    "tool_flow": scenario([SYSTEM, USER1, TOOL_CALL, TOOL_RESPONSE, USER2], [TOOL, TOOL2], True, {"enable_thinking": False}),
    "multimodal": scenario([MULTIMODAL], None, True),
    "reasoning": scenario([USER1, THINKING, USER2], None, False, {"enable_thinking": True}),
    "prefill": scenario([USER1, ASSISTANT], None, False, {"is_appending_to_prefill": True}),
}

BASE = scenario([{"role": "user", "content": "  Hello World  "}, {"role": "assistant", "content": "x"}], [TOOL], True,
                {"val": None, "items": [1, 2], "d": {"a": 1, "b": [1, 2], "c": {"x": None}}, "f": 1.5, "big": 12345678901234567890,
                 "neg": -3, "s": "Hello, World", "flag": False, "empty": ""})

# (name, template) pairs evaluated against BASE.
SNIPPETS = [
    ("text", "plain text\n"),
    ("var", "{{ messages[0].content }}"),
    ("attr_missing", "[{{ messages[0].missing }}]"),
    ("undefined_attr_error", "{{ nope.x }}"),
    ("none_attr", "[{{ val.x }}]"),
    ("strip_edit", "{{ messages[0].content.strip() }}|{{ messages[0].content.lstrip() }}|{{ messages[0].content.rstrip() }}|"),
    ("strip_chars", "{{ 'xxhixx'.strip('x') }}{{ 'xxhixx'.lstrip('x') }}{{ 'xxhixx'.rstrip('x') }}"),
    ("startswith", "{{ s.startswith('Hello') }} {{ s.endswith('World') }} {{ s.startswith('x') }}"),
    ("replace", "{{ s.replace('l', 'L') }} {{ s | replace('o', '0', 1) }} {{ 'ab' | replace('', '-') }}"),
    ("split", "{{ s.split(', ') }} {{ s.split(',')[0] }} {{ s.split(',')[-1] }} {{ 'a  b c ' | split }} {{ 'a b c' | split(none, 1) }} {{ 'abc' | split('') }}"),
    ("join", "{{ ['a', 'b', 1] | join('-') }} {{ ', '.join(['x','y']) }} {{ [] | join }} {{ messages | join(',', attribute='role') }}"),
    ("items", "{% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %}"),
    ("items_filter", "{{ d | items | list }} {{ x | items | list }}"),
    ("dictsort", "{{ {'b': 1, 'A': 2, 'a': 0} | dictsort }} {{ {'b': 1, 'A': 2} | dictsort(case_sensitive=true) }} {{ {'b': 1, 'a': 2} | dictsort(by='value', reverse=true) }}"),
    ("tojson", "{{ messages | tojson }}\n{{ tools | tojson }}\n{{ d | tojson }}\n{{ [1.0, 2.5, -0.0, 1e20, 1e-7, big, neg] | tojson }}"),
    ("tojson_escape", "{{ 'a\"b\\\\c\\n\\t\\u0001é' | tojson }} {{ val | tojson }} {{ nope | tojson }} {{ (1, 'x') | tojson }} {{ {'k': {}} | tojson }} {{ [] | tojson }}"),
    ("print_values", "{{ 1 }} {{ 1.0 }} {{ 1.5e300 }} {{ 1e-10 }} {{ true }} {{ none }} {{ [1, 'a', none, true, 1.5] }} {{ {'a': [1], 'b': {'c': 'd'}} }} {{ (1,) }} {{ () }} {{ big }} {{ f }}"),
    ("print_strings", "{{ [\"it's\", 'say \"hi\"', \"both ' and \\\"\", 'nl\\n', 'tab\\t', '\\\\'] }}"),
    ("arith", "{{ 7 // 2 }} {{ -7 // 2 }} {{ 7 % -3 }} {{ -7 % 3 }} {{ 7.5 // 2 }} {{ 2 ** 10 }} {{ 2 ** -1 }} {{ 2 ** 3 ** 2 }} {{ 7 / 7 }} {{ 1 + 1.5 }} {{ true + 1 }} {{ 3 - 5 }} {{ 1.5 * 2 }} {{ -f }} {{ - - 3 }}"),
    ("arith_errors", "{{ 1 / 0 }}"),
    ("str_ops", "{{ 'ab' * 3 }} {{ 3 * 'x' }} {{ 'a' ~ 1 ~ none ~ true }} {{ 'a' + 'b' }} {{ [1] + [2, 3] }} {{ [1, 2] * 2 }} {{ (1,) + (2,) }}"),
    ("compare", "{{ 1 < 2 }} {{ 1 == 1.0 }} {{ 'a' < 'b' }} {{ [1, 2] < [1, 3] }} {{ none == none }} {{ nope == none }} {{ 1 < 2 < 3 }} {{ 3 > 2 > 2 }} {{ 'a' < 1 }} {{ none < 1 }} {{ true == 1 }} {{ {'a': 1} == {'a': 1} }} {{ (1,) == [1] }}"),
    ("in", "{{ 'ell' in s }} {{ 2 in items }} {{ 'a' in d }} {{ 'z' not in d }} {{ 3 not in items }} {{ 1 in nope }}"),
    ("logic", "{{ true and 'x' }} {{ false or 'y' }} {{ not none }} {{ '' or 0 or 'z' }} {{ 0 and 1 }} {{ not (1 and 0) }}"),
    ("ifexpr", "{{ 'a' if true else 'b' }}{{ 'a' if false else 'b' }}[{{ 'a' if false }}]{{ 'x' if flag else 'y' if empty else 'z' }}"),
    ("slicing", "{{ 'abcdef'[1:3] }} {{ 'abcdef'[::-1] }} {{ 'abcdef'[-2:] }} {{ items[::-1] }} {{ [1,2,3,4,5][1::2] }} {{ [1,2,3][5:] }} {{ 'héllo'[1:3] }} {{ items[-1] }} {{ 'abc'[1] }} {{ (1, 2, 3)[1:] }}"),
    ("index_float", "{{ items[1.0] }} {{ items[true] }} {{ messages.0.role }}"),
    ("literals", "{{ 0x1F }} {{ 0b101 }} {{ 0o17 }} {{ 1_000 }} {{ 1.5e3 }} {{ 'con' 'cat' }} {{ \"\\x41\\101\\u00e9\" }} {{ 1. }}"),
    ("whitespace_control", "a  {%- if true -%}  b  {%- endif -%}  c\n  {{- 'd' -}}  \n e {#- comment -#}  f"),
    ("trim_blocks", "{% if true %}\nline1\n{% endif %}\n  {% if true %}\n  indented\n  {% endif %}\nend\n"),
    ("lstrip_plus", "x\n    {%+ if true %}y{% endif %}\n    {{ 'z' }}\n"),
    ("raw", "{% raw %}{{ not evaluated }}{% endraw %}|{%- raw -%}  a  {%- endraw -%}|"),
    ("comment_ws", "a\n  {# c #}\nb"),
    ("for_loop", "{% for m in messages %}{{ loop.index }}/{{ loop.length }}:{{ m.role }}{% if loop.first %}F{% endif %}{% if loop.last %}L{% endif %} {{ loop.revindex }} {{ loop.revindex0 }} {{ loop.index0 }} {{ loop.previtem is defined }}|{{ loop.nextitem }};{% endfor %}"),
    ("for_else", "{% for x in [] %}x{% else %}empty{% endfor %}{% for x in nope %}x{% else %}none{% endfor %}"),
    ("for_filter", "{% for x in [1, 2, 3, 4] if x is even %}{{ x }}{{ loop.length }}{{ loop.index }} {% endfor %}"),
    ("for_unpack", "{% for a, b in [[1, 2], [3, 4]] %}{{ a }}{{ b }}{% endfor %}{% for (a, b), c in [[[1, 2], 3]] %}{{ a }}{{ b }}{{ c }}{% endfor %}"),
    ("for_string", "{% for c in 'héy' %}[{{ c }}]{% endfor %}{% for k in d %}{{ k }}{% endfor %}"),
    ("loop_scope", "{% set x = 1 %}{% for i in [1, 2] %}{% set x = x + i %}{{ x }}{% endfor %}{{ x }}"),
    ("namespace", "{% set ns = namespace(found=false, n=0) %}{% for m in messages %}{% if m.role == 'assistant' %}{% set ns.found = true %}{% endif %}{% set ns.n = ns.n + 1 %}{% endfor %}{{ ns.found }} {{ ns.n }} {{ ns }}"),
    ("loop_cycle_changed", "{% for i in [1, 1, 2] %}{{ loop.cycle('a', 'b') }}{{ loop.changed(i) }} {% endfor %}"),
    ("recursive", "{% for item in [{'n': 1, 'c': [{'n': 2, 'c': []}]}] recursive %}<{{ item.n }}{{ loop.depth }}{{ loop(item.c) }}>{% endfor %}"),
    ("macro", "{% macro greet(name, punct='!') %}Hi {{ name }}{{ punct }}{% endmacro %}{{ greet('A') }} {{ greet('B', '?') }} {{ greet(name='C') }} {{ greet }}"),
    ("macro_closure", "{% set x = 'outer' %}{% macro m() %}{{ x }}{% endmacro %}{{ m() }}{% set x = 'later' %}{{ m() }}"),
    ("macro_caller", "{% macro wrap() %}[{{ caller() }}]{% endmacro %}{% call wrap() %}inner{% endcall %}"),
    ("macro_recursive", "{% macro fact(n) %}{% if n <= 1 %}1{% else %}{{ n }}*{{ fact(n - 1) }}{% endif %}{% endmacro %}{{ fact(4) }}"),
    ("set_block", "{% set block %}  captured {{ 1 + 1 }}  {% endset %}[{{ block }}]{% set up | upper | trim %} up {% endset %}[{{ up }}]"),
    ("set_tuple", "{% set a, b = 1, 2 %}{{ a }}{{ b }}{% set t = 1, 2 %}{{ t }}"),
    ("with", "{% with a = 1, b = 2 %}{{ a + b }}{% endwith %}[{{ a }}]"),
    ("filter_block", "{% filter upper %}abc {{ 'd' }}{% endfilter %}"),
    ("do", "{% do range(3) %}ok"),
    ("do_error", "{% do raise_exception('boom') %}ok"),
    ("string_filters", "{{ 'hello world' | title }} {{ 'hELLO' | capitalize }} {{ 'Abc' | lower }} {{ 'Abc' | upper }} {{ '  x  ' | trim }} {{ 'xax' | trim('x') }} {{ 'a\\nb\\r\\nc\\n' | lines }} {{ 'abc' | reverse }} {{ 'abc' | first }} {{ 'abc' | last }} {{ 'abc' | length }} {{ 'héllo' | length }}"),
    ("default", "{{ nope | default('d') }} {{ none | default('d') }} {{ '' | default('d', true) }} {{ 'x' | d('d') }} [{{ nope | default }}]"),
    ("number_filters", "{{ -3 | abs }} {{ -1.5 | abs }} {{ '42' | int }} {{ '4.7' | int }} {{ 'x' | int(7) }} {{ 4.7 | int }} {{ '0x1A' | int(base=16) }} {{ '1.5' | float }} {{ 3 | float }} {{ 2.5 | round }} {{ 3.5 | round }} {{ 2.675 | round(2) }} {{ 2.1 | round(method='ceil') }} {{ 123 | round(-1) }} {{ 1 | string }} {{ none | string }} {{ 0 | bool }}"),
    ("seq_filters", "{{ [3, 1, 2] | sort }} {{ ['b', 'A', 'a'] | sort }} {{ ['b', 'A', 'a'] | sort(case_sensitive=true) }} {{ [3, 1, 2] | sort(reverse=true) }} {{ messages | sort(attribute='role') | map(attribute='role') | list }} {{ [1, 2, 2, 'A', 'a'] | unique | list }} {{ [3, 1, 2] | min }} {{ [3, 1, 2] | max }} {{ ['b', 'A'] | min }} {{ [1, 2, 3] | sum }} {{ [1.5, 2] | sum }} {{ messages | length }} {{ d | length }} {{ [] | first }} {{ [1, 2] | last }} {{ d | first }} {{ d | list }} {{ [1, 2] | reverse | list }}"),
    ("select_map", "{{ [1, 2, 3, 4] | select('even') | list }} {{ [1, 0, '', 'a'] | select | list }} {{ [1, 2, 3] | reject('odd') | list }} {{ messages | selectattr('role', 'equalto', 'user') | map(attribute='content') | list }} {{ messages | rejectattr('role', 'eq', 'user') | list | length }} {{ ['a', 'b'] | map('upper') | list }} {{ messages | map(attribute='nope', default='-') | list }} {{ [1, 2, 3, 4, 5] | batch(2) | list }} {{ [1, 2, 3, 4, 5] | batch(2, 0) | list }} {{ [1, 2, 3, 4, 5] | slice(2) | list }} {{ [1, 2] | zip(['a', 'b', 'c']) | list }} {{ [1] | chain([2], (3,)) | list }} {{ {'a': 1} | chain({'b': 2}) }}"),
    ("tests", "{{ 1 is number }} {{ 1.0 is float }} {{ 1 is integer }} {{ 'a' is string }} {{ [1] is sequence }} {{ items is iterable }} {{ d is mapping }} {{ messages[0] is mapping }} {{ nope is defined }} {{ nope is undefined }} {{ val is none }} {{ nope is none }} {{ 1 is none }} {{ true is boolean }} {{ 3 is odd }} {{ 4 is even }} {{ 9 is divisibleby 3 }} {{ 'abc' is lower }} {{ 'ABC' is upper }} {{ 1 is eq 1 }} {{ 1 is lt 2 }} {{ 2 is in [1, 2] }} {{ true is true }} {{ 0 is false }} {{ 'upper' is filter }} {{ 'odd' is test }} {{ s is startingwith 'He' }} {{ s is not endingwith 'x' }} {{ (1, 2) is sequence }} {{ range(2) is sequence }} {{ ([1] + [2]) is sequence }} {{ 'a' is iterable }} {{ 1 is iterable }}"),
    ("range_dict", "{{ range(3) | list }} {{ range(1, 7, 2) | list }} {{ range(5, 0, -2) | list }} {{ dict(a=1, b='x') }} {{ dict({'a': 1}) }} {% for i in range(3) %}{{ i }}{% endfor %}"),
    ("map_get", "{{ d.get('a') }} {{ d.get('zz') }} {{ d.get('zz', 'def') }} {{ d.get('c').get('x') }} {{ d.c.get('x', 'y') }}"),
    ("map_get_error", "{{ items.get(0) }}"),
    ("unknown_method", "{{ s.upper() }}"),
    ("strftime", "{{ strftime_now('%Y-%m-%d %H:%M:%S') }} {{ strftime_now('%d %b %Y') }} {{ strftime_now('%A %B %-d %e %j %y %I %p %a') }} {{ strftime_now('%F %T %Z %z %%') }}"),
    ("raise", "{{ raise_exception('Only user and assistant roles are supported!') }}"),
    ("bos_eos", "{{ bos_token }}|{{ eos_token }}|{{ add_generation_prompt }}"),
    ("extra_context", "{{ val }} {{ items }} {{ f }} {{ big }} {{ neg }} {{ flag }} [{{ empty }}]"),
    ("map_literal", "{{ {'b': 1, 'a': 2} }} {{ {1: 'x', 'k': none}[1] }} {{ {'a': 1}['a'] }} {{ {'a': 1}.a }}"),
    ("syntax_error_unclosed", "{% if true %}x"),
    ("syntax_error_bad_tag", "{% frobnicate %}"),
    ("syntax_error_expr", "{{ 1 + }}"),
    ("unknown_filter", "{{ 1 | nosuchfilter }}"),
    ("unknown_test", "{{ 1 is nosuchtest }}"),
    ("unknown_function", "{{ nosuchfn() }}"),
    ("block_stmt", "{% block body %}in block {{ s }}{% endblock %}"),
    ("generation_tag", "{% generation %}gen{% endgeneration %}|{%- generation -%}x{%- endgeneration -%}"),
    ("nested_loops", "{% for m in messages %}{% for k, v in m | items %}{{ loop.depth }}{{ k }}:{{ v | trim }} {% endfor %}{% endfor %}"),
    ("loop_outside", "[{{ loop }}]"),
    ("loop_outside_attr", "[{{ loop.index }}]"),
    ("tojson_namespace", "{% set ns = namespace(a=1) %}{{ ns | tojson }}"),
    ("string_method_chains", "{{ messages[0]['content'].strip().split(' ')[0] }}|{{ 'A-B-C'.split('-') | join('+') }}"),
    ("keyword_args_splat", "{% macro f(a, b=2) %}{{ a }}{{ b }}{% endmacro %}{{ f(*[1, 3]) }}{{ f(**{'a': 5}) }}"),
    ("trailing_newline", "line\n\n"),
    ("unicode", "{{ 'ÄÖÜ' | lower }} {{ 'straße' | upper }} {{ '日本語'[1] }} {{ '😀a'[0] }} {{ '😀a' | length }} {{ 'a😀b'[::-1] }}"),
    ("sort_mixed", "{{ [3, 'a', none, 1.5, true, [1]] | sort }}"),
    ("float_print", "{{ 0.1 + 0.2 }} {{ 1e16 }} {{ 1e15 }} {{ 123456789.123 }} {{ [0.1 + 0.2, 1e16, 1e-5, 0.0001] }} {{ 100.0 }} {{ 3.0 | int }}"),
    ("int_overflow", "{{ 9223372036854775807 + 1 }} {{ big * 2 }} {{ 2 ** 100 }}"),
]


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "dotnet", "tests", "golden", "jinja")
    os.makedirs(out_dir, exist_ok=True)
    templates = sorted(glob.glob(os.path.join(ROOT, "runtime", "components", "testdata", "*.jinja")))
    templates += sorted(glob.glob(os.path.join(ROOT, "models", "*", "chat_template.jinja")))
    cases = []
    for path in templates:
        rel = os.path.relpath(path, ROOT)
        with open(path, encoding="utf-8") as f:
            source = f.read()
        for name, inputs in SCENARIOS.items():
            cases.append({"name": f"{rel}:{name}", "template": rel, "source": source, "scenario": name, "inputs": inputs})
    for name, source in SNIPPETS:
        cases.append({"name": f"snippet:{name}", "source": source, "scenario": "base", "inputs": BASE})

    tool_dir = os.path.join(HERE, "jinja_golden")
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=tool_dir, check=True)
    exe = os.path.join(tool_dir, "target", "release", "jinja_golden")
    payload = json.dumps([{"source": c["source"], "inputs": c["inputs"]} for c in cases])
    res = subprocess.run([exe], input=payload.encode(), capture_output=True, check=True)
    results = json.loads(res.stdout)

    golden = []
    for c, r in zip(cases, results):
        entry = {"name": c["name"]}
        if "template" in c:
            entry["template"] = c["template"]
        else:
            entry["source"] = c["source"]
        entry["scenario"] = c["scenario"]
        entry["ok"] = r["ok"]
        entry["content"] = r["content"]
        entry["error"] = r["error"]
        entry["single_turn"] = r["single_turn"]
        entry["undeclared"] = r["undeclared"] if r["undeclared_ok"] else None
        entry["edited_source"] = r["edited"] if r["edited"] != c["source"] else None
        golden.append(entry)
    path = os.path.join(out_dir, "prompt_templates.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"scenarios": {**SCENARIOS, "base": BASE}, "cases": golden}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    ok = sum(1 for g in golden if g["ok"])
    print(f"wrote {path}: {len(golden)} cases ({ok} rendered, {len(golden) - ok} errors)")


if __name__ == "__main__":
    main()
