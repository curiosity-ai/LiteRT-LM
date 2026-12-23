#!/usr/bin/env python3
"""Records upstream PromptTemplate outputs for the C# port's golden tests.

Runs tools/golden/jinja_golden (upstream's minijinja_template.rs environment with minijinja 3.1.0, plus
EditTemplateForMinijinja) on
  * every chat template in the repository (runtime/components/testdata/*.jinja, models/*/chat_template.jinja) under
    several conversations (system prompt, multi-turn, tools, tool calls and responses, multimodal content, thinking
    flags, empty history), and
  * a battery of small templates covering the lexer, parser, operators, filters, tests and functions.

and records minijinja 3.1.0's own template tests (minijinja/tests/inputs/*, the inputs of its test_vm snapshot test,
with the refs/ templates they load) rendered by upstream's environment (minijinja_engine.json).

Usage: python3 dotnet/tools/golden/make_jinja_golden.py dotnet/tests/golden/jinja [minijinja-3.1.0 source dir]
Needs cargo (fetches minijinja 3.1.0, serde_json, chrono and regex from crates.io); without a source dir the minijinja
3.1.0 repository archive is downloaded from GitHub for its test inputs.
"""
import glob
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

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
    # groupby, indent, format, pprint, debug, urlencode (not compiled in upstream), auto escaping, multi-template tags.
    ("groupby", "{% for g in messages | groupby('role') %}{{ g.grouper }}:{{ g.list | length }}:{{ g[0] }}:{{ g[1] | map(attribute='content') | list }};{% endfor %}{{ messages | groupby('role') }}"),
    ("groupby_default_case", "{% for k, v in [{'a': 'X', 'n': 1}, {'a': 'x', 'n': 2}, {'a': 'y', 'n': 3}, {'n': 4}, {'a': 1, 'n': 5}, {'a': 1.0, 'n': 6}] | groupby('a', default='z') %}{{ k }}={{ v | map(attribute='n') | list }} {% endfor %}|{% for g in [{'a': 'X'}, {'a': 'x'}, {'a': 'X'}] | groupby(attribute='a', case_sensitive=true) %}{{ g.grouper }}{{ g.list | length }} {% endfor %}"),
    ("groupby_path", "{% for g in [{'p': {'q': 2}}, {'p': {'q': 1}}, {'p': {'q': 2}}] | groupby('p.q') %}{{ g.grouper }}{{ g.list | length }}{% endfor %} {{ tools | groupby('function.name') | map(attribute='grouper') | list }} {{ [[1, 'b'], [0, 'a'], [1, 'c']] | groupby('0') | list }}"),
    ("groupby_values", "{% set g = (messages | groupby('role'))[0] %}{{ g }} {{ g | length }} {{ g is sequence }} {{ g | tojson }} {{ g.list }} {{ g | list }} {{ g.grouper }} [{{ g[2] }}] [{{ g.nope }}] {{ g | pprint }} {{ [] | groupby('x') }} {{ none | groupby('x') }}"),
    ("groupby_missing_attr", "{{ messages | groupby }}"),
    ("groupby_not_iterable", "{{ 42 | groupby('x') }}"),
    ("groupby_unknown_kwarg", "{{ messages | groupby('role', foo=1) }}"),
    ("indent", "[{{ 'a\\nb\\n\\nc\\n' | indent }}]|[{{ 'a\\nb' | indent(2, true) }}]|[{{ 'a\\n\\nb' | indent(2, true, true) }}]|[{{ 'a\\r\\n\\r\\nb\\r\\n' | indent(width=3, first=true, blank=true) }}]|[{{ '' | indent }}]|[{{ '' | indent(first=true) }}]|[{{ 'x' | indent(first=true) }}]|[{{ 5 | indent }}]|[{{ '\\n' | indent(1, true, true) }}]|[{{ 'a\\n  b' | indent(0) }}]|[{{ 'a\\n\\n' | indent(2, blank=true) }}]|{{ ('<a>' | safe | indent) is safe }}{{ ('a' | indent) is safe }}"),
    ("indent_negative", "{{ 'a' | indent(-1) }}"),
    ("indent_string_width", "{{ 'a' | indent('x') }}"),
    ("indent_bad_first", "{{ 'a\\nb' | indent(2, 'yes') }}"),
    ("indent_unknown_kwarg", "{{ 'a' | indent(2, foo=1) }}"),
    ("indent_float_width", "{{ 'a\\nb' | indent(2.0) }}"),
    ("indent_too_many", "{{ 'a' | indent(1, true, true, 4) }}"),
    ("format_ints", "{{ '%d|%5d|%-5d|%05d|%+d|% d|%i|%+05d|%-+5d|%d|%s|%5s|%.1s|%3d|%ld|%hi' | format(42, 42, 42, 42, 42, 42, -7, 3, 3, true, -42, 1, 123, -5, 6, 7) }}"),
    ("format_floats", "{{ '%.2f|%10.3f|%-10.1f|%e|%E|%g|%G|%.3g|%#.0f|%F|%f|%s|%s|%s|%s|%s' | format(3.14159, 2.5, -1.25, 12345.678, 0.000123, 1e20, 0.0001, 1234567.0, 2.0, 1.5, -0.0, 1e16, 0.1, 1.5e-7, 2.0, -0.0) }}"),
    ("format_floats2", "{{ '%g|%g|%g|%.0e|%#.0e|%10.2e|%010.2f|%+.1f|% .1f|%#g|%.0g|%G|%e|%.3f' | format(100000.0, 1000000.0, 1e-5, 12345.0, 12345.0, 0.5, -3.14159, 2.0, 2.0, 2.0, 0.5, 1e-10, 0.0, 2.5) }}"),
    ("format_hex", "{{ '%x|%X|%o|%#x|%#X|%#o|%c|%c|%%|%s|%s|%s|%5.1f%%|%s|%s|%5c|%-3c|' | format(255, 255, 8, 255, 255, 8, 65, 'z', none, true, [1, 'a'], 99.44, d, nope, 66, 'q') }}"),
    ("format_ints_as_floats", "{{ '%e|%.2E|%f|%.0f|%g|%G|%#x|%x|%#.0e|%.1f|%010.1f|%-8.2e|%+g' | format(12345, 7, 3, 3, 1234567, 10, -255, -255, 5, -3, 42, 7, 1) }}"),
    ("format_mapping", "{{ '%(a)s-%(b)05d' | format({'a': 'x', 'b': 7}) }} {{ '%(a)s' | format(dict(a=1)) }} {{ '%(a)s %s' | format({'a': 1}) }} {{ '%s' | format(x=1) }} {{ 'none' | format() }} {{ '%s' | format(1, 2) }}"),
    ("format_mapping_not_map", "{{ '%(a)s' | format('x') }}"),
    ("format_mapping_missing", "{{ '%(z)s' | format({'a': 1}) }}"),
    ("format_mapping_no_args", "{{ '%(z)s' | format() }}"),
    ("format_missing_arg", "{{ '%s %s' | format(1) }}"),
    ("format_bad_type", "{{ 'ab%r' | format(1) }}"),
    ("format_incomplete", "{{ 'abc %' | format(1) }}"),
    ("format_incomplete_key", "{{ 'x%(abc' | format({}) }}"),
    ("format_not_string", "{{ 42 | format(1) }}"),
    ("format_string_as_int", "{{ 'a %5d' | format('x') }}"),
    ("format_float_as_int", "{{ '%d' | format(2.5) }}"),
    ("format_char_multi", "{{ '%c' | format('ab') }}"),
    ("format_char_negative", "{{ '%c' | format(-1) }}"),
    ("format_char_range", "{{ '%c' | format(1114112) }}"),
    ("format_char_float", "{{ '%c' | format(1.5) }}"),
    ("format_safe", "{{ '<%s>' | safe | format('<b>') }} {{ ('<%s>' | safe | format('<b>')) is safe }} {{ '<%s>' | format('<b>' | safe) }} {{ ('<%s>' | format('x')) is safe }} {{ '%s|%d|%.1f|%5s' | safe | format('<a>' | safe, 5, 1.25, '&') }}"),
    ("format_safe_char", "{{ '%c' | safe | format(65) }}"),
    ("format_width_unicode", "{{ '[%5s|%-5s|%.2s|%4c]' | format('é', 'ü', 'héllo', 'é') }}"),
    ("format_bool", "{{ '%s|%d|%5s|%-6s|%x|%.1f|%05d|%e|%c' | format(true, true, false, true, true, false, true, true, true) }}"),
    ("format_big", "{{ '%d|%x|%s|%e|%o' | format(big, big, big, big, big) }} {{ '%d|%+d' | format(-9223372036854775807 - 1, 2 ** 100) }}"),
    ("pprint", "{{ d | pprint }}|{{ messages | pprint }}|{{ [] | pprint }}|{{ {} | pprint }}|{{ (1, [2, 3]) | pprint }}|{{ \"it's\" | pprint }}|{{ none | pprint }}|{{ nope | pprint }}|{{ 1.5 | pprint }}|{{ 1e20 | pprint }}|{{ true | pprint }}|{{ range(3) | pprint }}|{{ namespace(a=1) | pprint }}|{{ big | pprint }}|{{ 'x' | safe | pprint }}|{{ (pprint is defined) }}"),
    ("pprint_values", "{% macro m() %}{% endmacro %}{{ m | pprint }}|{{ range | pprint }}|{{ raise_exception | pprint }}|{% for x in [1] %}{{ loop | pprint }}{% endfor %}|{{ dict(a=[1, {'b': ()}]) | pprint }}|{{ 'ab' | split('') | pprint }}|{{ d | items | pprint }}|{{ [1, 2] | reverse | pprint }}|{{ ['a'] | zip([1]) | pprint }}|{{ (1,) | pprint }}|{{ [(1, 2)] | pprint }}|{{ {'k': (1,)} | pprint }}|{{ [1e-5, 0.1, -0.0, 1e16, 123456789.0] | pprint }}"),
    ("debug_args", "{{ debug(d) }}|{{ debug(1, 'x') }}|{{ debug() is string }}|{{ debug(none) }}|{{ debug([debug, 42]) }}|{{ debug(true, false, 42) }}"),
    ("debug_kwargs", "{{ debug(k=1) }}"),
    ("debug_state", "{{ debug() }}"),
    ("debug_state_nested", "{% set x = 1 %}{% set ns = namespace(a=[1]) %}{% macro m(a) %}{{ debug() }}{% endmacro %}{% for i in [1] %}{% with y = 2 %}{{ debug() }}{{ m(3) }}{% endwith %}{% endfor %}"),
    ("debug_state_block", "{% block body %}{% autoescape true %}{{ debug() }}{% endautoescape %}{% endblock %}"),
    ("urlencode", "{{ 'a b' | urlencode }}"),
    ("autoescape_html", "{% autoescape true %}{{ s }}|{{ '<a href=\"/x\">' }}|{{ '<b>' | safe }}|{{ 1 }}|{{ 1.5 }}|{{ none }}|{{ true }}|{{ nope }}|{{ ['<', 1] }}|{{ d }}|{{ '<' | e }}|{{ '<' | escape | e }}|{{ \"'&\" }}|{{ '12' }}|{{ big }}{% endautoescape %}|{{ '<' }}|{{ '<' | e }}|{{ ('<' | e) is safe }}"),
    ("autoescape_captures", "{% autoescape 'html' %}{% set x %}<{{ '<' }}{% endset %}{{ x }}|{{ x is safe }}{% macro m() %}<{{ '&' }}{% endmacro %}|{{ m() }}|{{ m() is safe }}|{% filter upper %}<i>{{ '<' }}{% endfilter %}|{% set y | upper %}<{{ '<' }}{% endset %}{{ y }}{% endautoescape %}|{{ m() is safe }}|{{ m() }}|{{ x }}"),
    ("autoescape_concat", "{% autoescape true %}{{ ('<b>' | safe) ~ '<i>' }}|{{ '<i>' ~ ('<b>' | safe) }}|{{ ('<b>' | safe) + '<i>' }}|{{ (('<b>' | safe) ~ '<i>') is safe }}|{{ ('<a>' | safe) ~ ('<b>' | safe) }}|{{ '<' ~ '>' }}|{{ ('<b>' | safe) ~ 1 }}|{{ (('a' | safe) + ('b' | safe)) is safe }}|{{ ('<b>' | safe) ~ none }}|{{ ('<b>' | safe) ~ [1, '<'] }}{% endautoescape %}|{{ (('<b>' | safe) ~ '<i>') is safe }}|{{ ('<b>' | safe) ~ '<i>' }}|{{ (('a' | safe) ~ ('b' | safe)) is safe }}"),
    ("autoescape_join", "{% autoescape true %}{{ ['<a>', '<b>'] | join(', ') }}|{{ ['<a>', '<b>' | safe] | join('<br>') }}|{{ ['<a>', '<b>'] | join('<br>' | safe) }}|{{ (['<a>'] | join) is safe }}|{{ (['<a>' | safe] | join) is safe }}|{{ [1, none, '&'] | join('&') }}|{{ [{'x': '<'}] | join(attribute='x') }}|{{ [{'x': '<' | safe}, {'x': '>'}] | join(attribute='x') }}{% endautoescape %}|{{ ['<a>', '<b>' | safe] | join('<br>') }}|{{ (['<a>' | safe] | join) is safe }}|{{ (['<a>'] | join('x' | safe)) is safe }}"),
    ("autoescape_replace", "{% autoescape true %}{{ '<a>' | replace('a', '<b>') }}|{{ ('<a>' | safe) | replace('a', '<b>') }}|{{ ('<a>' | safe | replace('a', '<b>')) is safe }}|{{ '<a>' | replace('a', '<b>' | safe) }}|{{ '<a>' | replace('<' | safe, '[') }}|{{ ('<a>' | safe) | replace('<', '&', 1) }}{% endautoescape %}|{{ ('<a>' | safe | replace('a', '<b>')) is safe }}"),
    ("autoescape_json", "{% autoescape 'json' %}{{ s }}|{{ d }}|{{ items }}|{{ none }}|{{ nope }}|{{ 1.5 }}|{{ '<b>' | safe }}|{{ 'a\\nb\\u0001\"\\\\' }}|{{ '<' | e }}|{{ [1.0, 1e20, big, -0.0, 1e-7] }}{% set x %}{{ 'q' }}{% endset %}|{{ x }}|{{ x is safe }}|{{ ('a' | safe) ~ 'b' }}|{{ true }}|{{ (1, 'x') }}|{{ {1: 'a', true: 'b'} }}|{{ ['a'] | join('<') }}{% endautoescape %}"),
    ("autoescape_json_bad_key", "{% autoescape 'json' %}{{ {none: 1} }}{% endautoescape %}"),
    ("autoescape_values", "{% autoescape false %}{{ '<' }}{% endautoescape %}|{% autoescape 'none' %}{{ '<' }}{% endautoescape %}|{% autoescape 1 %}{{ '<' }}{% endautoescape %}|{% autoescape 0 %}{{ '<' }}{% endautoescape %}|{% autoescape none %}{{ '<' }}{% endautoescape %}|{% autoescape nope %}{{ '<' }}{% endautoescape %}|{% autoescape [] %}{{ '<' }}{% endautoescape %}|{% autoescape true %}{% autoescape false %}{{ '<' }}{% endautoescape %}{{ '<' }}{% autoescape true %}{{ '<' }}{% endautoescape %}{% endautoescape %}|{% autoescape 1.0 %}{{ '<' }}{% endautoescape %}|{% autoescape 'json' %}{% autoescape true %}{{ '<' }}{% endautoescape %}{% endautoescape %}"),
    ("autoescape_invalid", "{% autoescape 'xml' %}x{% endautoescape %}"),
    ("autoescape_tojson", "{% autoescape true %}{{ d | tojson }}|{{ s | tojson }}|{{ (s | tojson) is safe }}{% endautoescape %}"),
    ("autoescape_filters", "{% autoescape true %}{{ '<A>' | lower }}|{{ ('<A>' | safe | lower) }}|{{ '<a b>' | title }}|{{ ('<a b>' | safe) | capitalize }}|{{ ('<a>' | safe) | trim }}|{{ ('<a>,<b>' | safe) | split(',') | list }}|{{ ('<a>' | safe) | first }}|{{ ('<a>' | safe) | reverse }}|{{ ('<a>' | safe) | string }}|{{ ('<a>' | safe) | indent(first=true) }}|{{ ('<a>' | safe) | format() }}|{{ '%s' | format('<a>') }}|{{ '%s' | safe | format('<a>') }}|{{ ('<a>\\n<b>' | safe) | lines | list }}|{{ ('<a>' | safe) | lstrip }}|{{ ('<a>' | safe) | upper | lower }}|{{ ['<a>' | safe] | map('upper') | list }}{% endautoescape %}"),
    ("autoescape_loop_recursive", "{% autoescape true %}{% for item in [{'n': '<1>', 'c': [{'n': '<2>', 'c': []}]}] recursive %}<{{ item.n }}{{ loop(item.c) }}>{% endfor %}{% endautoescape %}"),
    ("autoescape_call", "{% macro wrap() %}[{{ caller() }}]{% endmacro %}{% autoescape true %}{% call wrap() %}<{{ '<' }}>{% endcall %}{% endautoescape %}|{% call wrap() %}<{{ '<' }}>{% endcall %}"),
    ("autoescape_mul", "{% autoescape true %}{{ ('<b>' | safe) * 2 }}|{{ (('<b>' | safe) * 2) is safe }}|{{ '<' * 2 }}{% endautoescape %}|{{ (('<b>' | safe) * 2) is safe }}"),
    ("autoescape_undeclared", "{% autoescape flag %}{{ inner }}{% endautoescape %}"),
    ("include_missing", "{% include 'nope' %}"),
    ("include_choices", "{% include ['a', 'b'] %}"),
    ("include_ignore", "a{% include 'nope' ignore missing %}b{% include ['x', 'y'] ignore missing with context %}c{% include 'nope' without context ignore missing %}d{% include [] %}e"),
    ("include_none", "{% include none %}"),
    ("include_number_choice", "{% include ['nope', 42] %}"),
    ("include_self", "{% if ns is not defined %}{% set ns = namespace(n=0) %}{% endif %}{% set ns.n = ns.n + 1 %}<{{ ns.n }}{% if ns.n < 3 %}{% include 'template' %}{% endif %}>"),
    ("include_self_choice", "{% if g is not defined %}{% set g = 1 %}[{% include ['nope', 'template'] %}]{% else %}inner{% endif %}"),
    ("include_self_recursion", "{% include 'template' %}"),
    ("include_error_inside", "{% if x is not defined %}{% set x = 1 %}{% include 'template' %}{% else %}{{ 1 / 0 }}{% endif %}"),
    ("include_bad_syntax", "{% include 'x' ignore %}"),
    ("import_self", "{% macro hello(n) %}Hello {{ n }}!{% endmacro %}{% set _private = 1 %}{% set pub = 2 %}{% if g is not defined %}{% set g = 1 %}{% import 'template' as m %}{{ m.hello('x') }}|{{ m.pub }}|[{{ m._private }}]|{{ m }}|{{ m.g }}{% endif %}"),
    ("from_import_self", "{% macro hello(n) %}Hello {{ n }}!{% endmacro %}{% set v = 5 %}{% if g is not defined %}{% set g = 1 %}{% from 'template' import hello, v as w with context %}{{ hello('y') }}{{ w }}{% from 'template' import nope %}[{{ nope }}]{% endif %}"),
    ("from_import_private", "{% from 'template' import _x %}"),
    ("import_missing", "{% import 'nope' as m %}"),
    ("from_import_missing", "{% from 'nope' import a %}"),
    ("extends_self", "{% extends 'template' %}"),
    ("extends_missing", "{% extends 'nope' %}"),
    ("extends_not_string", "{% extends 42 %}"),
    ("extends_guarded", "{% if g is not defined %}{% set g = 1 %}{% extends 'template' %}{% endif %}[{% block b %}B{{ g }}{% endblock %}]"),
    ("block_super", "{% block b %}x{{ super() }}{% endblock %}"),
    ("super_outside", "{{ super() }}"),
    ("block_twice", "{% block b %}{% endblock %}{% block b %}{% endblock %}"),
    ("block_required", "a{% block b required %}{% endblock %}"),
    ("block_required_body", "{% block b required %}x{% endblock %}"),
    ("block_scoped", "{% block b scoped %}y{% endblock %}"),
    ("block_in_macro", "{% macro m() %}{% block b %}{% endblock %}{% endmacro %}"),
    ("loop_controls", "{% for x in [1] %}{% break %}{% endfor %}"),
    ("function_values", "{{ range }}|{{ strftime_now }}|{{ [range, raise_exception] }}|{{ range is defined }}|{{ range is mapping }}"),
    ("macro_attrs", "{% macro m(a, b=1) %}{{ caller() }}{% endmacro %}{% macro n() %}{% endmacro %}{{ m.name }}|{{ m.arguments }}|{{ m.caller }}|{{ n.caller }}|{{ m['name'] }}|{% call m(1) %}c{% endcall %}"),
    ("macro_caller_kwarg", "{% macro m() %}x{% endmacro %}{{ m(caller=1) }}"),
    ("macro_duplicate_arg", "{% macro m(a) %}x{% endmacro %}{{ m(1, a=2) }}"),
    ("macro_defaults_order", "{% set a = 'outer' %}{% macro m(a, b=a) %}{{ a }}-{{ b }}{% endmacro %}{{ m('x') }}|{{ m('x', 'y') }}"),
    ("macro_closure_debug", "{% set x = 1 %}{% macro m() %}{{ x }}{% endmacro %}{% set x = 2 %}{% set y = 3 %}{{ m() }}{% for i in [1] %}{% set x = 4 %}{{ m() }}{% endfor %}"),
    ("self_block", "{% block title %}T{{ s }}{% endblock %}|{{ self.title() }}|{{ self.title(1, 2) }}"),
    ("self_block_missing", "{{ self.nope() }}"),
    ("unpack_string", "{% for a, b in ['ab'] %}{{ a }}{% endfor %}"),
    ("unpack_none", "{% set a, b = none %}"),
]

MINIJINJA_ARCHIVE = "https://github.com/mitsuhiko/minijinja/archive/refs/tags/3.1.0.tar.gz"


def engine_cases(mj_dir):
    """minijinja's test_vm inputs (tests/inputs/*: a JSON context, then the template) with the refs/ templates each one
    loads. Skipped: inputs whose $settings upstream's environment cannot express (strict undefined behavior, line
    statements) and inputs that need test_vm's extra values (the get_args function, one_shot_iterator)."""
    inputs = os.path.join(mj_dir, "minijinja", "tests", "inputs")
    refs_dir = os.path.join(inputs, "refs")
    refs = {}
    for name in sorted(os.listdir(refs_dir)):
        if name.endswith((".txt", ".html")):
            with open(os.path.join(refs_dir, name), encoding="utf-8") as f:
                refs[name] = f.read()
    cases, skipped = [], []
    for name in sorted(os.listdir(inputs)):
        path = os.path.join(inputs, name)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            contents = f.read()
        ctx_src, source = contents.split("\n---\n", 1)
        ctx = json.loads(ctx_src)
        if "$settings" in ctx or "get_args" in source or "one_shot_iterator" in source:
            skipped.append(name)
            continue
        # The refs the template names (transitively), like test_vm's environment which holds all of them.
        used, todo = {}, [ctx_src, source]
        while todo:
            text = todo.pop()
            for ref, ref_source in refs.items():
                if ref not in used and ref in text:
                    used[ref] = ref_source
                    todo.append(ref_source)
        cases.append({"name": name, "source": source, "inputs": ctx, "templates": used})
    return cases, skipped


def run_tool(exe, cases):
    payload = json.dumps(cases)
    res = subprocess.run([exe], input=payload.encode(), capture_output=True, check=True)
    return json.loads(res.stdout)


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
    exe = os.path.join(tool_dir, "target", "release", "minijinja_template")
    results = run_tool(exe, [{"source": c["source"], "inputs": c["inputs"]} for c in cases])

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

    with tempfile.TemporaryDirectory() as tmp:
        mj_dir = sys.argv[2] if len(sys.argv) > 2 else None
        if mj_dir is None:
            archive = os.path.join(tmp, "minijinja.tar.gz")
            urllib.request.urlretrieve(MINIJINJA_ARCHIVE, archive)
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
            mj_dir = os.path.join(tmp, "minijinja-3.1.0")
        engine, skipped = engine_cases(mj_dir)
    results = run_tool(exe, [{"source": c["source"], "inputs": c["inputs"], "name": c["name"], "templates": c["templates"]}
                             for c in engine])
    for c, r in zip(engine, results):
        c["ok"] = r["ok"]
        c["content"] = r["content"]
        c["error"] = r["error"]
    path = os.path.join(out_dir, "minijinja_engine.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"source": MINIJINJA_ARCHIVE, "skipped": skipped, "cases": engine}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    ok = sum(1 for c in engine if c["ok"])
    print(f"wrote {path}: {len(engine)} cases ({ok} rendered, {len(engine) - ok} errors), {len(skipped)} skipped")


if __name__ == "__main__":
    main()
