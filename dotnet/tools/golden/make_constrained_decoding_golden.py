"""Records golden data for constrained decoding (LLGuidance) from upstream's engine (litert-lm-api): conversation
replies with a response format (regex / JSON schema through the LLGuidance constraint provider) and with the tool
call constraints of the model data processors (enable_constrained_decoding, tool_choice), greedy and seeded.

For each turn it records the reply (the engine's raw message JSON) or the engine's error exactly as reported.

Usage (from outside the repository, with the litert-lm-api venv):
  python -I make_constrained_decoding_golden.py <repo root> <output json>
"""
import json
import os
import sys

import litert_lm
import litert_lm.conversation as litert_conversation

# Keep the engine's raw message JSON (Message.from_json parses it into Python objects).
litert_conversation.Message.from_json = staticmethod(lambda d: d)  # type: ignore[assignment]

MAX_OUTPUT_TOKENS = 24
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Gets weather information.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "Weather location."},
                "days": {"type": "integer"},
            },
            "required": ["location"],
        },
    },
}
STOCK_TOOL = {
    "type": "function",
    "function": {
        "name": "get_stock_price",
        "description": "Gets stock price.",
        "parameters": {
            "type": "object",
            "properties": {"symbol": {"type": "string", "enum": ["GOOG", "AAPL"]}},
            "required": ["symbol"],
        },
    },
}
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["yes", "no", "maybe"]}, "score": {"type": "integer"}},
    "required": ["answer", "score"],
    "additionalProperties": False,
}
COMPACT_SCHEMA = dict(ANSWER_SCHEMA, **{"x-guidance": {"whitespace_flexible": False}})
NAME_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string", "maxLength": 6}, "tags": {"type": "array", "items": {"type": "string",
                   "enum": ["a", "b"]}, "maxItems": 2}},
    "required": ["name", "tags"],
    "additionalProperties": False,
    "x-guidance": {"whitespace_flexible": False},
}


def regex(p):
    return {"type": "regex", "value": p}


def schema(s):
    return {"type": "json", "value": s if isinstance(s, str) else json.dumps(s)}


GREEDY = {"top_k": 1}
SEEDED = {"top_k": 40, "top_p": 0.95, "temperature": 0.8, "seed": 7}

# Response formats (LLGuidance constraint provider), on every model.
FORMAT_CASES = [
    {"name": "regex_yes_no", "turns": [{"message": "Hello", "response_format": regex("(yes|no)")}]},
    {"name": "regex_words_digits", "turns": [{"message": "Tell me a story.", "response_format": regex("[a-z]+ [0-9]{2}")}]},
    {"name": "regex_sentence", "turns": [{"message": "Hi", "response_format": regex("[A-Z][a-z]{1,5}( [a-z]{1,4}){0,3}\\.")}]},
    {"name": "regex_phone", "turns": [{"message": "Number?", "response_format": regex("\\d{3}-\\d{4}")}]},
    {"name": "json_answer", "turns": [{"message": "Is it raining?", "response_format": schema(ANSWER_SCHEMA)}]},
    {"name": "json_answer_compact", "turns": [{"message": "Is it raining?", "response_format": schema(COMPACT_SCHEMA)}]},
    {"name": "json_name_tags", "turns": [{"message": "Name?", "response_format": schema(NAME_SCHEMA)}]},
    {"name": "json_string", "turns": [{"message": "Word?", "response_format": schema({"type": "string", "maxLength": 5})}]},
    # The constraint of the first message stays the conversation's constraint for the next ones.
    {"name": "regex_then_plain", "turns": [{"message": "Hello", "response_format": regex("(yes|no)")}, {"message": "Again"}]},
    {"name": "plain_then_regex", "turns": [{"message": "Hello"}, {"message": "Again", "response_format": regex("[0-9]{2}")}]},
    {"name": "regex_seeded", "sampler": SEEDED, "turns": [{"message": "Hello", "response_format": regex("[a-z]{2,8}( [a-z]{2,8}){1,3}")}]},
    {"name": "json_seeded", "sampler": SEEDED, "turns": [{"message": "Hello", "response_format": schema(COMPACT_SCHEMA)}]},
    {"name": "error_bad_regex", "turns": [{"message": "Hello", "response_format": regex("(")}]},
    {"name": "error_bad_schema", "turns": [{"message": "Hello", "response_format": schema({"type": "foo"})}]},
    {"name": "error_schema_not_json", "turns": [{"message": "Hello", "response_format": schema("{not json")}]},
]

# Tool call constraints (enable_constrained_decoding, no provider), with tools in the preface.
TOOL_CHOICES = [None, "auto", "none", "required", {"type": "function", "function": {"name": "get_stock_price"}},
                {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [
                    {"type": "function", "function": {"name": "get_weather"}}]}},
                {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [
                    {"type": "function", "function": {"name": "get_weather"}}]}},
                {"type": "function", "function": {"name": "unknown_tool"}}]
TOOL_CASES = [{"name": f"tools_choice_{i}", "tools": [WEATHER_TOOL, STOCK_TOOL], "constrained": True,
               "turns": [{"message": "What is the weather in Paris?", "tool_choice": tc}]} for i, tc in enumerate(TOOL_CHOICES)]
TOOL_CASES += [
    {"name": "tools_choice_then_default", "tools": [WEATHER_TOOL, STOCK_TOOL], "constrained": True,
     "turns": [{"message": "Weather?", "tool_choice": "required"}, {"message": "And GOOG?"}]},
    {"name": "tools_unconstrained", "tools": [WEATHER_TOOL, STOCK_TOOL], "constrained": False,
     "turns": [{"message": "What is the weather in Paris?"}]},
    {"name": "tools_required_seeded", "tools": [WEATHER_TOOL, STOCK_TOOL], "constrained": True, "sampler": SEEDED,
     "turns": [{"message": "Weather?", "tool_choice": "required"}]},
]

MODELS = {
    "runtime/testdata/test_lm.litertlm": FORMAT_CASES + TOOL_CASES,
    "runtime/testdata/fake_gemma4.litertlm": FORMAT_CASES + TOOL_CASES,
    "runtime/testdata/test_lm_deepseek_metadata_tokenizer.litertlm": FORMAT_CASES,
    "runtime/testdata/test_lm_no_model_type.litertlm": FORMAT_CASES[:6] + TOOL_CASES,
    # Gemma 4-style model with the tool call tokens and the thought channel (make_multimodal_gemma4_test_model.py
    # gemma4_tools): FC tool calls under the constraints.
    "dotnet/tests/golden/constrained_decoding/gemma4_tools_test.litertlm": FORMAT_CASES[:6] + TOOL_CASES + [
        {"name": "tools_thinking_required", "tools": [WEATHER_TOOL, STOCK_TOOL], "constrained": True,
         "extra_context": {"enable_thinking": True},
         "turns": [{"message": "Weather in Paris?", "tool_choice": "required"}]},
        {"name": "tools_call_then_response", "tools": [WEATHER_TOOL, STOCK_TOOL], "constrained": True,
         "turns": [{"message": "Weather in Paris?", "tool_choice": "required"},
                   {"message": {"role": "tool", "content": [{"type": "tool_response", "tool_response": {
                       "name": "get_weather", "response": {"temperature": 20}}}]}, "tool_choice": "none"}]},
    ],
}
# Longer replies for the tool call model, so that the calls can end.
MAX_OUTPUT_TOKENS_FOR = {"dotnet/tests/golden/constrained_decoding/gemma4_tools_test.litertlm": 64}


class FixedTool(litert_lm.Tool):
    """A tool with a fixed description (never executed: automatic tool calling is off)."""

    def __init__(self, description):
        self._description = description

    def get_tool_description(self):
        return self._description

    def execute(self, param):
        raise RuntimeError("not executed")


def response_format(rf):
    if rf is None:
        return None
    if rf["type"] == "regex":
        return litert_lm.ResponseFormat.regex(rf["value"])
    return litert_lm.ResponseFormat(type=litert_lm.ResponseFormat.Type.JSON_OBJECT, schema_or_pattern=rf["value"])


def main():
    root, out = sys.argv[1], sys.argv[2]
    cases = []
    for model, specs in MODELS.items():
        try:
            engine = litert_lm.Engine(os.path.join(root, model), backend=litert_lm.Backend.CPU(), max_num_tokens=512)
        except Exception as e:  # noqa: BLE001
            cases.append({"model": model, "engine_error": str(e)})
            continue
        for spec in specs:
            sampler = spec.get("sampler", GREEDY)
            max_output_tokens = MAX_OUTPUT_TOKENS_FOR.get(model, MAX_OUTPUT_TOKENS)
            case = {"model": model, "name": spec["name"], "max_num_tokens": 512, "max_output_tokens": max_output_tokens,
                    "extra_context": spec.get("extra_context"),
                    "sampler": sampler, "tools": spec.get("tools"), "constrained": spec.get("constrained", True),
                    "provider": "tools" not in spec, "turns": []}
            kwargs = {}
            if "extra_context" in spec:
                kwargs["extra_context"] = spec["extra_context"]
            if "tools" in spec:
                kwargs["tools"] = [FixedTool(t) for t in spec["tools"]]
                kwargs["automatic_tool_calling"] = False
            if case["constrained"]:
                kwargs["constrained_decoding_config"] = litert_lm.ConstrainedDecodingConfig(
                    provider=litert_lm.LiteRtLmConstraintProviderType.LL_GUIDANCE if case["provider"] else None)
            try:
                conv = engine.create_conversation(sampler_config=litert_lm.SamplerConfig(**sampler), **kwargs)
            except Exception as e:  # noqa: BLE001
                case["create_error"] = str(e)
                cases.append(case)
                continue
            for turn in spec["turns"]:
                message = turn["message"] if isinstance(turn["message"], dict) else {"role": "user", "content": turn["message"]}
                entry = {"message": message, "response_format": turn.get("response_format"),
                         "tool_choice": turn.get("tool_choice")}
                try:
                    reply = conv.send_message(message, max_output_tokens=max_output_tokens,
                                              response_format=response_format(turn.get("response_format")),
                                              tool_choice=turn.get("tool_choice"))
                    reply.pop("executor_stats", None)  # Timings.
                    entry["reply"] = reply
                    entry["token_count"] = conv.token_count
                except Exception as e:  # noqa: BLE001
                    entry["error"] = str(e)
                case["turns"].append(entry)
                if "error" in entry:
                    break
            conv.close()
            cases.append(case)
            print(model.split("/")[-1], spec["name"], [t.get("reply", {}).get("content", t.get("error", ""))
                                                       if isinstance(t.get("reply"), dict) else t.get("error", "")[:120]
                                                       for t in case["turns"]])
        engine.close()
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"cases": cases}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(cases)} cases")


if __name__ == "__main__":
    main()
