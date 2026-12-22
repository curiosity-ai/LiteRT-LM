"""Records Conversation golden data for the C# port of LiteRT-LM from upstream's engine (litert-lm-api).

For each model and conversation, every user turn records the prompt text the message renders to
(render_message_to_string), the reply of a greedy decode, and the number of tokens in the session afterwards (which
checks that channel content, e.g. thinking, is rewound out of the KV cache like upstream does).

Usage: python make_conversation_golden.py <repo root> <output json>
"""
import json
import os
import sys

import litert_lm

MODELS = [
    "runtime/testdata/test_lm.litertlm",
    "runtime/testdata/test_lm_deepseek_metadata_tokenizer.litertlm",
    "runtime/testdata/fake_gemma4.litertlm",
    "runtime/testdata/test_lm_no_model_type.litertlm",
]

CONVERSATIONS = {
    "three_turns": {"turns": ["Hello", "What is 2+2?", "Tell me more."]},
    "system": {"system": "You are a helpful assistant.", "turns": ["Hi there", "Thanks"]},
    "content_list": {"turns": [[{"type": "text", "text": "Hello"}, {"type": "text", "text": " world"}], "Again"]},
}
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
TOOL_HISTORY = [
    {"role": "user", "content": "How is the weather in Paris?"},
    {"role": "assistant", "tool_calls": [
        {"type": "function", "function": {"name": "get_weather", "arguments": {"location": "Paris", "days": 2}}}]},
    {"role": "tool", "content": [
        {"type": "tool_response", "tool_response": {"location": "Paris", "temperature": 20.5, "weather": "Sunny"}}]},
]
CONVERSATIONS["tools"] = {"tools": [WEATHER_TOOL], "turns": ["What about London?", "Thanks"]}
CONVERSATIONS["tool_history"] = {"tools": [WEATHER_TOOL], "messages": TOOL_HISTORY, "turns": ["And tomorrow?"]}
CONVERSATIONS["tool_response_turn"] = {"tools": [WEATHER_TOOL], "turns": [
    "Weather in Rome?",
    {"role": "tool", "content": [{"type": "tool_response", "tool_response": {"location": "Rome", "weather": "Rain"}}]},
]}
# The same tool conversations under real model templates (chat_template overrides the model's own).
for tpl in ["google-gemma-3n-e2b-it-tools.jinja", "google-gemma-4-multi-prefill.jinja"]:
    for base in ["tools", "tool_history", "tool_response_turn"]:
        CONVERSATIONS[f"{base}@{tpl}"] = dict(CONVERSATIONS[base], chat_template="runtime/components/testdata/" + tpl)
MAX_OUTPUT_TOKENS = 12


class FixedTool(litert_lm.Tool):
    """A tool with a fixed description (never executed: automatic tool calling is off)."""

    def __init__(self, description):
        self._description = description

    def get_tool_description(self):
        return self._description

    def execute(self, param):
        raise RuntimeError("not executed")


def main():
    root, out = sys.argv[1], sys.argv[2]
    cases = []
    for model in MODELS:
        try:
            engine = litert_lm.Engine(os.path.join(root, model), backend=litert_lm.Backend.CPU(), max_num_tokens=256)
        except Exception as e:  # noqa: BLE001
            cases.append({"model": model, "engine_error": str(e)})
            continue
        for name, conv_spec in CONVERSATIONS.items():
            case = {"model": model, "name": name, "max_num_tokens": 256, "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "system": conv_spec.get("system"), "turns": []}
            try:
                kwargs = {}
                if "tools" in conv_spec:
                    kwargs["tools"] = [FixedTool(t) for t in conv_spec["tools"]]
                    kwargs["automatic_tool_calling"] = False
                    case["tools"] = conv_spec["tools"]
                if "chat_template" in conv_spec:
                    with open(os.path.join(root, conv_spec["chat_template"]), encoding="utf-8") as f:
                        kwargs["chat_template"] = f.read()
                    case["chat_template"] = conv_spec["chat_template"]
                if "messages" in conv_spec:
                    kwargs["messages"] = conv_spec["messages"]
                    case["messages"] = conv_spec["messages"]
                conv = engine.create_conversation(sampler_config=litert_lm.SamplerConfig(top_k=1),
                                                  system_message=conv_spec.get("system"), **kwargs)
            except Exception as e:  # noqa: BLE001
                case["create_error"] = str(e)
                cases.append(case)
                continue
            for turn in conv_spec["turns"]:
                message = turn if isinstance(turn, dict) else {"role": "user", "content": turn}
                entry = {"message": message}
                try:
                    entry["rendered"] = conv.render_message_to_string(message)
                    entry["reply"] = conv.send_message(message, max_output_tokens=MAX_OUTPUT_TOKENS)
                    entry["token_count"] = conv.token_count
                except Exception as e:  # noqa: BLE001
                    entry["error"] = str(e)
                case["turns"].append(entry)
                if "error" in entry:
                    break
            conv.close()
            cases.append(case)
        engine.close() if hasattr(engine, "close") else None
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"cases": cases}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(cases)} cases")


if __name__ == "__main__":
    main()
