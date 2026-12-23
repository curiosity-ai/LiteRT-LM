// Port of runtime/components/constrained_decoding/: constraint_provider.h, constraint_provider_config.h,
// llg_constraint_config.h, external_constraint_config.h, external_constraint_provider.{h,cc},
// constraint_provider_factory.{h,cc}, tool_choice.h and tool_utils.{h,cc}.
//
// Port note: the std::variant alternatives (ConstraintProviderConfig, ConstraintArg, ToolChoice::choice) become small
// class hierarchies; absl::Status errors are LiteRtLmException with the upstream code and message.
using System.Text.Json.Nodes;

namespace LiteRT.LM.Components.ConstrainedDecoding;

/// <summary>LlgConstraintType: the kind of LLGuidance constraint string.</summary>
public enum LlgConstraintType
{
    /// <summary>Constrain model output to follow the given regular expression.</summary>
    Regex,
    /// <summary>Constrain model output to follow the given JSON schema (llguidance's json_schema.md).</summary>
    JsonSchema,
    /// <summary>Constrain model output to follow the given Lark grammar (llguidance's syntax.md).</summary>
    Lark,
    /// <summary>LLGuidance's internal JSON-based format (deprecated in favor of Lark).</summary>
    LlGuidanceInternal,
}

/// <summary>ConstraintProviderConfig: ExternalConstraintConfig or LlGuidanceConfig.</summary>
public abstract class ConstraintProviderConfig;

/// <summary>ExternalConstraintConfig: usage of an external, user-defined constraint.</summary>
public sealed class ExternalConstraintConfig : ConstraintProviderConfig;

/// <summary>LlGuidanceConfig.</summary>
public sealed class LlGuidanceConfig : ConstraintProviderConfig
{
    /// <summary>Tokens that end generation. Any of them may end the output where the constraint allows it to end, and
    /// none of them can appear anywhere else, not even as text. If empty, the session's single-token stop sequences are
    /// used.</summary>
    public List<uint> EosIds { get; set; } = [];

    /// <summary>Control tokens that should be matched as a single token, instead of treated as bytes (llguidance's
    /// special_tokens.md).</summary>
    public List<string> SpecialTokens { get; set; } = [];

    /// <summary>AddStopTokensAsEosIds: appends the single-token sequences in <paramref name="stopTokenIds"/> to
    /// <see cref="EosIds"/>, skipping duplicates and negative IDs. Multi-token stop sequences are ignored.</summary>
    public void AddStopTokensAsEosIds(IEnumerable<IReadOnlyList<int>> stopTokenIds)
    {
        foreach (var stopSequence in stopTokenIds)
        {
            if (stopSequence.Count != 1 || stopSequence[0] < 0) continue;
            uint tokenId = (uint)stopSequence[0];
            if (!EosIds.Contains(tokenId)) EosIds.Add(tokenId);
        }
    }

    internal LlGuidanceConfig Clone() => new() { EosIds = [.. EosIds], SpecialTokens = [.. SpecialTokens] };
}

/// <summary>ConstraintArg: ExternalConstraintArg or LlGuidanceConstraintArg.</summary>
public abstract class ConstraintArg;

/// <summary>ExternalConstraintArg: a user-defined constraint, used as it is.</summary>
public sealed class ExternalConstraintArg(IConstraint constraint) : ConstraintArg
{
    public IConstraint Constraint { get; } = constraint;
}

/// <summary>LlGuidanceConstraintArg.</summary>
public sealed class LlGuidanceConstraintArg(LlgConstraintType constraintType, string constraintString) : ConstraintArg
{
    public LlgConstraintType ConstraintType { get; } = constraintType;
    public string ConstraintString { get; } = constraintString;
}

/// <summary>ConstraintProvider: creates constraints; maintained by the engine across the sessions of a model.</summary>
public interface IConstraintProvider
{
    /// <summary>CreateConstraint: a constraint from the given constraint argument.</summary>
    IConstraint CreateConstraint(ConstraintArg constraintArg);
}

/// <summary>ExternalConstraintProvider: hands out the constraint of an ExternalConstraintArg.</summary>
public sealed class ExternalConstraintProvider : IConstraintProvider
{
    public IConstraint CreateConstraint(ConstraintArg constraintArg) => constraintArg is ExternalConstraintArg external
        ? external.Constraint
        : throw LiteRtLmException.InvalidArgument("ExternalConstraintProvider only supports ExternalConstraintArg.");
}

/// <summary>Port of constraint_provider_factory.cc.</summary>
public static class ConstraintProviderFactory
{
    /// <summary>CreateConstraintProvider.</summary>
    public static IConstraintProvider CreateConstraintProvider(ConstraintProviderConfig constraintProviderConfig, Tokenizer.Tokenizer tokenizer,
        IEnumerable<IReadOnlyList<int>> stopTokenIds)
    {
        switch (constraintProviderConfig)
        {
            case ExternalConstraintConfig:
                return new ExternalConstraintProvider();
            case LlGuidanceConfig llg:
            {
                var config = llg.Clone();
                if (config.EosIds.Count == 0)
                {
                    // If no EOS tokens are provided in the config, use the single-token stop sequences.
                    config.AddStopTokensAsEosIds(stopTokenIds);
                    if (config.EosIds.Count == 0)
                        throw LiteRtLmException.InvalidArgument("LlGuidanceConfig::eos_ids wasn't set and no valid stop token was found in SessionConfig.");
                }
                return LlgConstraintProvider.Create(tokenizer, config);
            }
            default:
                throw LiteRtLmException.Unimplemented("Unknown ConstraintProviderConfig type.");
        }
    }
}

/// <summary>ToolChoice: whether the model may, must, or must not call the tools it was given, and which of them it may
/// call, like the OpenAI tool_choice parameter.</summary>
public abstract class ToolChoice
{
    private ToolChoice()
    {
    }

    /// <summary>The model decides whether to answer in text, call tools, or both ("auto").</summary>
    public sealed class Auto : ToolChoice;

    /// <summary>The model must answer in text only, with no tool calls ("none").</summary>
    public sealed class None : ToolChoice;

    /// <summary>The model must call at least one tool ("required").</summary>
    public sealed class Required : ToolChoice;

    /// <summary>The model must call the function <see cref="Name"/>, which must be one of the tools given to the model
    /// ({"type": "function", "function": {"name": ...}}).</summary>
    public sealed class ForcedFunction(string name) : ToolChoice
    {
        public string Name { get; } = name;
    }

    /// <summary>The model may only call the functions in <see cref="Names"/>, which must be among the tools given to
    /// the model ({"type": "allowed_tools", ...}). If <see cref="IsRequired"/>, it must call at least one of them;
    /// otherwise it may also answer in text.</summary>
    public sealed class AllowedTools(IReadOnlyList<string> names, bool required = false) : ToolChoice
    {
        public IReadOnlyList<string> Names { get; } = names;
        public bool IsRequired { get; } = required;
    }

    /// <summary>ParseToolChoice (c/conversation.cc): an OpenAI tool_choice: "auto", "none", "required",
    /// {"type": "function", "function": {"name": "..."}}, or {"type": "allowed_tools", "allowed_tools": {...}}.</summary>
    public static ToolChoice Parse(JsonNode? json)
    {
        if (json is JsonValue v && v.TryGetValue(out string? mode))
        {
            switch (mode)
            {
                case "auto": return new Auto();
                case "none": return new None();
                case "required": return new Required();
            }
        }
        else if (GetFunctionName(json) is { } name) return new ForcedFunction(name);
        else if (GetAllowedTools(json) is { } allowed) return allowed;
        throw LiteRtLmException.InvalidArgument(
            $"Unsupported tool_choice: {Dump(json)}. Expected \"auto\", \"none\", \"required\", {{\"type\": \"function\", " +
            "\"function\": {\"name\": \"...\"}} or {\"type\": \"allowed_tools\", \"allowed_tools\": {\"mode\": \"auto\" or \"required\", " +
            "\"tools\": [...]}}.");
    }

    /// <summary>nlohmann's dump() of the tool choice (compact, non-ASCII kept as it is).</summary>
    private static string Dump(JsonNode? json) =>
        json?.ToJsonString(new System.Text.Json.JsonSerializerOptions { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }) ?? "null";

    private static string? StringAt(JsonNode? node, string key) =>
        node is JsonObject o && o[key] is JsonValue v && v.TryGetValue(out string? s) ? s : null;

    /// <summary>GetFunctionName: the name of {"type": "function", "function": {"name": "..."}}.</summary>
    private static string? GetFunctionName(JsonNode? json)
    {
        if (StringAt(json, "type") != "function") return null;
        string? name = StringAt(((JsonObject)json!)["function"], "name");
        return string.IsNullOrEmpty(name) ? null : name;
    }

    /// <summary>GetAllowedTools: {"type": "allowed_tools", "allowed_tools": {"mode": "auto" | "required", "tools":
    /// [{"type": "function", "function": {"name": ...}}, ...]}}.</summary>
    private static AllowedTools? GetAllowedTools(JsonNode? json)
    {
        if (StringAt(json, "type") != "allowed_tools") return null;
        if (((JsonObject)json!)["allowed_tools"] is not JsonObject allowed) return null;
        string? mode = StringAt(allowed, "mode");
        if (mode != "auto" && mode != "required") return null;
        if (allowed["tools"] is not JsonArray { Count: > 0 } tools) return null;
        var names = new List<string>();
        foreach (var tool in tools)
        {
            if (GetFunctionName(tool) is not { } name) return null;
            names.Add(name);
        }
        return new AllowedTools(names, mode == "required");
    }
}

/// <summary>Port of tool_utils.cc.</summary>
public static class ToolUtils
{
    /// <summary>GetToolsArray: the array under "oneOf" / "one_of" / "anyOf" / "any_of" / "tools" of an object, else
    /// <paramref name="tools"/> itself.</summary>
    public static JsonNode? GetToolsArray(JsonNode? tools)
    {
        if (tools is JsonObject o)
        {
            foreach (string key in (ReadOnlySpan<string>)["oneOf", "one_of", "anyOf", "any_of", "tools"])
                if (o.TryGetPropertyValue(key, out var value) && value is JsonArray) return value;
        }
        return tools;
    }
}
