// Port of llguidance-1.9.1/src/api.rs (TopLevelGrammar, GrammarWithLexer, GrammarInit, LLGuidanceOptions, NodeProps,
// GenOptions, GenGrammarOptions, GrammarId, RegexExt, StopReason, ParserLimits, SkipSpec).
//
// Port note: serde (de)serialization is done by hand over System.Text.Json.Nodes with serde's field names;
// JSON values (json_schema) are JsonNode trees (object member order is preserved, like serde_json's preserve_order).

using System.Text.Json.Nodes;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.Json;

namespace LiteRT.LM.LLGuidance;

/// <summary>
/// A collection of grammars, with a designated "start" grammar at first position. Grammars can refer to each other
/// via GenGrammar nodes.
/// </summary>
public sealed class TopLevelGrammar
{
    public List<GrammarWithLexer> Grammars = [];
    public int? MaxTokens;

    public TopLevelGrammar Clone() => new() { Grammars = Grammars.ConvertAll(g => g.Clone()), MaxTokens = MaxTokens };

    public static TopLevelGrammar FromLarkOrGrammarList(string s)
    {
        char? firstNonWhitespace = null;
        foreach (var r in s.EnumerateRunes())
        {
            if (!RegexSyntax.Unicode.IsWhitespace((uint)r.Value))
            {
                firstNonWhitespace = r.IsBmp ? (char)r.Value : '\0';
                break;
            }
        }
        if (firstNonWhitespace == null) throw new LLGuidanceException("Empty grammar");
        return firstNonWhitespace == '{' ? FromJson(JsonUtil.Parse(s)) : FromLark(s);
    }

    public static TopLevelGrammar FromRegex(string rx) => FromGrammar(GrammarWithLexer.FromRegex(rx));

    public static TopLevelGrammar FromLark(string larkGrammar) => FromGrammar(GrammarWithLexer.FromLark(larkGrammar));

    public static TopLevelGrammar FromJsonSchema(JsonNode? jsonSchema) => FromGrammar(GrammarWithLexer.FromJsonSchema(jsonSchema));

    public static TopLevelGrammar FromGrammar(GrammarWithLexer grammar) => new() { Grammars = [grammar], MaxTokens = null };

    /// <summary>
    /// The data is of different format, depending on tag:
    /// "regex" - Rust regex; "json" or "json_schema" - (stringified) JSON schema; "json_object" - equivalent to
    /// {"type":"object"}; "lark" - Lark-like grammar; "llguidance" or "guidance" - a list of Lark or JSON schemas in
    /// JSON format.
    /// </summary>
    public static TopLevelGrammar FromTaggedStr(string tag, string data) => tag switch
    {
        "regex" => FromRegex(data),
        "json" or "json_schema" => FromJsonSchema(JsonUtil.Parse(data)),
        "json_object" => FromJsonSchema(new JsonObject { ["type"] = "object" }),
        "lark" => FromLark(data),
        "llguidance" or "guidance" => FromLarkOrGrammarList(data),
        _ => throw new LLGuidanceException($"unknown constraint type: {tag}"),
    };

    /// <summary>serde Deserialize.</summary>
    public static TopLevelGrammar FromJson(JsonNode? node)
    {
        if (node is not JsonObject obj) throw new LLGuidanceException($"invalid type: {JsonUtil.SerdeTypeName(node)}, expected struct TopLevelGrammar");
        var r = new TopLevelGrammar();
        if (!obj.TryGetPropertyValue("grammars", out var gs)) throw new LLGuidanceException("missing field `grammars`");
        if (gs is not JsonArray arr) throw new LLGuidanceException($"invalid type: {JsonUtil.SerdeTypeName(gs)}, expected a sequence");
        foreach (var g in arr) r.Grammars.Add(GrammarWithLexer.FromJson(g));
        if (obj["max_tokens"] is { } mt) r.MaxTokens = (int)Math.Min(int.MaxValue, JsonUtil.AsU64(mt) ?? throw new LLGuidanceException("invalid type for max_tokens"));
        return r;
    }

    /// <summary>serde Serialize.</summary>
    public JsonObject ToJson()
    {
        var a = new JsonArray();
        foreach (var g in Grammars) a.Add(g.ToJson());
        return new JsonObject { ["grammars"] = a, ["max_tokens"] = MaxTokens is { } m ? JsonValue.Create(m) : null };
    }
}

/// <summary>Rust <c>enum GrammarInit { Serialized(TopLevelGrammar), Internal(Grammar, LexerSpec) }</c>.</summary>
public sealed class GrammarInit
{
    public TopLevelGrammar? Serialized { get; private init; }
    public (Grammar Grammar, LexerSpec LexerSpec)? Internal { get; private init; }

    public static GrammarInit FromSerialized(TopLevelGrammar g) => new() { Serialized = g };

    public static GrammarInit FromInternal(Grammar g, LexerSpec l) => new() { Internal = (g, l) };

    public GrammarInit Clone() => Serialized != null
        ? FromSerialized(Serialized.Clone())
        : FromInternal(Internal!.Value.Grammar.Clone(), Internal.Value.LexerSpec.Clone());
}

public enum SkipRepetition { Unbounded, Once }

/// <summary>The regex and repetition behavior of a compiled skip lexeme.</summary>
public sealed class SkipSpec(RegexAst regex, SkipRepetition repetition)
{
    /// <summary>Regex matched between grammar lexemes.</summary>
    public RegexAst Regex { get; } = regex;

    /// <summary>Whether the regex can be matched repeatedly at one grammar position.</summary>
    public SkipRepetition Repetition { get; } = repetition;

    public static SkipSpec Unbounded(RegexAst regex) => new(regex, SkipRepetition.Unbounded);

    public static SkipSpec Once(RegexAst regex) => new(regex, SkipRepetition.Once);
}

/// <summary>In lark syntax, this can be specified as JSON object after '%llguidance' declaration in the grammar.</summary>
public sealed class LLGuidanceOptions
{
    /// <summary>Let the model decide on tokenization of forced bytes (testing only).</summary>
    public bool NoForcing;

    /// <summary>Allow invalid utf8 byte sequences; any Unicode regex will cause an error.</summary>
    public bool AllowInvalidUtf8;

    /// <summary>Allow the %ignore lexeme at the start of the grammar.</summary>
    public bool AllowInitialSkip;

    public void Apply(LLGuidanceOptions other)
    {
        if (other.NoForcing) NoForcing = true;
        if (other.AllowInvalidUtf8) AllowInvalidUtf8 = true;
        if (other.AllowInitialSkip) AllowInitialSkip = true;
    }
}

public sealed class GrammarWithLexer
{
    /// <summary>The name of this grammar, can be used in GenGrammar nodes.</summary>
    public string? Name;

    /// <summary>The JSON schema that the grammar should generate.</summary>
    public JsonNode? JsonSchema;

    /// <summary>Whether <see cref="JsonSchema"/> is set (a JSON null schema is still "set" in Rust: Some(Value::Null)).</summary>
    public bool HasJsonSchema;

    /// <summary>The Lark grammar that the grammar should generate.</summary>
    public string? LarkGrammar;

    public GrammarWithLexer Clone() => new() { Name = Name, JsonSchema = JsonSchema?.DeepClone(), HasJsonSchema = HasJsonSchema, LarkGrammar = LarkGrammar };

    public static GrammarWithLexer FromLark(string larkGrammar) => new() { Name = "lark_grammar", LarkGrammar = larkGrammar };

    public static GrammarWithLexer FromJsonSchema(JsonNode? jsonSchema) => new() { Name = "json_schema", JsonSchema = jsonSchema, HasJsonSchema = true };

    public static GrammarWithLexer FromRegex(string rx)
    {
        var lrx = RegexRewrite.RegexToLark(rx, "");
        var r = FromLark($"start: /{lrx}/");
        r.Name = "regex";
        return r;
    }

    public static GrammarWithLexer FromJson(JsonNode? node)
    {
        if (node is not JsonObject obj) throw new LLGuidanceException($"invalid type: {JsonUtil.SerdeTypeName(node)}, expected struct GrammarWithLexer");
        var r = new GrammarWithLexer();
        if (obj["name"] is { } n) r.Name = JsonUtil.AsStr(n) ?? throw new LLGuidanceException($"invalid type: {JsonUtil.SerdeTypeName(n)}, expected a string");
        // Port note: serde maps a JSON null to None for Option<Value>.
        if (obj.TryGetPropertyValue("json_schema", out var js) && js != null)
        {
            r.JsonSchema = js.DeepClone();
            r.HasJsonSchema = true;
        }
        if (obj["lark_grammar"] is { } lg) r.LarkGrammar = JsonUtil.AsStr(lg) ?? throw new LLGuidanceException($"invalid type: {JsonUtil.SerdeTypeName(lg)}, expected a string");
        return r;
    }

    public JsonObject ToJson() => new()
    {
        ["name"] = Name,
        ["json_schema"] = JsonSchema?.DeepClone(),
        ["lark_grammar"] = LarkGrammar,
    };

    public override string ToString() => $"GrammarWithLexer [{(LarkGrammar != null ? "lark" : "json")}]";
}

/// <summary>Optional fields allowed on any Node.</summary>
public sealed class NodeProps : IEquatable<NodeProps>
{
    public int? MaxTokens;
    public string? Name;
    public string? CaptureName;

    public bool Equals(NodeProps? o) => o is not null && MaxTokens == o.MaxTokens && Name == o.Name && CaptureName == o.CaptureName;
    public override bool Equals(object? obj) => Equals(obj as NodeProps);
    public override int GetHashCode() => HashCode.Combine(MaxTokens, Name, CaptureName);
}

public sealed class GenOptions
{
    /// <summary>Regular expression matching the body of generation.</summary>
    public RegexAst BodyRx = new RegexAst.EmptyString();

    /// <summary>The whole generation must match body_rx + stop_rx; whatever matched stop_rx is discarded. If stop_rx
    /// is empty, it's assumed to be EOS.</summary>
    public RegexAst StopRx = new RegexAst.EmptyString();

    /// <summary>When set, the string matching stop_rx will be output as a capture with the given name.</summary>
    public string? StopCaptureName;

    /// <summary>Lazy gen()s take the shortest match. Non-lazy take the longest. If not specified, the gen() is lazy if
    /// stop_rx is non-empty.</summary>
    public bool? Lazy;

    /// <summary>Treat stop_rx as suffix, i.e., do not hide it from the LLM (but do not include it in the capture).</summary>
    public bool? IsSuffix;

    /// <summary>Override sampling temperature.</summary>
    public float? Temperature;
}

/// <summary>Rust <c>enum GrammarId { Name(String) }</c>.</summary>
public readonly record struct GrammarId(string Name)
{
    public override string ToString() => $"@{Name}";

    public string DebugString() => $"Name({RustFmt.DebugStr(Name)})";
}

public sealed record GenGrammarOptions(GrammarId Grammar, float? Temperature);

public sealed class RegexExt
{
    /// <summary>The lexeme should accept any (possibly empty) contiguous sequence of these chunks.</summary>
    public List<string>? SubstringChunks;
    /// <summary>Similar to substring_chunks: s.split(/\s+/)</summary>
    public string? SubstringWords;
    /// <summary>Similar to substring_chunks: s.split('')</summary>
    public string? SubstringChars;
}

public enum StopReason
{
    /// <summary>Parser has not emitted stop() yet.</summary>
    NotStopped,
    /// <summary>max_tokens limit on the total number of tokens has been reached.</summary>
    MaxTokensTotal,
    /// <summary>max_tokens limit on the number of tokens in the top-level parser has been reached. (no longer used)</summary>
    MaxTokensParser,
    /// <summary>Top-level parser indicates that no more bytes can be added.</summary>
    NoExtension,
    /// <summary>Top-level parser indicates that no more bytes can be added, however it was recognized late.</summary>
    NoExtensionBias,
    /// <summary>Top-level parser allowed EOS (as it was in an accepting state), and EOS was generated.</summary>
    EndOfSentence,
    /// <summary>Something went wrong with creating a nested parser.</summary>
    InternalError,
    /// <summary>The lexer is too complex.</summary>
    LexerTooComplex,
    /// <summary>The parser is too complex.</summary>
    ParserTooComplex,
    /// <summary>The matcher observed a cancellation request.</summary>
    Cancelled,
}

public static class StopReasonExt
{
    /// <summary>Display (the serde name, which is the variant name).</summary>
    public static string Display(this StopReason r) => r.ToString();

    public static bool IsOk(this StopReason r) =>
        r is StopReason.NotStopped or StopReason.EndOfSentence or StopReason.NoExtension or StopReason.NoExtensionBias;
}

public sealed class ParserLimits
{
    /// <summary>Maximum "branching factor" of the grammar (default 2000).</summary>
    public int MaxItemsInRow = 2000;

    /// <summary>"Fuel" to build initial lexer regex AST nodes (default 1_000_000; ~50k/ms).</summary>
    public ulong InitialLexerFuel = 1_000_000;

    /// <summary>Maximum lexer fuel for computation of the whole token mask (default 200_000; ~14k/ms).</summary>
    public ulong StepLexerFuel = 200_000;

    /// <summary>Number of Earley items created for the whole token mask (default 50_000; ~20k/ms).</summary>
    public int StepMaxItems = 50_000;

    /// <summary>Maximum number of lexer states (default 250_000).</summary>
    public int MaxLexerStates = 250_000;

    /// <summary>Maximum size of the grammar (symbols in productions) (default 500_000).</summary>
    public int MaxGrammarSize = 500_000;

    /// <summary>Run extremely large regexes against the whole trie while constructing the lexer (default true).</summary>
    public bool PrecomputeLargeLexemes = true;

    /// <summary>Include parser state (including tokens so far) and grammar in errors (default true).</summary>
    public bool VerboseErrors = true;

    public ParserLimits Clone() => (ParserLimits)MemberwiseClone();
}

public enum ValidationResultKind { Valid, Warnings, Error }

public sealed class ValidationResult
{
    public ValidationResultKind Kind { get; private init; }
    public List<string> Warnings { get; private init; } = [];
    public string Error { get; private init; } = "";

    public static readonly ValidationResult Valid = new() { Kind = ValidationResultKind.Valid };

    public static ValidationResult FromError(string e) => new() { Kind = ValidationResultKind.Error, Error = e };

    public static ValidationResult FromWarning(List<string> w) =>
        w.Count == 0 ? Valid : new ValidationResult { Kind = ValidationResultKind.Warnings, Warnings = w };

    public (bool IsError, List<string> Messages) IntoTuple() => Kind switch
    {
        ValidationResultKind.Valid => (false, []),
        ValidationResultKind.Warnings => (false, Warnings),
        _ => (true, [Error]),
    };

    public string? IntoError() => Kind == ValidationResultKind.Error ? Error : null;

    public string Render(bool withWarnings) => Kind switch
    {
        ValidationResultKind.Valid => "",
        ValidationResultKind.Warnings => withWarnings ? string.Join("\n", Warnings.Select(w => $"WARNING: {w}")) : "",
        _ => $"ERROR: {Error}",
    };
}
