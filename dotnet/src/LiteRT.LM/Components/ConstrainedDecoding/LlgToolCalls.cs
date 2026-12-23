// Port of runtime/components/constrained_decoding/: llg_tool_call_utils.{h,cc}, llg_fc_tool_calls.{h,cc},
// llg_python_tool_calls.{h,cc} and llguidance_schema_utils.{h,cc}: Lark grammars for the tool calls of a model.
//
// Port notes:
// - nlohmann::ordered_json is System.Text.Json.Nodes (JsonObject keeps the insertion order); `contains` on a value that
//   isn't an object is false, as upstream.
// - absl::StatusOr errors are LiteRtLmException(InvalidArgument) with upstream's messages.
// - SanitizeLarkRuleName and LarkStringLiteral work on the UTF-8 bytes of the name, like upstream's std::string loops.
using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using LiteRT.LM.Components.ToolUse;

namespace LiteRT.LM.Components.ConstrainedDecoding;

/// <summary>Supported function call formats (FuncallFormat).</summary>
public enum FuncallFormat
{
    /// <summary>Simplified JSON-based FC format.</summary>
    Fc,
    Python,
}

/// <summary>Supported constraint modes (LlgConstraintMode).</summary>
public enum LlgConstraintMode
{
    /// <summary>Optional text + optional function calls ("auto").</summary>
    TextAndOrFunctionCalls,
    /// <summary>Only function calls are allowed (no text). Like FST's FUNCTION_CALL_ONLY mode, the turn may also end
    /// without a call.</summary>
    FunctionCallsOnly,
    /// <summary>Only text is allowed (no function calls, "none").</summary>
    TextOnly,
    /// <summary>Like FunctionCallsOnly, but at least one function call is required ("required").</summary>
    FunctionCallsRequired,
}

/// <summary>LlgConstraintsOptions: options for formatting constraints.</summary>
public sealed class LlgConstraintsOptions
{
    public FuncallFormat FuncallFormat { get; set; }
    public LlgConstraintMode ConstraintMode { get; set; }
    public string CodeFenceStart { get; set; } = "";
    public string CodeFenceEnd { get; set; } = "";
    public string OpenQuote { get; set; } = "";
    public string CloseQuote { get; set; } = "";
    public string FunctionResponseStart { get; set; } = "";

    /// <summary>If both are set, the start and end of a channel, e.g. "&lt;|channel&gt;" and "&lt;channel|&gt;" for the
    /// thought channel. Both must be special tokens. In TextOnly, the model may open channels at the start of its turn
    /// and must still give a visible answer after them. In TextAndOrFunctionCalls with the FC format, balanced channel
    /// blocks and standalone closing channel tokens may also appear interleaved with text before any tool calls.</summary>
    public string ChannelStart { get; set; } = "";
    public string ChannelEnd { get; set; } = "";

    /// <summary>If non-empty, tool calls can only use these functions, which must be in the provided tools. Applies to
    /// every mode that allows tool calls; TextOnly ignores it.</summary>
    public List<string> AllowedFunctionNames { get; set; } = [];
}

/// <summary>ToolFormatConfig.</summary>
public sealed class ToolFormatConfig
{
    /// <summary>The value rule of a property: (schema, is_req, rule_prefix, tool_blocks) -> rule.</summary>
    public delegate string GenerateValueRuleFn(JsonNode? propSchema, bool isReq, string rulePrefix, List<string> toolBlocks);

    public string PairSeparator { get; init; } = "";
    public string RuleSuffix { get; init; } = "";
    public string StartWrap { get; init; } = "";
    public string EndWrap { get; init; } = "";
    public required GenerateValueRuleFn GenerateValueRule { get; init; }

    /// <summary>Optional formatter for property names: the Lark expression matching the property key (parenthesized if
    /// it is an alternation); throws if the key is invalid. Defaults to LarkStringLiteral.</summary>
    public Func<string, string>? FormatKey { get; init; }

    /// <summary>If true, the properties must be in alphabetical order, ignoring case, like Jinja's dictsort sorts them,
    /// whether they're required or optional (Gemma 4 and FunctionGemma write the arguments of a tool call in this
    /// order); each optional property can be left out. If false, the required properties come first, in the order of
    /// "required", followed by the optional ones in any order.</summary>
    public bool AlphabeticalProperties { get; init; }
}

/// <summary>nlohmann::ordered_json accessors over System.Text.Json nodes.</summary>
internal static class Nj
{
    public static bool Contains(JsonNode? node, string key) => node is JsonObject o && o.ContainsKey(key);
    public static JsonNode? Get(JsonNode? node, string key) => node is JsonObject o ? o[key] : null;
    public static bool IsString(JsonNode? n) => n is JsonValue v && v.GetValueKind() == System.Text.Json.JsonValueKind.String;
    public static bool IsBool(JsonNode? n) =>
        n is JsonValue v && v.GetValueKind() is System.Text.Json.JsonValueKind.True or System.Text.Json.JsonValueKind.False;
    public static bool IsNumber(JsonNode? n) => n is JsonValue v && v.GetValueKind() == System.Text.Json.JsonValueKind.Number;
    public static string Str(JsonNode? n) => n!.GetValue<string>();
    public static bool Bool(JsonNode? n) => n!.GetValue<bool>();

    /// <summary>nlohmann's dump() of a number or boolean.</summary>
    public static string Dump(JsonNode? n) => IsBool(n) ? (Bool(n) ? "true" : "false") : PythonToolFormat.DumpNumber((JsonValue)n!);
}

/// <summary>Port of llg_tool_call_utils.cc.</summary>
public static class LlgToolCallUtils
{
    private static bool IsAsciiLower(byte c) => c is >= (byte)'a' and <= (byte)'z';
    private static bool IsAsciiUpper(byte c) => c is >= (byte)'A' and <= (byte)'Z';
    private static bool IsAsciiDigit(byte c) => c is >= (byte)'0' and <= (byte)'9';

    /// <summary>SanitizeLarkRuleName: a valid, collision-free Lark rule identifier matching [a-z][_a-z0-9\-]*.
    /// [a-z0-9_] stay, [A-Z] become "-u" + the lowercase letter, any other byte (including '-') "-x" + 2 lowercase hex
    /// digits, and a name that is empty or doesn't start with [a-z] is prefixed with "r--".</summary>
    public static string SanitizeLarkRuleName(string name)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(name);
        var sanitized = new StringBuilder(bytes.Length);
        foreach (byte c in bytes)
        {
            if (IsAsciiLower(c) || IsAsciiDigit(c) || c == '_') sanitized.Append((char)c);
            else if (IsAsciiUpper(c)) sanitized.Append("-u").Append((char)(c | 0x20));
            else sanitized.Append("-x").Append(c.ToString("x2", CultureInfo.InvariantCulture));
        }
        if (bytes.Length == 0 || !IsAsciiLower(bytes[0])) return "r--" + sanitized;
        return sanitized.ToString();
    }

    /// <summary>LarkStringLiteral: a Lark string literal, with its quotes, that matches exactly <paramref name="text"/>.
    /// Tool names, property names and enum values must only get into a grammar through this function (or, for rule
    /// names, SanitizeLarkRuleName).</summary>
    public static string LarkStringLiteral(string text)
    {
        var literal = new StringBuilder(text.Length + 2);
        literal.Append('"');
        foreach (char c in text)
        {
            switch (c)
            {
                case '"': literal.Append("\\\""); break;
                case '\\': literal.Append("\\\\"); break;
                case '\n': literal.Append("\\n"); break;
                case '\r': literal.Append("\\r"); break;
                case '\t': literal.Append("\\t"); break;
                default:
                    // LLGuidance reads string literals like JSON strings, which can't hold control characters as they
                    // are. It doesn't allow DEL either.
                    if (c < 0x20 || c == 0x7F) literal.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    else literal.Append(c);
                    break;
            }
        }
        literal.Append('"');
        return literal.ToString();
    }

    /// <summary>ExtractSchemaProperties.</summary>
    private static void ExtractSchemaProperties(JsonNode? schema, string sanitizedPrefix, ToolFormatConfig config, List<string> toolBlocks,
        List<string> requiredProps, List<string> optionalProps)
    {
        bool hasProperties = Nj.Get(schema, "properties") is JsonObject;
        var requiredSet = new HashSet<string>(StringComparer.Ordinal);
        if (Nj.Get(schema, "required") is JsonArray required)
        {
            foreach (var req in required)
            {
                if (!Nj.IsString(req)) continue;
                string reqStr = Nj.Str(req);
                if (hasProperties && Nj.Contains(Nj.Get(schema, "properties"), reqStr) && requiredSet.Add(reqStr)) requiredProps.Add(reqStr);
            }
        }
        if (!hasProperties) return;
        foreach (var (propName, propSchema) in (JsonObject)Nj.Get(schema, "properties")!)
        {
            string keyExpr = config.FormatKey is { } formatKey ? formatKey(propName) : LarkStringLiteral(propName);
            bool isReq = requiredSet.Contains(propName);
            string sanitizedProp = SanitizeLarkRuleName(propName);
            // Hyphenated `-req-`/`-opt-` separators prevent `(tool, prop)` boundary collisions.
            string ruleName = $"{sanitizedPrefix}-{(isReq ? "req" : "opt")}-{sanitizedProp}";
            string valueRule = config.GenerateValueRule(propSchema, isReq, ruleName, toolBlocks);
            string pairRule = $"{keyExpr} {LarkStringLiteral(config.PairSeparator)} {valueRule}";
            if (!isReq) optionalProps.Add(propName);
            toolBlocks.Add($"{ruleName}: {pairRule}");
        }
    }

    /// <summary>ExtractToolProperties.</summary>
    public static void ExtractToolProperties(JsonNode? tool, string toolName, ToolFormatConfig config, List<string> toolBlocks,
        List<string> requiredProps, List<string> optionalProps)
    {
        if (Nj.Get(tool, "parameters") is not JsonObject parameters) return;
        ExtractSchemaProperties(parameters, SanitizeLarkRuleName(toolName), config, toolBlocks, requiredProps, optionalProps);
    }

    /// <summary>AppendRequiredProperties.</summary>
    public static void AppendRequiredProperties(List<string> requiredProps, string sanitizedPrefix, List<string> sequence)
    {
        foreach (string req in requiredProps)
        {
            if (sequence.Count > 0) sequence.Add("\",\"");
            sequence.Add($"{sanitizedPrefix}-req-{SanitizeLarkRuleName(req)}");
        }
    }

    /// <summary>AppendOptionalProperties.</summary>
    public static void AppendOptionalProperties(List<string> optionalProps, string sanitizedPrefix, List<string> toolBlocks, List<string> sequence)
    {
        if (optionalProps.Count == 0) return;
        string optRuleName = sanitizedPrefix + "-optional";
        var optPairs = new List<string>();
        var optPairsWithComma = new List<string>();
        foreach (string opt in optionalProps)
        {
            string sanitizedOpt = SanitizeLarkRuleName(opt);
            optPairs.Add($"{sanitizedPrefix}-opt-{sanitizedOpt}");
            optPairsWithComma.Add($"\",\" {sanitizedPrefix}-opt-{sanitizedOpt} {optRuleName}");
        }
        string allOpts = string.Join(" | ", optPairs);
        string allOptsWithComma = string.Join(" | ", optPairsWithComma);
        if (sequence.Count > 0)
        {
            sequence.Add(optRuleName);
            toolBlocks.Add($"{optRuleName}: {allOptsWithComma} | \"\"");
        }
        else
        {
            sequence.Add(optRuleName);
            toolBlocks.Add($"{optRuleName}: \"\" | ({allOpts}) (\",\" ({allOpts}))*");
        }
    }

    private sealed record Property(string SortKey, string Name, string Rule, bool IsRequired);

    /// <summary>GetAlphabeticalPropertiesBody: the properties in alphabetical order, ignoring case, separated by commas;
    /// each required property must be there, and each optional one may be left out.</summary>
    private static string GetAlphabeticalPropertiesBody(List<string> requiredProps, List<string> optionalProps, string sanitizedPrefix)
    {
        var properties = new List<Property>();
        var names = new HashSet<string>(StringComparer.Ordinal);
        void Add(string name, bool isRequired)
        {
            if (!names.Add(name)) return;
            properties.Add(new Property(AsciiStrToLower(name), name,
                $"{sanitizedPrefix}-{(isRequired ? "req" : "opt")}-{SanitizeLarkRuleName(name)}", isRequired));
        }
        foreach (string name in requiredProps) Add(name, true);
        foreach (string name in optionalProps) Add(name, false);
        // Jinja's dictsort compares the names in lowercase. Names that are the same in lowercase are compared as they
        // are, so the order is always the same. std::string compares bytes: ordinal UTF-8 order.
        properties.Sort((a, b) =>
        {
            int c = CompareUtf8(a.SortKey, b.SortKey);
            return c != 0 ? c : CompareUtf8(a.Name, b.Name);
        });
        if (properties.Count == 0) return "\"\"";
        int firstRequired = properties.FindIndex(p => p.IsRequired);
        if (firstRequired < 0)
        {
            // Any of the properties can come first, and it has no comma before it.
            var alternatives = new List<string>(properties.Count);
            for (int i = 0; i < properties.Count; i++)
            {
                var sequence = new List<string> { properties[i].Rule };
                for (int j = i + 1; j < properties.Count; j++) sequence.Add($"(\",\" {properties[j].Rule})?");
                alternatives.Add(string.Join(" ", sequence));
            }
            return $"({string.Join(" | ", alternatives)})?";
        }
        // The first required property is always there, so the optional properties before it are followed by a comma,
        // and the properties after it are preceded by one.
        var seq = new List<string>(properties.Count);
        for (int i = 0; i < properties.Count; i++)
        {
            var p = properties[i];
            if (i < firstRequired) seq.Add($"({p.Rule} \",\")?");
            else if (i == firstRequired) seq.Add(p.Rule);
            else if (p.IsRequired) seq.Add($"\",\" {p.Rule}");
            else seq.Add($"(\",\" {p.Rule})?");
        }
        return string.Join(" ", seq);
    }

    private static string AsciiStrToLower(string s)
    {
        var chars = s.ToCharArray();
        for (int i = 0; i < chars.Length; i++)
            if (chars[i] is >= 'A' and <= 'Z') chars[i] = (char)(chars[i] | 0x20);
        return new string(chars);
    }

    /// <summary>std::string's operator&lt;: byte-wise (UTF-8) comparison.</summary>
    private static int CompareUtf8(string a, string b) => Encoding.UTF8.GetBytes(a).AsSpan().SequenceCompareTo(Encoding.UTF8.GetBytes(b));

    /// <summary>AppendSchemaObjectRules.</summary>
    public static string AppendSchemaObjectRules(JsonNode? schema, string sanitizedPrefix, ToolFormatConfig config, List<string> toolBlocks)
    {
        string objectRule = sanitizedPrefix + config.RuleSuffix;
        var requiredProps = new List<string>();
        var optionalProps = new List<string>();
        ExtractSchemaProperties(schema, sanitizedPrefix, config, toolBlocks, requiredProps, optionalProps);
        string body;
        if (config.AlphabeticalProperties) body = GetAlphabeticalPropertiesBody(requiredProps, optionalProps, sanitizedPrefix);
        else
        {
            var sequence = new List<string>();
            AppendRequiredProperties(requiredProps, sanitizedPrefix, sequence);
            AppendOptionalProperties(optionalProps, sanitizedPrefix, toolBlocks, sequence);
            body = sequence.Count == 0 ? "\"\"" : string.Join(" ", sequence);
        }
        if (config.StartWrap.Length == 0 && config.EndWrap.Length == 0) toolBlocks.Add($"{objectRule}: {body}");
        else toolBlocks.Add($"{objectRule}: {LarkStringLiteral(config.StartWrap)} {body} {LarkStringLiteral(config.EndWrap)}");
        return objectRule;
    }

    /// <summary>AppendRulesForType: the rule for the values of <paramref name="type"/> in <paramref name="schema"/>.</summary>
    private static string AppendRulesForType(string type, JsonNode? schema, string rulePrefix, ToolFormatConfig config, string mapKey,
        string fallbackRule, List<string> toolBlocks)
    {
        if (type == "array" && Nj.Get(schema, "items") is JsonObject items)
        {
            string itemRule = config.GenerateValueRule(items, true, rulePrefix + "-items", toolBlocks);
            string arrRule = rulePrefix + "-arr";
            toolBlocks.Add($"{arrRule}: \"[\" [{itemRule} (\",\" {itemRule})*] \"]\"");
            return arrRule;
        }
        if (type == "object")
        {
            if (Nj.Get(schema, "properties") is JsonObject) return AppendSchemaObjectRules(schema, rulePrefix, config, toolBlocks);
            if (Nj.Contains(schema, "additionalProperties"))
            {
                var addProps = Nj.Get(schema, "additionalProperties");
                if (addProps is JsonObject)
                {
                    string valRule = config.GenerateValueRule(addProps, true, rulePrefix + "-addprop", toolBlocks);
                    string mapRule = rulePrefix + "-map";
                    toolBlocks.Add($"{mapRule}: \"{{\" [{mapKey} \":\" {valRule} (\",\" {mapKey} \":\" {valRule})*] \"}}\"");
                    return mapRule;
                }
                if (Nj.IsBool(addProps) && !Nj.Bool(addProps))
                {
                    string emptyRule = rulePrefix + "-object";
                    toolBlocks.Add($"{emptyRule}: \"{{\" \"\" \"}}\"");
                    return emptyRule;
                }
            }
        }
        return GetRuleForType(type, fallbackRule);
    }

    /// <summary>AppendTypeOrUnionRules: the rule for the values of <paramref name="schema"/>'s unions
    /// (one_of / oneOf / any_of / anyOf) or type. Without a union or type, the schema is an object if it has properties
    /// or additionalProperties, an array if it has items, and else the rule is "".</summary>
    public static string AppendTypeOrUnionRules(JsonNode? schema, string rulePrefix, ToolFormatConfig config, string mapKey, string fallbackRule,
        List<string> toolBlocks)
    {
        foreach (string key in (ReadOnlySpan<string>)["one_of", "oneOf", "any_of", "anyOf"])
        {
            if (Nj.Get(schema, key) is not JsonArray alternatives) continue;
            var subRules = new List<string>(alternatives.Count);
            int altIdx = 0;
            foreach (var subSchema in alternatives)
                subRules.Add(config.GenerateValueRule(subSchema, true, $"{rulePrefix}-alt{altIdx++}", toolBlocks));
            if (subRules.Count > 0) return $"({string.Join(" | ", subRules)})";
        }
        if (!Nj.Contains(schema, "type"))
        {
            if (Nj.Contains(schema, "properties") || Nj.Contains(schema, "additionalProperties"))
                return AppendRulesForType("object", schema, rulePrefix, config, mapKey, fallbackRule, toolBlocks);
            if (Nj.Contains(schema, "items")) return AppendRulesForType("array", schema, rulePrefix, config, mapKey, fallbackRule, toolBlocks);
            return "";
        }
        var typeNode = Nj.Get(schema, "type");
        if (Nj.IsString(typeNode)) return AppendRulesForType(Nj.Str(typeNode), schema, rulePrefix, config, mapKey, fallbackRule, toolBlocks);
        var types = new List<string>();
        if (typeNode is JsonArray typeArray)
        {
            foreach (var t in typeArray)
                if (Nj.IsString(t)) types.Add(AppendRulesForType(Nj.Str(t), schema, rulePrefix, config, mapKey, fallbackRule, toolBlocks));
        }
        if (types.Count == 0) return "";
        return $"({string.Join(" | ", types)})";
    }

    /// <summary>AppendToolRules.</summary>
    public static void AppendToolRules(JsonNode? tool, string toolName, ToolFormatConfig config, List<string> toolBlocks) =>
        AppendSchemaObjectRules(Nj.Contains(tool, "parameters") ? Nj.Get(tool, "parameters") : new JsonObject(), SanitizeLarkRuleName(toolName),
            config, toolBlocks);

    /// <summary>EscapeForLarkRegex: <paramref name="text"/> escaped so that a Lark regex (/.../) matches it literally.</summary>
    public static string EscapeForLarkRegex(string text)
    {
        var escaped = new StringBuilder(text.Length);
        foreach (char c in text)
        {
            switch (c)
            {
                case '\n': escaped.Append("\\n"); break;
                case '\r': escaped.Append("\\r"); break;
                case '\t': escaped.Append("\\t"); break;
                // The regex_syntax meta characters, as escaped by regex_syntax::escape, and the `/` that ends a Lark regex.
                case '\\' or '/' or '.' or '^' or '$' or '|' or '?' or '*' or '+' or '(' or ')' or '[' or ']' or '{' or '}' or '#' or '&' or '-' or '~':
                    escaped.Append('\\').Append(c);
                    break;
                default: escaped.Append(c); break;
            }
        }
        return escaped.ToString();
    }

    /// <summary>IsNamedLarkSpecialToken: whether <paramref name="token"/> is a named LLGuidance Lark special token
    /// (&lt;[^&lt;&gt;\s]+&gt;, excluding LLGuidance's &lt;[...]&gt; token-range / wildcard syntax).</summary>
    public static bool IsNamedLarkSpecialToken(string token)
    {
        if (token.Length < 3 || token[0] != '<' || token[^1] != '>') return false;
        if (token.StartsWith("<[", StringComparison.Ordinal) && token.EndsWith("]>", StringComparison.Ordinal)) return false;
        foreach (char c in token.AsSpan(1, token.Length - 2))
            if (c is '<' or '>' or ' ' or '\t' or '\n' or '\v' or '\f' or '\r') return false;
        return true;
    }

    /// <summary>GetStartRule: the start rule, which matches <paramref name="body"/>. If the options have channel tokens,
    /// the model may also open channels (e.g. the thought channel) before the body.</summary>
    public static string GetStartRule(LlgConstraintsOptions options, string body)
    {
        if (options.ChannelStart.Length == 0 || options.ChannelEnd.Length == 0) return $"start: {body}\n";
        if (!IsNamedLarkSpecialToken(options.ChannelStart) || !IsNamedLarkSpecialToken(options.ChannelEnd))
            throw LiteRtLmException.InvalidArgument("channel_start and channel_end must be named Lark special tokens.");
        // The channel tokens are special tokens, so text can't match them. Only this rule can, and only before the body.
        // Gemma 4 sometimes thinks in more than one block, so any number of channels is allowed.
        return $"start: channel_block* {body}\nchannel_block: {options.ChannelStart} CHANNEL_TEXT? {options.ChannelEnd}\nCHANNEL_TEXT: /(.|\\n)+/\n";
    }

    /// <summary>GetTextOnlyBlock: the grammar for text-only answers ("none"). The answer can't contain the code fence,
    /// and it needs a character that isn't whitespace, even after a channel.</summary>
    public static string GetTextOnlyBlock(LlgConstraintsOptions options)
    {
        string startRule = GetStartRule(options, "SAFE_TEXT");
        // The answer can't contain the code fence, so the model can't write a tool call as text. It needs a character
        // that isn't whitespace, so the model can't end the turn without a visible answer; only two whitespace
        // characters can come before it, so the model can't keep writing whitespace instead of answering.
        return $"\nFORBIDDEN_CALL : /(.|\\n)*{EscapeForLarkRegex(options.CodeFenceStart)}(.|\\n)*/\nSAFE_TEXT : /\\s{{0,2}}\\S(.|\\n)*/ & ~FORBIDDEN_CALL\n" +
            startRule;
    }

    /// <summary>GetRuleForType. "integer" and "number" map to distinct rules: NUMBER permits a fraction and an exponent.
    /// Both the FC and the Python grammar define INTEGER.</summary>
    public static string GetRuleForType(string type, string fallbackRule) => type switch
    {
        "string" => "string",
        "integer" => "INTEGER",
        "number" => "NUMBER",
        "boolean" => "BOOLEAN",
        "array" => "array",
        "object" => "object",
        "null" => "NULL",
        _ => fallbackRule,
    };
}

/// <summary>Port of llg_fc_tool_calls.cc: the Lark grammar of FC tool calls (Gemma 4, FunctionGemma).</summary>
public static class LlgFcToolCalls
{
    private static bool IsAsciiAlpha(char c) => c is >= 'a' and <= 'z' or >= 'A' and <= 'Z';
    private static bool IsAsciiAlnum(char c) => IsAsciiAlpha(c) || c is >= '0' and <= '9';

    /// <summary>IsValidFcIdentifier: matches ID in AntlrFcLexer.g4 ([a-zA-Z_][a-zA-Z0-9_.-]*), so unquoted tool and
    /// property names cannot break out of the downstream FC parser or code fences.</summary>
    internal static bool IsValidFcIdentifier(string name)
    {
        if (name.Length == 0 || (!IsAsciiAlpha(name[0]) && name[0] != '_')) return false;
        foreach (char c in name.AsSpan(1))
            if (!IsAsciiAlnum(c) && c != '_' && c != '.' && c != '-') return false;
        return true;
    }

    private static string FormatFcIdentifierKey(string key) =>
        IsValidFcIdentifier(key) ? LlgToolCallUtils.LarkStringLiteral(key)
            : throw LiteRtLmException.InvalidArgument($"Invalid property name: {LlgToolCallUtils.LarkStringLiteral(key)}");

    /// <summary>ValidateFcEnumString: rejects FC enum values containing any FC string or code-fence delimiter, since FC
    /// string literals have no escape syntax for embedded delimiters.</summary>
    private static void ValidateFcEnumString(string text, LlgConstraintsOptions options)
    {
        foreach (string delimiter in (ReadOnlySpan<string>)["<escape>", "<|\"|>", options.OpenQuote, options.CloseQuote, options.CodeFenceStart,
            options.CodeFenceEnd])
        {
            if (delimiter.Length > 0 && text.Contains(delimiter, StringComparison.Ordinal))
                throw LiteRtLmException.InvalidArgument($"FC enum string cannot contain delimiter: {LlgToolCallUtils.LarkStringLiteral(text)}");
        }
    }

    /// <summary>GetFcConfig: nested objects use this config too, so their properties are in alphabetical order like
    /// the tool's arguments.</summary>
    private static ToolFormatConfig GetFcConfig(LlgConstraintsOptions options) => new()
    {
        PairSeparator = ":",
        RuleSuffix = "-object",
        StartWrap = "{",
        EndWrap = "}",
        GenerateValueRule = (propSchema, isReq, rulePrefix, toolBlocks) => GenerateFcValueRule(propSchema, isReq, rulePrefix, options, toolBlocks),
        FormatKey = FormatFcIdentifierKey,
        AlphabeticalProperties = true,
    };

    private static string GenerateFcValueRule(JsonNode? propSchema, bool isReq, string rulePrefix, LlgConstraintsOptions options,
        List<string> toolBlocks)
    {
        _ = isReq;
        string rule = "";
        if (Nj.Get(propSchema, "enum") is JsonArray enumValues)
        {
            var enumVals = new List<string>();
            foreach (var val in enumValues)
            {
                if (Nj.IsString(val))
                {
                    string text = Nj.Str(val);
                    ValidateFcEnumString(text, options);
                    enumVals.Add($"fc_esc_open {LlgToolCallUtils.LarkStringLiteral(text)} fc_esc_close");
                }
                else if (Nj.IsNumber(val) || Nj.IsBool(val)) enumVals.Add(LlgToolCallUtils.LarkStringLiteral(Nj.Dump(val)));
            }
            if (enumVals.Count > 0) rule = $"({string.Join(" | ", enumVals)})";
        }
        if (rule.Length == 0)
            rule = LlgToolCallUtils.AppendTypeOrUnionRules(propSchema, rulePrefix, GetFcConfig(options), "IDENTIFIER", "json_value", toolBlocks);
        if (rule.Length == 0) rule = "json_value";
        if (Nj.Get(propSchema, "nullable") is var nullable && Nj.IsBool(nullable) && Nj.Bool(nullable) && rule != "json_value" && rule != "NULL")
            return $"({rule} | NULL)";
        return rule;
    }

    private static string GetFcGrammar(LlgConstraintsOptions options) => $$"""

        fc_esc_open: {{options.OpenQuote}}
        fc_esc_close: {{options.CloseQuote}}

        json_value: string | NUMBER | BOOLEAN | NULL | object | array

        string: fc_esc_open /(.|\n)*/ fc_esc_close
        array: "[" [json_value ("," json_value)*] "]"
        object: "{" [pair ("," pair)*] "}"
        pair: IDENTIFIER ":" json_value
        IDENTIFIER: /[a-zA-Z_][a-zA-Z0-9_]*/

        // Primitives (Standard JSON)
        // INTEGER is NUMBER without the fraction and exponent groups. Parameters
        // declared as "type": "integer" bind to it so the model cannot emit 1000.0
        // or 1e3 where an integer is required.
        INTEGER: /-?(?:0|[1-9]\d*)/
        NUMBER: /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/
        BOOLEAN: "true" | "false"
        NULL: "null"
        """;

    private static string GetFcFunctionBlock(List<string> toolCallCases, LlgConstraintsOptions options) =>
        $"(fc_start ({string.Join(" | ", toolCallCases)}) fc_end)+ fc_resp\nfc_start: {options.CodeFenceStart}\nfc_end: {options.CodeFenceEnd}\n" +
        $"fc_resp: {options.FunctionResponseStart}\n";

    /// <summary>GetFcTextAndChannelStartRule: the start rule and text / channel rules for TextAndOrFunctionCalls. With
    /// channel tokens (special tokens, which TEXT_CONTENT can't match), balanced channel blocks and standalone closing
    /// channel tokens may be interleaved with the text, while any opened channel must close before a tool call or the
    /// end of the turn.</summary>
    private static string GetFcTextAndChannelStartRule(LlgConstraintsOptions options, string suffix)
    {
        string suffixWithSpace = suffix.Length == 0 ? "" : " " + suffix;
        if (options.ChannelStart.Length == 0 || options.ChannelEnd.Length == 0)
            return $"start: TEXT_CONTENT?{suffixWithSpace}\nTEXT_CONTENT: /(.|\\n)+/\n";
        if (!LlgToolCallUtils.IsNamedLarkSpecialToken(options.ChannelStart) || !LlgToolCallUtils.IsNamedLarkSpecialToken(options.ChannelEnd))
            throw LiteRtLmException.InvalidArgument("channel_start and channel_end must be named Lark special tokens.");
        // When start and end markers are identical, allowing a standalone closing marker would also permit an unclosed
        // channel before a tool call or end of turn, so only balanced blocks are allowed.
        string channelSegmentRule = options.ChannelStart == options.ChannelEnd ? "channel_block" : "channel_block | " + options.ChannelEnd;
        return $"start: text_with_channels{suffixWithSpace}\ntext_with_channels: TEXT_CONTENT? (channel_segment TEXT_CONTENT?)*\n" +
            $"channel_segment: {channelSegmentRule}\nchannel_block: {options.ChannelStart} TEXT_CONTENT? {options.ChannelEnd}\n" +
            "TEXT_CONTENT: /(.|\\n)+/\n";
    }

    /// <summary>CreateLarkGrammarForFcToolCalls.</summary>
    public static string CreateLarkGrammarForFcToolCalls(JsonNode? tools, LlgConstraintsOptions options)
    {
        if (ToolUtils.GetToolsArray(tools) is not JsonArray toolsArray) throw LiteRtLmException.InvalidArgument("tools must be an array.");
        var toolNames = new List<string>();
        var toolBlocks = new List<string>();
        foreach (var tool in toolsArray)
        {
            if (!Nj.IsString(Nj.Get(tool, "name"))) continue;
            string toolName = Nj.Str(Nj.Get(tool, "name"));
            if (!IsValidFcIdentifier(toolName)) throw LiteRtLmException.InvalidArgument($"Invalid tool name: {LlgToolCallUtils.LarkStringLiteral(toolName)}");
            toolNames.Add(toolName);
            LlgToolCallUtils.AppendToolRules(tool, toolName, GetFcConfig(options), toolBlocks);
        }

        var toolCallCases = new List<string>();
        var names = options.AllowedFunctionNames.Count > 0 ? options.AllowedFunctionNames : toolNames;
        foreach (string name in names)
        {
            if (options.AllowedFunctionNames.Count > 0 && !toolNames.Contains(name))
                throw LiteRtLmException.InvalidArgument($"Allowed function '{name}' not found in provided tools.");
            toolCallCases.Add($"\"call:\" {LlgToolCallUtils.LarkStringLiteral(name)} {LlgToolCallUtils.SanitizeLarkRuleName(name)}-object");
        }

        string jsonGrammar = GetFcGrammar(options);
        string functionBlock = GetFcFunctionBlock(toolCallCases, options);
        string startRule;
        switch (options.ConstraintMode)
        {
            case LlgConstraintMode.TextOnly:
                return LlgToolCallUtils.GetTextOnlyBlock(options);
            case LlgConstraintMode.FunctionCallsOnly:
                if (toolCallCases.Count == 0) throw LiteRtLmException.InvalidArgument("No tools provided for FunctionCallsOnly mode.");
                // Like FST's FUNCTION_CALL_ONLY mode, the model may also end its turn without a call.
                startRule = $"\nstart: function_block_opt\nfunction_block_opt: function_block |\nfunction_block: {functionBlock}\n";
                break;
            case LlgConstraintMode.TextAndOrFunctionCalls:
                // Without tools, reuse the plain text rule of the branch with tools (TextOnly's lexemes keep LLGuidance
                // off its token slices, so each new mask would walk the whole vocabulary).
                if (toolCallCases.Count == 0) return GetFcTextAndChannelStartRule(options, "");
                startRule = GetFcTextAndChannelStartRule(options, "function_block_opt") +
                    $"function_block_opt: function_block |\nfunction_block: {functionBlock}\n";
                break;
            case LlgConstraintMode.FunctionCallsRequired:
                if (toolCallCases.Count == 0) throw LiteRtLmException.InvalidArgument("No tools provided for FunctionCallsRequired mode.");
                // Function call is required immediately (call-first, no text preamble).
                startRule = $"start: {functionBlock}\n";
                break;
            default:
                throw LiteRtLmException.InvalidArgument("Unknown constraint mode.");
        }
        return string.Join("\n", toolBlocks) + "\n" + jsonGrammar + "\n" + startRule;
    }
}

/// <summary>Port of llg_python_tool_calls.cc: the Lark grammar of Python tool calls (Gemma 3).</summary>
public static class LlgPythonToolCalls
{
    private static bool IsAsciiAlpha(char c) => c is >= 'a' and <= 'z' or >= 'A' and <= 'Z';

    /// <summary>IsValidPythonIdentifier: matches NAME in AntlrPythonLexer.g4 ([a-zA-Z_][a-zA-Z0-9_]*).</summary>
    internal static bool IsValidPythonIdentifier(string name)
    {
        if (name.Length == 0 || (!IsAsciiAlpha(name[0]) && name[0] != '_')) return false;
        foreach (char c in name.AsSpan(1))
            if (!IsAsciiAlpha(c) && c is not (>= '0' and <= '9') && c != '_') return false;
        return true;
    }

    private static string FormatPythonIdentifierKey(string key) =>
        IsValidPythonIdentifier(key) ? LlgToolCallUtils.LarkStringLiteral(key)
            : throw LiteRtLmException.InvalidArgument($"Invalid property name: {LlgToolCallUtils.LarkStringLiteral(key)}");

    /// <summary>FormatPythonStringLiteral: a Lark expression matching a safe Python string literal ("..." and / or
    /// '...'). python_parser.rs strips outer quotes without unescaping, so backslashes are rejected and each quote form
    /// is only emitted when the text does not contain that quote character; code fence delimiters are rejected too.</summary>
    private static string FormatPythonStringLiteral(string text, LlgConstraintsOptions options)
    {
        if (text.Contains('\\'))
            throw LiteRtLmException.InvalidArgument($"Python string literal cannot contain backslashes: {LlgToolCallUtils.LarkStringLiteral(text)}");
        foreach (string fence in (ReadOnlySpan<string>)[options.CodeFenceStart, options.CodeFenceEnd, "```tool_code\n", "\n```"])
        {
            if (fence.Length > 0 && text.Contains(fence, StringComparison.Ordinal))
                throw LiteRtLmException.InvalidArgument(
                    $"Python string literal cannot contain code fence delimiter: {LlgToolCallUtils.LarkStringLiteral(text)}");
        }
        bool allowDouble = !text.Contains('"');
        bool allowSingle = !text.Contains('\'');
        if (allowDouble && allowSingle)
            return $"({LlgToolCallUtils.LarkStringLiteral("\"" + text + "\"")} | {LlgToolCallUtils.LarkStringLiteral("'" + text + "'")})";
        if (allowDouble) return LlgToolCallUtils.LarkStringLiteral("\"" + text + "\"");
        if (allowSingle) return LlgToolCallUtils.LarkStringLiteral("'" + text + "'");
        throw LiteRtLmException.InvalidArgument(
            $"Python string literal cannot contain both single and double quotes: {LlgToolCallUtils.LarkStringLiteral(text)}");
    }

    private static ToolFormatConfig GetPythonDictConfig(LlgConstraintsOptions options) => new()
    {
        PairSeparator = ":",
        RuleSuffix = "-object",
        StartWrap = "{",
        EndWrap = "}",
        GenerateValueRule = (propSchema, _, rulePrefix, toolBlocks) => GeneratePythonValueRule(propSchema, true, rulePrefix, options, toolBlocks),
        FormatKey = key => FormatPythonStringLiteral(key, options),
    };

    private static string GeneratePythonValueRule(JsonNode? propSchema, bool isReq, string rulePrefix, LlgConstraintsOptions options,
        List<string> toolBlocks)
    {
        string rule = "";
        if (Nj.Get(propSchema, "enum") is JsonArray enumValues)
        {
            var enumVals = new List<string>();
            foreach (var val in enumValues)
            {
                if (Nj.IsString(val)) enumVals.Add(FormatPythonStringLiteral(Nj.Str(val), options));
                else if (Nj.IsBool(val)) enumVals.Add(Nj.Bool(val) ? "\"True\"" : "\"False\"");
                else if (Nj.IsNumber(val)) enumVals.Add(LlgToolCallUtils.LarkStringLiteral(Nj.Dump(val)));
            }
            if (enumVals.Count > 0) rule = $"({string.Join(" | ", enumVals)})";
        }
        if (rule.Length == 0)
            rule = LlgToolCallUtils.AppendTypeOrUnionRules(propSchema, rulePrefix, GetPythonDictConfig(options), "string", "python_value", toolBlocks);
        if (rule.Length == 0) rule = "python_value";
        var nullable = Nj.Get(propSchema, "nullable");
        bool isNullable = Nj.IsBool(nullable) && Nj.Bool(nullable);
        if ((!isReq || isNullable) && rule != "NULL") return $"({rule} | \"None\")";
        return rule;
    }

    private const string PythonGrammar = """

        python_value: string | NUMBER | BOOLEAN | NULL | object | array

        string: "\"" /([^"\\\\]|\\.)*/ "\"" | "'" /([^'\\\\]|\\.)*/ "'"
        array: "[" [python_value ("," python_value)*] "]"
        object: "{" [pair ("," pair)*] "}"
        pair: string ":" python_value

        // Primitives (Python-style)
        // INTEGER is NUMBER without the fraction and exponent groups. Parameters
        // declared as "type": "integer" bind to it so the model cannot emit 1000.0
        // or 1e3 where an integer is required. This must stay in sync with the FC
        // grammar because GetRuleForType is shared by both.
        INTEGER: /-?(?:0|[1-9]\d*)/
        NUMBER: /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/
        BOOLEAN: "True" | "False"
        NULL: "None"
        %ignore /[ \t]+/
        """;

    /// <summary>GetPythonFunctionBlock: <paramref name="pythonStart"/> is the Lark expression that opens a tool call
    /// block; with <paramref name="requireCall"/> the block must contain at least one call.</summary>
    private static string GetPythonFunctionBlock(List<string> toolCallCases, string pythonStart, bool requireCall) =>
        $"python_block\npython_block: python_start (python_call){(requireCall ? "+" : "*")} python_end\npython_start: {pythonStart}\n" +
        $"python_end: \"\\n```\"\npython_call: ({string.Join(" | ", toolCallCases)}) \"\\n\"?\n";

    /// <summary>GetTextAndFunctionBlockRules: the terminals and the function_block rule for the modes that mix free text
    /// with tool call blocks. The text preceding each block is folded into the terminal that opens it (TEXT_AND_FENCE
    /// can't contain the fence before its end); TEXT_CONTENT only covers the optional trailing text.</summary>
    private static string GetTextAndFunctionBlockRules(List<string> toolCallCases, string codeFenceStart)
    {
        // Unlike the string literal, the regex has to escape the regex characters in the fence too.
        string fenceRegex = LlgToolCallUtils.EscapeForLarkRegex(codeFenceStart);
        return $"\nFORBIDDEN_CALL: /(.|\\n)*{fenceRegex}(.|\\n)*/\nSAFE_TEXT: /(.|\\n)*/ & ~FORBIDDEN_CALL\n" +
            $"TEXT_AND_FENCE: SAFE_TEXT {LlgToolCallUtils.LarkStringLiteral(codeFenceStart)}\nTEXT_CONTENT: /(.|\\n)+/ & ~FORBIDDEN_CALL\n" +
            $"function_block: {GetPythonFunctionBlock(toolCallCases, "TEXT_AND_FENCE", false)}\n";
    }

    /// <summary>CreateLarkGrammarForPythonToolCalls.</summary>
    public static string CreateLarkGrammarForPythonToolCalls(JsonNode? tools, LlgConstraintsOptions options)
    {
        if (ToolUtils.GetToolsArray(tools) is not JsonArray toolsArray) throw LiteRtLmException.InvalidArgument("tools must be an array.");
        var toolNames = new List<string>();
        var toolBlocks = new List<string>();
        foreach (var tool in toolsArray)
        {
            if (!Nj.IsString(Nj.Get(tool, "name"))) continue;
            string toolName = Nj.Str(Nj.Get(tool, "name"));
            if (!IsValidPythonIdentifier(toolName))
                throw LiteRtLmException.InvalidArgument($"Invalid tool name: {LlgToolCallUtils.LarkStringLiteral(toolName)}");
            toolNames.Add(toolName);
            var pythonConfig = new ToolFormatConfig
            {
                PairSeparator = "=",
                RuleSuffix = "-args",
                StartWrap = "",
                EndWrap = "",
                GenerateValueRule = (propSchema, isReq, rulePrefix, blocks) => GeneratePythonValueRule(propSchema, isReq, rulePrefix, options, blocks),
                FormatKey = FormatPythonIdentifierKey,
            };
            LlgToolCallUtils.AppendToolRules(tool, toolName, pythonConfig, toolBlocks);
        }

        var toolCallCases = new List<string>();
        var names = options.AllowedFunctionNames.Count > 0 ? options.AllowedFunctionNames : toolNames;
        foreach (string name in names)
        {
            if (options.AllowedFunctionNames.Count > 0 && !toolNames.Contains(name))
                throw LiteRtLmException.InvalidArgument($"Allowed function '{name}' not found in provided tools.");
            toolCallCases.Add($"{LlgToolCallUtils.LarkStringLiteral(name)} \"(\" {LlgToolCallUtils.SanitizeLarkRuleName(name)}-args \")\"");
        }

        const string pythonStart = "\"```tool_code\\n\"";
        string functionBlock = GetPythonFunctionBlock(toolCallCases, pythonStart, false);
        string startRule;
        switch (options.ConstraintMode)
        {
            case LlgConstraintMode.TextOnly:
                return LlgToolCallUtils.GetTextOnlyBlock(options);
            case LlgConstraintMode.FunctionCallsOnly:
                if (toolCallCases.Count == 0) throw LiteRtLmException.InvalidArgument("No tools provided for FunctionCallsOnly mode.");
                // Like FST's FUNCTION_CALL_ONLY mode, the model may also end its turn without a call.
                startRule = "start: function_block_opt\nfunction_block_opt: function_block |\nfunction_block: " + functionBlock + "\n";
                break;
            case LlgConstraintMode.TextAndOrFunctionCalls:
                if (toolCallCases.Count == 0) return LlgToolCallUtils.GetTextOnlyBlock(options);
                startRule = "start: function_block* TEXT_CONTENT?" + GetTextAndFunctionBlockRules(toolCallCases, options.CodeFenceStart);
                break;
            case LlgConstraintMode.FunctionCallsRequired:
                if (toolCallCases.Count == 0) throw LiteRtLmException.InvalidArgument("No tools provided for FunctionCallsRequired mode.");
                // As in the FC format, a function call is required immediately (call-first, no text preamble), and the
                // block can't be empty.
                startRule = "start: function_block\nfunction_block: " + GetPythonFunctionBlock(toolCallCases, pythonStart, true) + "\n";
                break;
            default:
                throw LiteRtLmException.InvalidArgument("Unknown constraint mode.");
        }
        return string.Join("\n", toolBlocks) + "\n" + PythonGrammar + "\n" + startRule;
    }
}

/// <summary>Port of llguidance_schema_utils.cc.</summary>
public static class LlguidanceSchemaUtils
{
    /// <summary>CreateLarkGrammarForTools: converts tools to a Lark grammar string.</summary>
    public static string CreateLarkGrammarForTools(JsonNode? tools, LlgConstraintsOptions options)
    {
        if (ToolUtils.GetToolsArray(tools) is not JsonArray toolsArray) throw LiteRtLmException.InvalidArgument("tools must be an array.");
        return options.FuncallFormat switch
        {
            FuncallFormat.Fc => LlgFcToolCalls.CreateLarkGrammarForFcToolCalls(toolsArray, options),
            FuncallFormat.Python => LlgPythonToolCalls.CreateLarkGrammarForPythonToolCalls(toolsArray, options),
            _ => throw LiteRtLmException.InvalidArgument("Unknown function call format."),
        };
    }

    /// <summary>ApplyToolChoiceToOptions: sets the constraint mode and the allowed functions for the tool choice. Throws
    /// InvalidArgument if a ForcedFunction has no name or an AllowedTools has no names.</summary>
    public static void ApplyToolChoiceToOptions(ToolChoice toolChoice, LlgConstraintsOptions options)
    {
        switch (toolChoice)
        {
            case ToolChoice.Auto:
                options.ConstraintMode = LlgConstraintMode.TextAndOrFunctionCalls;
                break;
            case ToolChoice.None:
                options.ConstraintMode = LlgConstraintMode.TextOnly;
                break;
            case ToolChoice.Required:
                options.ConstraintMode = LlgConstraintMode.FunctionCallsRequired;
                break;
            case ToolChoice.ForcedFunction forced:
                if (forced.Name.Length == 0) throw LiteRtLmException.InvalidArgument("ToolChoice::ForcedFunction requires a name.");
                options.ConstraintMode = LlgConstraintMode.FunctionCallsRequired;
                options.AllowedFunctionNames = [forced.Name];
                break;
            case ToolChoice.AllowedTools allowed:
                if (allowed.Names.Count == 0) throw LiteRtLmException.InvalidArgument("ToolChoice::AllowedTools requires at least one name.");
                options.ConstraintMode = allowed.IsRequired ? LlgConstraintMode.FunctionCallsRequired : LlgConstraintMode.TextAndOrFunctionCalls;
                options.AllowedFunctionNames = [.. allowed.Names];
                break;
        }
    }
}
