// Port of llguidance-1.9.1/src/json/compiler.rs (JsonCompileOptions, the JSON-schema -> grammar compiler).

using System.Text.Json.Nodes;
using LiteRT.LM.LLGuidance.Derivre;

namespace LiteRT.LM.LLGuidance.Json;

/// <summary>
/// A JSON compile error (anyhow error); <see cref="IsUnsat"/> is set when an UnsatisfiableSchemaError is part of it
/// (Rust's <c>downcast_ref::&lt;UnsatisfiableSchemaError&gt;</c>).
/// </summary>
internal sealed class JsonCompileException(string message, bool isUnsat, Exception? inner = null)
    : LLGuidanceException(message, inner ?? new Exception(message))
{
    public bool IsUnsat { get; } = isUnsat;

    public static JsonCompileException Unsat(string message) => new($"Unsatisfiable schema: {message}", true);
}

public sealed class JsonCompileOptions
{
    public string ItemSeparator = ",";
    public string KeySeparator = ":";
    public bool WhitespaceFlexible = true;
    public string? WhitespacePattern;
    public bool CoerceOneOf;
    public bool Lenient;
    /// <summary>Allowed escape letters after '\' when quoting JSON strings (default: nrbtf"u\).</summary>
    public string? JsonAllowedEscapes;
    /// <summary>Allow printable Unicode escapes in strings and object keys without regex constraints.</summary>
    public bool JsonAllowGeneralUnicodeEscapes;

    public JsonCompileOptions Clone() => (JsonCompileOptions)MemberwiseClone();

    private static readonly string[] Fields =
    [
        "item_separator", "key_separator", "whitespace_flexible", "whitespace_pattern", "coerce_one_of", "lenient",
        "json_allowed_escapes", "json_allow_general_unicode_escapes",
    ];

    /// <summary>serde Deserialize (#[serde(default, deny_unknown_fields)]).</summary>
    public static JsonCompileOptions FromJson(JsonNode? node)
    {
        if (node is not JsonObject o) throw new LLGuidanceException($"invalid type: {JsonUtil.SerdeTypeName(node)}, expected struct JsonCompileOptions");
        var r = new JsonCompileOptions();
        foreach (var (k, v) in o)
        {
            switch (k)
            {
                case "item_separator": r.ItemSeparator = Str(v); break;
                case "key_separator": r.KeySeparator = Str(v); break;
                case "whitespace_flexible": r.WhitespaceFlexible = Bool(v); break;
                case "whitespace_pattern": r.WhitespacePattern = JsonUtil.IsNull(v) ? null : Str(v); break;
                case "coerce_one_of": r.CoerceOneOf = Bool(v); break;
                case "lenient": r.Lenient = Bool(v); break;
                case "json_allowed_escapes": r.JsonAllowedEscapes = JsonUtil.IsNull(v) ? null : Str(v); break;
                case "json_allow_general_unicode_escapes": r.JsonAllowGeneralUnicodeEscapes = Bool(v); break;
                default:
                    throw new LLGuidanceException($"unknown field `{k}`, expected one of {string.Join(", ", Fields.Select(f => $"`{f}`"))}");
            }
        }
        return r;
    }

    private static string Str(JsonNode? v) =>
        JsonUtil.AsStr(v) ?? throw new LLGuidanceException($"invalid type: {JsonUtil.SerdeTypeName(v)}, expected a string");

    private static bool Bool(JsonNode? v) =>
        JsonUtil.AsBool(v) ?? throw new LLGuidanceException($"invalid type: {JsonUtil.SerdeTypeName(v)}, expected a boolean");

    public JsonObject ToJson() => new()
    {
        ["item_separator"] = ItemSeparator,
        ["key_separator"] = KeySeparator,
        ["whitespace_flexible"] = WhitespaceFlexible,
        ["whitespace_pattern"] = WhitespacePattern,
        ["coerce_one_of"] = CoerceOneOf,
        ["lenient"] = Lenient,
        ["json_allowed_escapes"] = JsonAllowedEscapes,
        ["json_allow_general_unicode_escapes"] = JsonAllowGeneralUnicodeEscapes,
    };

    public GrammarResult JsonToLlgWithOverrides(GrammarBuilder builder, JsonNode? schema)
    {
        if (schema is JsonObject so && so.TryGetPropertyValue("x-guidance", out var xGuidance))
        {
            var opts = FromJson(xGuidance);
            var copy = (JsonObject)so.DeepClone();
            copy.Remove("x-guidance");
            return opts.JsonToLlg(builder, copy);
        }
        return JsonToLlg(builder, schema);
    }

    public GrammarResult JsonToLlg(GrammarBuilder builder, JsonNode? schema) => new JsonSchemaCompiler(Clone(), builder).Execute(schema);

    public GrammarResult JsonToLlgNoValidate(GrammarBuilder builder, JsonNode? schema) => JsonToLlg(builder, schema);

    public void ApplyTo(JsonObject schema) => schema["x-guidance"] = ToJson();
}

internal sealed class JsonSchemaCompiler(JsonCompileOptions options, GrammarBuilder builder)
{
    // Keep both JSON string paths aligned with Derivre's regular escape policy.
    private const string DEFAULT_JSON_ALLOWED_ESCAPES = "nrbtf\\\"u";

    // Match one Unicode scalar: a non-surrogate BMP escape or a high surrogate immediately followed by a low
    // surrogate, so string length limits count supplementary-plane characters correctly.
    private const string UNICODE_SCALAR_ESCAPE_REGEX =
        @"\\u(?:[0-9a-ce-fA-CE-F][0-9a-fA-F]{3}|[dD][0-7][0-9a-fA-F]{2}|[dD][89aAbB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2})";

    private readonly GrammarBuilder _builder = builder;
    private readonly JsonCompileOptions _options = options;
    private readonly Dictionary<string, NodeRef> _definitions = [];
    private readonly List<(string, NodeRef)> _pendingDefinitions = [];
    private PatternPropertyCache _patternCache = new();

    private NodeRef? _anyCache;
    private NodeRef? _stringCache;
    private ExprRef? _generalUnicodeScalarCache;
    private readonly Dictionary<(int, int?), ExprRef> _generalUnicodeStringCache = [];
    private NodeRef? _itemSeparatorCache;
    private NodeRef? _keySeparatorCache;

    public GrammarResult Execute(JsonNode? schema)
    {
        RegexAst skip = _options.WhitespacePattern is { } pattern
            ? new RegexAst.Regex(pattern)
            : _options.WhitespaceFlexible ? new RegexAst.Regex(@"[\x20\x0A\x0D\x09]+") : new RegexAst.NoMatch();
        var id = _builder.AddGrammarWithSkip(new LLGuidanceOptions(), SkipSpec.Once(skip));

        var built = SchemaCompiler.BuildSchema(schema, _options);
        _patternCache = built.PatternCache;

        foreach (var w in built.Warnings) _builder.AddWarning(w);

        var root = GenJson(built.Schema);
        _builder.SetStartNode(root);

        while (_pendingDefinitions.Count > 0)
        {
            var (path, pl) = _pendingDefinitions[^1];
            _pendingDefinitions.RemoveAt(_pendingDefinitions.Count - 1);
            if (!built.Definitions.TryGetValue(path, out var s)) throw new LLGuidanceException($"Definition not found: {path}");
            NodeRef compiled;
            try
            {
                compiled = GenJson(s);
            }
            catch (LLGuidanceException e)
            {
                throw new JsonCompileException($"{e.Message}\n  while processing {path}", IsUnsatError(e), e);
            }
            _builder.SetPlaceholder(pl, compiled);
        }
        return _builder.Finalize(id);
    }

    private static bool IsUnsatError(LLGuidanceException e) => e is JsonCompileException { IsUnsat: true };

    private NodeRef GenJson(Schema jsonSchema)
    {
        if (RegexCompile(jsonSchema) is { } ast) return AstLexeme(ast);
        return jsonSchema switch
        {
            Schema.Any => GenJsonAny(),
            Schema.Unsatisfiable u => throw JsonCompileException.Unsat(u.Reason),
            Schema.Array a => GenJsonArray(a.A),
            Schema.Object o => GenJsonObject(o.O),
            Schema.AnyOf a => ProcessAnyOf(a.Options),
            Schema.OneOf o => ProcessOneOf(o.Options),
            Schema.Ref r => GetDefinition(r.Uri),
            _ => throw new InvalidOperationException("should be handled in regex_compile()"),
        };
    }

    private NodeRef ProcessOneOf(List<Schema> options)
    {
        if (_options.CoerceOneOf || _options.Lenient)
        {
            _builder.AddWarning("oneOf not fully supported, falling back to anyOf. This may cause validation errors in some cases.");
            return ProcessAnyOf(options);
        }
        throw new LLGuidanceException("oneOf constraints are not supported. Enable 'coerce_one_of' option to approximate oneOf with anyOf");
    }

    private void ProcessOption(Schema option, List<RegexAst> regexNodes, List<NodeRef> cfgNodes)
    {
        if (RegexCompile(option) is { } c) regexNodes.Add(c);
        else cfgNodes.Add(GenJson(option));
    }

    private NodeRef ProcessAnyOf(List<Schema> options)
    {
        var regexNodes = new List<RegexAst>();
        var cfgNodes = new List<NodeRef>();
        var errors = new List<LLGuidanceException>();

        foreach (var option in options)
        {
            try
            {
                ProcessOption(option, regexNodes, cfgNodes);
            }
            catch (LLGuidanceException e) when (IsUnsatError(e))
            {
                errors.Add(e);
            }
        }

        _builder.CheckLimits();

        if (regexNodes.Count != 0) cfgNodes.Add(AstLexeme(new RegexAst.Or(regexNodes)));

        if (cfgNodes.Count != 0) return _builder.Select(cfgNodes.ToArray());
        // Port note: anyhow's .context(e): Display shows the outer message only.
        if (errors.Count != 0) throw new JsonCompileException("Unsatisfiable schema: All options in anyOf are unsatisfiable", true, errors[^1]);
        throw JsonCompileException.Unsat("No options in anyOf");
    }

    private static string OptDbg(long? v) => v is { } x ? $"Some({x})" : "None";

    private static string OptDbgF(double? v) => v is { } x ? $"Some({RustFmt.F64Debug(x)})" : "None";

    private RegexAst JsonInt(NumberSchema num)
    {
        if (Numeric.CheckNumberBounds(num) is { } err) throw JsonCompileException.Unsat(err);
        var (minimum, maximum) = Numeric.NormalizeIntegerBounds(num);
        string rx;
        try
        {
            rx = Numeric.RxIntRange(minimum, maximum);
        }
        catch (LLGuidanceException e)
        {
            throw new LLGuidanceException($"Failed to generate regex for integer range: min={OptDbg(minimum)}, max={OptDbg(maximum)}", e);
        }
        RegexAst ast = new RegexAst.Regex(rx);
        if (num.MultipleOf is { } d) ast = new RegexAst.And([ast, SignedMultipleOfAst(d.Coef, d.Exp)]);
        return ast;
    }

    private RegexAst JsonNumber(NumberSchema num)
    {
        if (Numeric.CheckNumberBounds(num) is { } err) throw JsonCompileException.Unsat(err);
        var (minimum, exclusiveMinimum) = num.GetMinimum();
        var (maximum, exclusiveMaximum) = num.GetMaximum();
        string rx;
        try
        {
            rx = Numeric.RxFloatRange(minimum, maximum, !exclusiveMinimum, !exclusiveMaximum);
        }
        catch (LLGuidanceException e)
        {
            throw new LLGuidanceException($"Failed to generate regex for float range: min={OptDbgF(minimum)}, max={OptDbgF(maximum)}", e);
        }
        RegexAst ast = new RegexAst.Regex(rx);
        if (num.MultipleOf is { } d) ast = new RegexAst.And([ast, SignedMultipleOfAst(d.Coef, d.Exp)]);
        return ast;
    }

    private NodeRef AstLexeme(RegexAst ast) => _builder.Lexeme(_builder.Regex.AddAst(ast));

    private NodeRef JsonSimpleString()
    {
        if (_stringCache is { } n) return n;
        var ast = _options.JsonAllowGeneralUnicodeEscapes ? JsonGeneralUnicodeString(0, null) : JsonQuote(new RegexAst.Regex("(?s:.*)"));
        var node = AstLexeme(ast);
        _stringCache = node;
        return node;
    }

    private NodeRef ItemSeparator()
    {
        if (_itemSeparatorCache is { } n) return n;
        var node = _builder.Lexeme(_builder.Regex.Regex(_options.ItemSeparator));
        _itemSeparatorCache = node;
        return node;
    }

    private NodeRef KeySeparator()
    {
        if (_keySeparatorCache is { } n) return n;
        var node = _builder.Lexeme(_builder.Regex.Regex(_options.KeySeparator));
        _keySeparatorCache = node;
        return node;
    }

    private NodeRef GetDefinition(string reference)
    {
        if (_definitions.TryGetValue(reference, out var d)) return d;
        var r = _builder.NewNode(reference);
        _definitions[reference] = r;
        _pendingDefinitions.Add((reference, r));
        return r;
    }

    private NodeRef GenJsonAny()
    {
        if (_anyCache is { } a) return a;
        var jsonAny = _builder.NewNode("json_any");
        _anyCache = jsonAny; // avoid infinite recursion
        var num = JsonNumber(new NumberSchema());
        var tf = _builder.Regex.Regex("true|false");
        var o0 = _builder.String("null");
        var o1 = _builder.Lexeme(tf);
        var o2 = AstLexeme(num);
        var o3 = JsonSimpleString();
        var o4 = GenJsonArray(new ArraySchema { MinItems = 0, MaxItems = null, PrefixItems = [], Items = Schema.Any.Instance });
        var o5 = GenJsonObject(new ObjectSchema { AdditionalProperties = Schema.Any.Instance });
        var inner = _builder.Select([o0, o1, o2, o3, o4, o5]);
        _builder.SetPlaceholder(jsonAny, inner);
        return jsonAny;
    }

    private NodeRef GenJsonObject(ObjectSchema obj)
    {
        var takenNames = new List<string>();
        var unquotedTakenNames = new List<string>();
        var items = new List<(NodeRef, bool)>();

        var colon = KeySeparator();

        var numRequired = 0;
        var numOptional = 0;

        var names = obj.Properties.Keys.Concat(obj.Required.Where(n => !obj.Properties.ContainsKey(n))).ToList();
        foreach (var name in names)
        {
            var propertySchema = _patternCache.PropertySchema(obj, name);
            var isRequired = obj.Required.Contains(name);
            if (obj.PatternProperties.Count != 0) unquotedTakenNames.Add(name);
            // Quote (and escape) the name
            var quotedName = JsonUtil.QuoteString(name);
            NodeRef property;
            try
            {
                property = GenJson(propertySchema);
            }
            catch (LLGuidanceException e) when (IsUnsatError(e))
            {
                if (!isRequired)
                {
                    // Property is optional; don't raise UnsatisfiableSchemaError but mark name as taken
                    takenNames.Add(quotedName);
                    continue;
                }
                // Property is required; add context and propagate UnsatisfiableSchemaError
                throw new JsonCompileException($"Unsatisfiable schema: required property '{name}' is unsatisfiable", true, e);
            }
            var nameNode = _builder.String(quotedName);
            takenNames.Add(quotedName);
            var item = _builder.Join([nameNode, colon, property]);
            items.Add((item, isRequired));
            if (isRequired) numRequired++;
            else numOptional++;
        }

        var minProperties = Math.Max(0, obj.MinProperties - numRequired);
        int? maxProperties = obj.MaxProperties is { } mp ? Math.Max(0, mp - numRequired) : null;

        if (numOptional > 0 && (minProperties > 0 || maxProperties.HasValue))
        {
            // special case for min/maxProperties == 1; this is sometimes used to indicate that at least one property
            // is required
            if (minProperties <= 1 && (maxProperties ?? 1) == 1 && obj.PatternProperties.Count == 0 &&
                obj.AdditionalProperties is { IsUnsat: true })
            {
                var opts = new List<List<(NodeRef, bool)>>();
                if (maxProperties == 1)
                {
                    // at most one
                    for (var idx = 0; idx < items.Count; idx++)
                    {
                        if (items[idx].Item2) continue;
                        var o = new List<(NodeRef, bool)>();
                        for (var i2 = 0; i2 < items.Count; i2++)
                        {
                            if (i2 == idx || items[i2].Item2) o.Add((items[i2].Item1, true));
                        }
                        opts.Add(o);
                    }
                    if (minProperties != 1)
                    {
                        // at most one - add empty option
                        if (minProperties != 0) throw new InvalidOperationException("assertion failed: min_properties == 0");
                        opts.Add(items.Where(x => x.Item2).ToList());
                    }
                }
                else
                {
                    if (maxProperties.HasValue) throw new InvalidOperationException("assertion failed: max_properties.is_none()");
                    if (minProperties != 1) throw new InvalidOperationException("assertion failed: min_properties == 1");
                    // at least one
                    for (var idx = 0; idx < items.Count; idx++)
                    {
                        if (items[idx].Item2) continue;
                        var o = new List<(NodeRef, bool)>();
                        for (var i2 = 0; i2 < items.Count; i2++) o.Add((items[i2].Item1, items[i2].Item2 || i2 == idx));
                        opts.Add(o);
                    }
                }
                var selOptions = opts.Select(ObjectFields).ToArray();
                return _builder.Select(selOptions);
            }

            const string msg = "min/maxProperties only supported when all keys listed in \"properties\" are required";
            if (_options.Lenient) _builder.AddWarning(msg);
            else throw new LLGuidanceException(msg);
        }

        var takenNameIds = takenNames.Select(n => _builder.Regex.Literal(n)).ToList();

        var patternOptions = new List<NodeRef>();
        foreach (var (pattern, schema) in obj.PatternProperties)
        {
            var regex = _builder.Regex.AddAst(JsonQuote(new RegexAst.SearchRegex(RegexRewrite.RegexToLark(pattern, "dw"))));
            takenNameIds.Add(regex);

            NodeRef schemaNode;
            try
            {
                schemaNode = GenJson(schema);
            }
            catch (LLGuidanceException e) when (IsUnsatError(e))
            {
                continue; // Property is optional; don't raise UnsatisfiableSchemaError but mark name as taken
            }

            var excludeNames = new List<ExprRef>();
            for (var idx = 0; idx < unquotedTakenNames.Count; idx++)
            {
                bool m;
                try
                {
                    m = _patternCache.IsMatch(pattern, unquotedTakenNames[idx]);
                }
                catch (LLGuidanceException)
                {
                    m = true;
                }
                if (m) excludeNames.Add(takenNameIds[idx]);
            }
            if (excludeNames.Count != 0)
            {
                var opts2 = _builder.Regex.Select(excludeNames);
                var notTaken = _builder.Regex.Not(opts2);
                regex = _builder.Regex.And([regex, notTaken]);
            }

            var nameNode = _builder.Lexeme(regex);
            patternOptions.Add(_builder.Join([nameNode, colon, schemaNode]));
        }

        NodeRef? additional = null;
        try
        {
            additional = GenJson(obj.AdditionalProperties ?? Schema.Any.Instance);
        }
        catch (LLGuidanceException e) when (IsUnsatError(e))
        {
            // Ignore UnsatisfiableSchemaError for additionalProperties
        }
        if (additional is { } property2)
        {
            NodeRef nameNode;
            if (takenNameIds.Count == 0)
            {
                nameNode = JsonSimpleString();
            }
            else
            {
                var taken = _builder.Regex.Select(takenNameIds);
                var notTaken = _builder.Regex.Not(taken);
                var validAst = JsonGeneralUnicodeString(0, null);
                var valid = _builder.Regex.AddAst(validAst);
                var validAndNotTaken = _builder.Regex.And([valid, notTaken]);
                nameNode = _builder.Lexeme(validAndNotTaken);
            }
            patternOptions.Add(_builder.Join([nameNode, colon, property2]));
        }

        if (patternOptions.Count != 0 && maxProperties != 0)
        {
            var pattern = _builder.Select(patternOptions.ToArray());
            var required = minProperties > 0;
            var seq = BoundedSequence(pattern, minProperties, maxProperties);
            items.Add((seq, required));
        }
        else if (minProperties > 0)
        {
            throw JsonCompileException.Unsat($"minProperties ({minProperties}) is greater than number of properties ({numRequired})");
        }

        return ObjectFields(items);
    }

    private NodeRef ObjectFields(List<(NodeRef, bool)> items)
    {
        var opener = _builder.String("{");
        var inner = OrderedSequence(items, 0, false, []);
        var closer = _builder.String("}");
        return _builder.Join([opener, inner, closer]);
    }

    // Cache to reduce number of nodes from O(n^2) to O(n). Port note: Rust keys the cache by the slice contents;
    // here the key is a string of the suffix contents plus the prefixed flag.
    private NodeRef OrderedSequence(List<(NodeRef, bool)> items, int start, bool prefixed, Dictionary<(string, bool), NodeRef> cache)
    {
        var key = (string.Join(";", items.Skip(start).Select(i => $"{i.Item1.Idx.V}:{i.Item1.ParamId?.Id ?? 0}:{(i.Item2 ? 1 : 0)}")), prefixed);
        if (cache.TryGetValue(key, out var cached)) return cached;
        if (start >= items.Count) return _builder.String("");
        var comma = ItemSeparator();
        var (item, required) = items[start];

        NodeRef node;
        if (prefixed && required)
        {
            // If we know we have preceeding elements, we can safely just add a (',' + e)
            var restSeq = OrderedSequence(items, start + 1, true, cache);
            node = _builder.Join([comma, item, restSeq]);
        }
        else if (prefixed)
        {
            // If we know we have preceeding elements, we can safely just add an optional(',' + e)
            var commaItem = _builder.Join([comma, item]);
            var optionalCommaItem = _builder.Optional(commaItem);
            var restSeq = OrderedSequence(items, start + 1, true, cache);
            node = _builder.Join([optionalCommaItem, restSeq]);
        }
        else if (required)
        {
            // No preceding elements, so we just add the element (no comma)
            var restSeq = OrderedSequence(items, start + 1, true, cache);
            node = _builder.Join([item, restSeq]);
        }
        else
        {
            // No preceding elements, but our element is optional. If we add the element, the remaining will be
            // prefixed, else they are not.
            var prefixedRest = OrderedSequence(items, start + 1, true, cache);
            var unprefixedRest = OrderedSequence(items, start + 1, false, cache);
            var a = _builder.Join([item, prefixedRest]);
            node = _builder.Select([a, unprefixedRest]);
        }
        cache[key] = node;
        return node;
    }

    private NodeRef BoundedSequence(NodeRef item, int minElts, int? maxElts)
    {
        minElts = Math.Max(0, minElts - 1);
        maxElts = maxElts is { } m ? Math.Max(0, m - 1) : null;
        var comma = ItemSeparator();
        var itemComma = _builder.Join([item, comma]);
        var itemCommaRep = _builder.Repeat(itemComma, minElts, maxElts);
        return _builder.Join([itemCommaRep, item]);
    }

    private NodeRef Sequence(NodeRef item)
    {
        var comma = ItemSeparator();
        var itemComma = _builder.Join([item, comma]);
        var itemCommaStar = _builder.ZeroOrMore(itemComma);
        return _builder.Join([itemCommaStar, item]);
    }

    private RegexAst JsonQuote(RegexAst ast)
    {
        var allowedEscapes = _options.JsonAllowedEscapes ?? DEFAULT_JSON_ALLOWED_ESCAPES;
        return new RegexAst.JsonQuote(ast, new JsonQuoteOptions { AllowedEscapes = allowedEscapes, RawMode = false });
    }

    private RegexAst? RegexCompile(Schema schema)
    {
        _builder.CheckLimits();
        return schema switch
        {
            Schema.Null => new RegexAst.Literal("null"),
            Schema.Boolean { Value: null } => new RegexAst.Regex("true|false"),
            Schema.Boolean { Value: { } v } => new RegexAst.Literal(v ? "true" : "false"),
            Schema.Number n => n.N.Integer ? JsonInt(n.N) : JsonNumber(n.N),
            Schema.String s => GenJsonString(s.S),
            _ => null,
        };
    }

    private static string MkRxRepr(RegexAst ast)
    {
        var sb = new System.Text.StringBuilder();
        ast.WriteToStr(sb, 1_000, null);
        return sb.ToString();
    }

    private static string LenRx(int minLength, int? maxLength) => $"(?s:.{{{minLength},{(maxLength is { } mx ? mx.ToString() : "")}}})";

    private RegexAst GenJsonString(StringSchema opts)
    {
        var minLength = opts.MinLength;
        var maxLength = opts.MaxLength;
        if (maxLength is { } ml && minLength > ml) throw JsonCompileException.Unsat($"minLength ({minLength}) is greater than maxLength ({ml})");
        if (opts.Regex == null && _options.JsonAllowGeneralUnicodeEscapes) return JsonGeneralUnicodeString(minLength, maxLength);
        if (minLength == 0 && maxLength == null && opts.Regex == null) return JsonQuote(new RegexAst.Regex("(?s:.*)"));
        if (opts.Regex is not { } ast0) return JsonQuote(new RegexAst.Regex(LenRx(minLength, maxLength)));

        var ast = ast0;
        var positive = false;

        // special-case literals - the length is easy to check
        if (ast is RegexAst.Literal lit)
        {
            var l = lit.S.EnumerateRunes().Count();
            if (l < minLength || l > (maxLength ?? int.MaxValue))
                throw JsonCompileException.Unsat($"Constant {RustFmt.DebugStr(lit.S)} doesn't match length constraints");
            positive = true;
        }
        else if (minLength != 0 || maxLength.HasValue)
        {
            ast = new RegexAst.And([ast, new RegexAst.Regex(LenRx(minLength, maxLength))]);
        }
        else
        {
            positive = AlwaysNonEmpty(ast);
        }

        if (!positive)
        {
            // Check if the regex is empty
            var builder = new RegexBuilder();
            var expr = builder.Mk(ast);
            // if regex is not positive, do the more expensive non-emptiness check
            if (!builder.Exprset.IsPositive(expr))
            {
                Derivre.Regex regex;
                try
                {
                    regex = builder.ToRegexLimited(expr, 10_000);
                }
                catch (LLGuidanceException)
                {
                    throw new LLGuidanceException($"Unable to determine if regex is empty: {MkRxRepr(ast)}");
                }
                if (regex.AlwaysEmpty()) throw JsonCompileException.Unsat($"Regex is empty: {MkRxRepr(ast)}");
            }
        }
        return JsonQuote(ast);
    }

    /// <summary>
    /// Builds a JSON-string regex whose repetitions count decoded Unicode scalars (only valid for strings without
    /// regex constraints). Complete surrogate pairs are one repetition; unpaired surrogates are rejected.
    /// </summary>
    private RegexAst JsonGeneralUnicodeString(int minLength, int? maxLength)
    {
        var cacheKey = (minLength, maxLength);
        if (_generalUnicodeStringCache.TryGetValue(cacheKey, out var cached)) return new RegexAst.ExprRef(cached);

        ExprRef scalar;
        if (_generalUnicodeScalarCache is { } sc)
        {
            scalar = sc;
        }
        else
        {
            var allowedEscapes = _options.JsonAllowedEscapes ?? DEFAULT_JSON_ALLOWED_ESCAPES;
            var shortEscapes = new System.Text.StringBuilder();
            var allowUnicodeEscapes = false;
            foreach (var r in allowedEscapes.EnumerateRunes())
            {
                switch (r.Value)
                {
                    case 'u': allowUnicodeEscapes = true; break;
                    case '\\': shortEscapes.Append(@"\\"); break;
                    case '"' or 'b' or 'f' or 'n' or 'r' or 't': shortEscapes.Append((char)r.Value); break;
                    default: throw new LLGuidanceException($"invalid escape character in allowed_escapes: {r}");
                }
            }
            var characterRegex = @"[^""\\\x00-\x1F\x7F]";
            if (shortEscapes.Length != 0) characterRegex += $@"|\\[{shortEscapes}]";
            if (allowUnicodeEscapes) characterRegex += "|" + UNICODE_SCALAR_ESCAPE_REGEX;
            scalar = _builder.Regex.Regex(characterRegex);
            _generalUnicodeScalarCache = scalar;
        }

        var ast = new RegexAst.Concat(
        [
            new RegexAst.Literal("\""),
            new RegexAst.Repeat(new RegexAst.ExprRef(scalar), (uint)minLength, maxLength is { } m ? (uint)m : uint.MaxValue),
            new RegexAst.Literal("\""),
        ]);
        var expr = _builder.Regex.AddAst(ast);
        _generalUnicodeStringCache[cacheKey] = expr;
        return new RegexAst.ExprRef(expr);
    }

    private NodeRef GenJsonArray(ArraySchema arr)
    {
        var maxItems = arr.MaxItems;
        var minItems = arr.MinItems;

        if (maxItems is { } mx && minItems > mx) throw JsonCompileException.Unsat($"minItems ({minItems}) is greater than maxItems ({mx})");

        NodeRef? additionalItemGrm;
        try
        {
            additionalItemGrm = GenJson(arr.Items ?? Schema.Any.Instance);
        }
        catch (LLGuidanceException e) when (IsUnsatError(e))
        {
            // Item is optional; don't raise UnsatisfiableSchemaError
            if (arr.PrefixItems.Count >= minItems) additionalItemGrm = null;
            // Item is required; add context and propagate UnsatisfiableSchemaError
            else throw new JsonCompileException("Unsatisfiable schema: required item is unsatisfiable", true, e);
        }

        var requiredItems = new List<NodeRef>();
        var optionalItems = new List<NodeRef>();

        // Consider at most maxItems prefix items.
        var prefixCount = maxItems is { } m2 ? Math.Min(m2, arr.PrefixItems.Count) : arr.PrefixItems.Count;

        for (var i = 0; i < prefixCount; i++)
        {
            NodeRef item;
            try
            {
                item = GenJson(arr.PrefixItems[i]);
            }
            catch (LLGuidanceException e) when (IsUnsatError(e))
            {
                if (i >= minItems)
                {
                    // Item is optional; set max_items to the current index, as we can't satisfy any more items.
                    maxItems = i;
                    break;
                }
                throw new JsonCompileException($"Unsatisfiable schema: prefixItems[{i}] is unsatisfiable but minItems is {minItems}", true, e);
            }
            if (i < minItems) requiredItems.Add(item);
            else optionalItems.Add(item);
        }

        // Compile the homogeneous tail compactly instead of expanding every item.
        if (additionalItemGrm is { } additionalItem)
        {
            // Array bounds include the prefix items that were already compiled.
            var explicitItems = requiredItems.Count + optionalItems.Count;
            var remainingMin = Math.Max(0, minItems - explicitItems);
            int? remainingMax = maxItems is { } m3 ? Math.Max(0, m3 - explicitItems) : null;

            if (remainingMax != 0)
            {
                var tail = remainingMin == 0 && remainingMax == null
                    ? Sequence(additionalItem)
                    // The tail contains at least one item; its entirety may be optional below.
                    : BoundedSequence(additionalItem, Math.Max(remainingMin, 1), remainingMax);
                if (remainingMin == 0) optionalItems.Add(tail);
                else requiredItems.Add(tail);
            }
        }

        var grammars = new List<NodeRef> { _builder.String("[") };
        var comma = ItemSeparator();

        if (requiredItems.Count != 0)
        {
            grammars.Add(requiredItems[0]);
            foreach (var item in requiredItems.Skip(1))
            {
                grammars.Add(comma);
                grammars.Add(item);
            }
        }

        if (optionalItems.Count != 0)
        {
            var first = optionalItems[0];
            var acc = _builder.Empty();
            for (var i = optionalItems.Count - 1; i >= 1; i--)
            {
                var j = _builder.Join([comma, optionalItems[i], acc]);
                acc = _builder.Optional(j);
            }
            var tail = _builder.Join([first, acc]);
            if (requiredItems.Count != 0)
            {
                var j = _builder.Join([comma, tail]);
                grammars.Add(_builder.Optional(j));
            }
            else
            {
                grammars.Add(_builder.Optional(tail));
            }
        }

        grammars.Add(_builder.String("]"));
        return _builder.Join(grammars.ToArray());
    }

    /// <summary>
    /// The multipleOf regex constraint with sign handling (derivre's MultipleOf matches only the unsigned literal).
    /// See https://github.com/guidance-ai/llguidance/issues/222
    /// </summary>
    private static RegexAst SignedMultipleOfAst(uint coef, uint exp) =>
        new RegexAst.Concat([new RegexAst.Regex("-?"), new RegexAst.MultipleOf(coef, exp)]);

    private static bool AlwaysNonEmpty(RegexAst ast) => ast switch
    {
        RegexAst.Or o => o.Args.Any(AlwaysNonEmpty),
        RegexAst.Concat c => c.Args.All(AlwaysNonEmpty),
        RegexAst.Repeat r => AlwaysNonEmpty(r.Inner),
        RegexAst.JsonQuote q => AlwaysNonEmpty(q.Inner),
        RegexAst.LookAhead l => AlwaysNonEmpty(l.Inner),
        RegexAst.EmptyString or RegexAst.Literal or RegexAst.ByteLiteral or RegexAst.Byte or RegexAst.ByteSet or RegexAst.MultipleOf => true,
        _ => false,
    };
}
