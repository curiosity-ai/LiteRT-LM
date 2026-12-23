// Port of llguidance-1.9.1/src/json/schema.rs (the JSON-schema IR: Schema, NumberSchema, StringSchema, ArraySchema,
// ObjectSchema; normalization, intersection, disjointness, compilation of schema documents).

using System.Text;
using System.Text.Json.Nodes;
using LiteRT.LM.LLGuidance.Derivre;

namespace LiteRT.LM.LLGuidance.Json;

internal abstract class Schema
{
    public sealed class Any : Schema
    {
        public static readonly Any Instance = new();
    }

    public sealed class Unsatisfiable(string reason) : Schema
    {
        public string Reason { get; } = reason;
    }

    public sealed class Null : Schema
    {
        public static readonly Null Instance = new();
    }

    public sealed class Number(NumberSchema n) : Schema
    {
        public NumberSchema N { get; } = n;
    }

    public sealed class String(StringSchema s) : Schema
    {
        public StringSchema S { get; } = s;
    }

    public sealed class Array(ArraySchema a) : Schema
    {
        public ArraySchema A { get; } = a;
    }

    public sealed class Object(ObjectSchema o) : Schema
    {
        public ObjectSchema O { get; } = o;
    }

    public sealed class Boolean(bool? value) : Schema
    {
        public bool? Value { get; } = value;
    }

    public sealed class AnyOf(List<Schema> options) : Schema
    {
        public List<Schema> Options { get; } = options;
    }

    public sealed class OneOf(List<Schema> options) : Schema
    {
        public List<Schema> Options { get; } = options;
    }

    public sealed class Ref(string uri) : Schema
    {
        public string Uri { get; } = uri;
    }

    public static Schema Unsat(string reason) => new Unsatisfiable(reason);

    public static Schema FalseSchema() => Unsat("schema is false");

    public bool IsUnsat => this is Unsatisfiable;
}

internal sealed class NumberSchema
{
    public double? Minimum;
    public double? Maximum;
    public double? ExclusiveMinimum;
    public double? ExclusiveMaximum;
    public bool Integer;
    public JsonDecimal? MultipleOf;

    public (double?, bool) GetMinimum() => (Minimum, ExclusiveMinimum) switch
    {
        ({ } min, { } xmin) => xmin >= min ? (xmin, true) : (min, false),
        ({ } min, null) => (min, false),
        (null, { } xmin) => (xmin, true),
        _ => (null, false),
    };

    public (double?, bool) GetMaximum() => (Maximum, ExclusiveMaximum) switch
    {
        ({ } max, { } xmax) => xmax <= max ? (xmax, true) : (max, false),
        ({ } max, null) => (max, false),
        (null, { } xmax) => (xmax, true),
        _ => (null, false),
    };
}

internal sealed class StringSchema
{
    public int MinLength;
    public int? MaxLength;
    public RegexAst? Regex;
}

internal sealed class ArraySchema
{
    public int MinItems;
    public int? MaxItems;
    public List<Schema> PrefixItems = [];
    public Schema? Items;
}

internal sealed class ObjectSchema
{
    public OrderedDictionary<string, Schema> Properties = new(StringComparer.Ordinal);
    public OrderedDictionary<string, Schema> PatternProperties = new(StringComparer.Ordinal);
    public Schema? AdditionalProperties;
    public List<string> Required = []; // IndexSet
    public int MinProperties;
    public int? MaxProperties;
}

internal static class SchemaCompiler
{
    public static readonly HashSet<string> IMPLEMENTED =
    [
        // Core
        "anyOf", "oneOf", "allOf", "$ref", "const", "enum", "type",
        // Array
        "items", "additionalItems", "prefixItems", "minItems", "maxItems",
        // Object
        "properties", "additionalProperties", "patternProperties", "required", "minProperties", "maxProperties",
        // String
        "minLength", "maxLength", "pattern", "format",
        // Number
        "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    ];

    // Keywords that are used for metadata or annotations, not directly driving validation.
    public static readonly HashSet<string> META_AND_ANNOTATIONS =
    [
        "$anchor", "$defs", "definitions", "$schema", "$id", "id", "$comment", "title", "description", "default", "readOnly",
        "writeOnly", "examples", "contentMediaType", "contentEncoding",
    ];

    private static readonly string[] TYPES = ["null", "boolean", "number", "string", "array", "object"];

    internal static string LimitedStr(JsonNode? node)
    {
        var s = JsonUtil.ToJsonString(node);
        var b = Encoding.UTF8.GetBytes(s);
        return b.Length > 100 ? Encoding.UTF8.GetString(b, 0, 100) + "..." : s;
    }

    /// <summary>Shallowly normalize the schema, removing any unnecessary nesting or empty options.</summary>
    private static Schema Normalize(Schema self, Context ctx)
    {
        switch (self)
        {
            case Schema.AnyOf anyOf:
            {
                var unsats = new List<Schema>();
                var valid = new List<Schema>();
                foreach (var option in anyOf.Options)
                {
                    switch (option)
                    {
                        case Schema.Any:
                            return Schema.Any.Instance;
                        case Schema.Unsatisfiable:
                            unsats.Add(option);
                            break;
                        case Schema.AnyOf nested:
                            valid.AddRange(nested.Options);
                            break;
                        default:
                            valid.Add(option);
                            break;
                    }
                }
                if (valid.Count == 0) return unsats.Count > 0 ? unsats[0] : Schema.Unsat("anyOf is empty");
                if (valid.Count == 1) return valid[0];
                return new Schema.AnyOf(valid);
            }
            case Schema.OneOf oneOf:
            {
                var unsats = new List<Schema>();
                var valid = new List<Schema>();
                foreach (var option in oneOf.Options)
                {
                    switch (option)
                    {
                        case Schema.Unsatisfiable:
                            unsats.Add(option);
                            break;
                        // Flatten nested oneOfs: (A⊕B)⊕(C⊕D) = A⊕B⊕C⊕D
                        case Schema.OneOf nested:
                            valid.AddRange(nested.Options);
                            break;
                        default:
                            valid.Add(option);
                            break;
                    }
                }
                if (valid.Count == 0) return unsats.Count > 0 ? unsats[0] : Schema.Unsat("oneOf is empty");
                if (valid.Count == 1) return valid[0];
                var allDisjoint = true;
                for (var i = 0; i < valid.Count && allDisjoint; i++)
                {
                    for (var j = i + 1; j < valid.Count; j++)
                    {
                        if (!IsVerifiablyDisjointFrom(valid[i], valid[j], ctx))
                        {
                            allDisjoint = false;
                            break;
                        }
                    }
                }
                return allDisjoint ? new Schema.AnyOf(valid) : new Schema.OneOf(valid);
            }
            default:
                return self;
        }
    }

    private static double? OptMax(double? a, double? b) => (a, b) switch
    {
        ({ } x, { } y) => x >= y ? x : y,
        ({ } x, null) => x,
        (null, { } y) => y,
        _ => null,
    };

    private static double? OptMin(double? a, double? b) => (a, b) switch
    {
        ({ } x, { } y) => x <= y ? x : y,
        ({ } x, null) => x,
        (null, { } y) => y,
        _ => null,
    };

    private static int? OptMinI(int? a, int? b) => (a, b) switch
    {
        ({ } x, { } y) => Math.Min(x, y),
        ({ } x, null) => x,
        (null, { } y) => y,
        _ => null,
    };

    /// <summary>Intersect two schemas, returning a new (normalized) schema representing the intersection.</summary>
    internal static Schema Intersect(Schema self, Schema other, Context ctx, int stackLevel)
    {
        ctx.Increment();
        if (stackLevel > ctx.Options.MaxStackLevel) throw new LLGuidanceException("Schema intersection stack level exceeded");

        Schema merged;
        switch (self, other)
        {
            case (Schema.Any, _):
                merged = other;
                break;
            case (_, Schema.Any):
                merged = self;
                break;
            case (Schema.Unsatisfiable, _):
                merged = self;
                break;
            case (_, Schema.Unsatisfiable):
                merged = other;
                break;
            case (Schema.Ref r, _):
                merged = IntersectRef(ctx, r.Uri, other, true, stackLevel + 1);
                break;
            case (_, Schema.Ref r):
                merged = IntersectRef(ctx, r.Uri, self, false, stackLevel + 1);
                break;
            case (Schema.OneOf o, _):
                merged = new Schema.OneOf(o.Options.Select(opt => Intersect(opt, other, ctx, stackLevel + 1)).ToList());
                break;
            case (_, Schema.OneOf o):
                merged = new Schema.OneOf(o.Options.Select(opt => Intersect(self, opt, ctx, stackLevel + 1)).ToList());
                break;
            case (Schema.AnyOf o, _):
                merged = new Schema.AnyOf(o.Options.Select(opt => Intersect(opt, other, ctx, stackLevel + 1)).ToList());
                break;
            case (_, Schema.AnyOf o):
                merged = new Schema.AnyOf(o.Options.Select(opt => Intersect(self, opt, ctx, stackLevel + 1)).ToList());
                break;
            case (Schema.Null, Schema.Null):
                merged = Schema.Null.Instance;
                break;
            case (Schema.Boolean b1, Schema.Boolean b2):
                if (b1.Value == b2.Value || b2.Value == null) merged = new Schema.Boolean(b1.Value);
                else if (b1.Value == null) merged = new Schema.Boolean(b2.Value);
                else merged = Schema.Unsat("incompatible boolean values");
                break;
            case (Schema.Number n1s, Schema.Number n2s):
            {
                var n1 = n1s.N;
                var n2 = n2s.N;
                JsonDecimal? mo = (n1.MultipleOf, n2.MultipleOf) switch
                {
                    (null, null) => null,
                    (null, { } m) => m,
                    ({ } m, null) => m,
                    ({ } m1, { } m2) => m1.Lcm(m2),
                };
                merged = new Schema.Number(new NumberSchema
                {
                    Minimum = OptMax(n1.Minimum, n2.Minimum),
                    Maximum = OptMin(n1.Maximum, n2.Maximum),
                    ExclusiveMinimum = OptMax(n1.ExclusiveMinimum, n2.ExclusiveMinimum),
                    ExclusiveMaximum = OptMin(n1.ExclusiveMaximum, n2.ExclusiveMaximum),
                    Integer = n1.Integer || n2.Integer,
                    MultipleOf = mo,
                });
                break;
            }
            case (Schema.String s1s, Schema.String s2s):
            {
                var s1 = s1s.S;
                var s2 = s2s.S;
                RegexAst? rx = (s1.Regex, s2.Regex) switch
                {
                    (null, null) => null,
                    (null, { } r) => r,
                    ({ } r, null) => r,
                    ({ } r1, { } r2) => new RegexAst.And([r1, r2]),
                };
                merged = new Schema.String(new StringSchema
                {
                    MinLength = Math.Max(s1.MinLength, s2.MinLength),
                    MaxLength = OptMinI(s1.MaxLength, s2.MaxLength),
                    Regex = rx,
                });
                break;
            }
            case (Schema.Array a1s, Schema.Array a2s):
            {
                var a1 = a1s.A;
                var a2 = a2s.A;
                var len = Math.Max(a1.PrefixItems.Count, a2.PrefixItems.Count);
                var p1 = new List<Schema>(a1.PrefixItems);
                while (p1.Count < len) p1.Add(a1.Items ?? Schema.Any.Instance);
                var p2 = new List<Schema>(a2.PrefixItems);
                while (p2.Count < len) p2.Add(a2.Items ?? Schema.Any.Instance);
                var prefix = new List<Schema>();
                for (var i = 0; i < len; i++) prefix.Add(Intersect(p1[i], p2[i], ctx, stackLevel + 1));
                Schema? items = (a1.Items, a2.Items) switch
                {
                    (null, null) => null,
                    (null, { } it) => it,
                    ({ } it, null) => it,
                    ({ } it1, { } it2) => Intersect(it1, it2, ctx, stackLevel + 1),
                };
                merged = new Schema.Array(new ArraySchema
                {
                    MinItems = Math.Max(a1.MinItems, a2.MinItems),
                    MaxItems = OptMinI(a1.MaxItems, a2.MaxItems),
                    PrefixItems = prefix,
                    Items = items,
                });
                break;
            }
            case (Schema.Object o1s, Schema.Object o2s):
            {
                var o1 = o1s.O;
                var o2 = o2s.O;
                var properties = new OrderedDictionary<string, Schema>(StringComparer.Ordinal);
                foreach (var (key, prop1) in o1.Properties)
                {
                    var prop2 = ctx.PropertySchema(o2, key);
                    properties[key] = Intersect(prop1, prop2, ctx, stackLevel + 1);
                }
                // Port note: Rust takes o1.properties out (std::mem::take) before looking up o2's keys in o1.
                var o1NoProps = new ObjectSchema
                {
                    PatternProperties = o1.PatternProperties, AdditionalProperties = o1.AdditionalProperties, Required = o1.Required,
                    MinProperties = o1.MinProperties, MaxProperties = o1.MaxProperties,
                };
                foreach (var (key, prop2) in o2.Properties)
                {
                    if (properties.ContainsKey(key)) continue;
                    var prop1 = ctx.PropertySchema(o1NoProps, key);
                    properties[key] = Intersect(prop1, prop2, ctx, stackLevel + 1);
                }
                var required = new List<string>(o1.Required);
                foreach (var r in o2.Required)
                {
                    if (!required.Contains(r)) required.Add(r);
                }

                var patternProperties = IntersectPatternProperties(o1.PatternProperties, o2.PatternProperties, o1.AdditionalProperties,
                    o2.AdditionalProperties, ctx, stackLevel);

                Schema? additional = (o1.AdditionalProperties, o2.AdditionalProperties) switch
                {
                    (null, null) => null,
                    (null, { } p) => p,
                    ({ } p, null) => p,
                    ({ } p1, { } p2) => Intersect(p1, p2, ctx, stackLevel + 1),
                };

                merged = MkObjectSchema(new ObjectSchema
                {
                    Properties = properties,
                    PatternProperties = patternProperties,
                    AdditionalProperties = additional,
                    Required = required,
                    MinProperties = Math.Max(o1.MinProperties, o2.MinProperties),
                    MaxProperties = OptMinI(o1.MaxProperties, o2.MaxProperties),
                });
                break;
            }
            default:
                //TODO: get types for error message
                merged = Schema.Unsat("incompatible types");
                break;
        }
        return Normalize(merged, ctx);
    }

    private static bool IsVerifiablyDisjointFrom(Schema self, Schema other, Context ctx)
    {
        switch (self, other)
        {
            case (Schema.Unsatisfiable, _):
            case (_, Schema.Unsatisfiable):
                return true;
            case (Schema.Any, _):
            case (_, Schema.Any):
                return false;
            case (Schema.Ref, _):
            case (_, Schema.Ref):
                return false; // TODO: could resolve
            case (Schema.Boolean b1, Schema.Boolean b2):
                return b1.Value.HasValue && b2.Value.HasValue && b1.Value != b2.Value;
            case (Schema.AnyOf a, _):
                return a.Options.All(opt => IsVerifiablyDisjointFrom(opt, other, ctx));
            case (_, Schema.AnyOf a):
                return a.Options.All(opt => IsVerifiablyDisjointFrom(self, opt, ctx));
            case (Schema.OneOf a, _):
                return a.Options.All(opt => IsVerifiablyDisjointFrom(opt, other, ctx));
            case (_, Schema.OneOf a):
                return a.Options.All(opt => IsVerifiablyDisjointFrom(self, opt, ctx));
            // TODO: could actually compile the regexes and check for overlap
            case (Schema.String { S.Regex: RegexAst.Literal lit1 }, Schema.String { S.Regex: RegexAst.Literal lit2 }):
                return lit1.S != lit2.S;
            case (Schema.Object o1, Schema.Object o2):
            {
                var union = new List<string>(o1.O.Required);
                foreach (var r in o2.O.Required)
                {
                    if (!union.Contains(r)) union.Add(r);
                }
                return union.Any(key =>
                {
                    Schema prop1, prop2;
                    try
                    {
                        prop1 = ctx.PropertySchema(o1.O, key);
                    }
                    catch (LLGuidanceException)
                    {
                        prop1 = Schema.Any.Instance;
                    }
                    try
                    {
                        prop2 = ctx.PropertySchema(o2.O, key);
                    }
                    catch (LLGuidanceException)
                    {
                        prop2 = Schema.Any.Instance;
                    }
                    return IsVerifiablyDisjointFrom(prop1, prop2, ctx);
                });
            }
            default:
                // Except for in the cases above, it should suffice to check that the types are different
                return self.GetType() != other.GetType();
        }
    }

    private static Schema Apply(Schema self, string k, JsonNode? v, Context ctx)
    {
        var result = self;
        switch (k)
        {
            case "const":
                result = Intersect(result, CompileConst(v), ctx, 0);
                break;
            case "enum":
            {
                if (v is not JsonArray instances) throw new LLGuidanceException("enum must be an array");
                var options = instances.Select(CompileConst).ToList();
                result = Intersect(result, new Schema.AnyOf(options), ctx, 0);
                break;
            }
            case "allOf":
            {
                if (v is not JsonArray allOf) throw new LLGuidanceException("allOf must be an array");
                foreach (var value in allOf)
                {
                    var schema = CompileResource(ctx, ctx.AsResourceRef(value));
                    result = Intersect(result, schema, ctx, 0);
                }
                break;
            }
            case "anyOf":
            {
                if (v is not JsonArray anyOf) throw new LLGuidanceException("anyOf must be an array");
                var options = anyOf.Select(value => CompileResource(ctx, ctx.AsResourceRef(value))).ToList();
                result = Intersect(result, new Schema.AnyOf(options), ctx, 0);
                break;
            }
            case "oneOf":
            {
                if (v is not JsonArray oneOf) throw new LLGuidanceException("oneOf must be an array");
                var options = oneOf.Select(value => CompileResource(ctx, ctx.AsResourceRef(value))).ToList();
                result = Intersect(result, new Schema.OneOf(options), ctx, 0);
                break;
            }
            case "$ref":
            {
                var reference = JsonUtil.AsStr(v) ?? throw new LLGuidanceException($"$ref must be a string, got {LimitedStr(v)}");
                var uri = ctx.NormalizeRef(reference);
                if (result is Schema.Any)
                {
                    DefineRef(ctx, uri);
                    result = new Schema.Ref(uri);
                }
                else
                {
                    result = IntersectRef(ctx, uri, result, false, 0);
                }
                break;
            }
            default:
                throw new LLGuidanceException($"Unknown applicator: {k}");
        }
        return result;
    }

    public static BuiltSchema BuildSchema(JsonNode? contents, JsonCompileOptions options)
    {
        if (JsonUtil.AsBool(contents) is { } b) return BuiltSchema.Simple(b ? Schema.Any.Instance : Schema.FalseSchema());

        var preCtx = new PreContext(contents);
        var ctx = Context.New(preCtx);
        ctx.Options.Lenient = options.Lenient;

        var rootResource = ctx.LookupResource(preCtx.BaseUri);
        var schema = CompileResource(ctx, rootResource);
        return ctx.IntoResult(schema);
    }

    private static Schema CompileResource(Context ctx, ResourceRef resource)
    {
        var ctx2 = ctx.InSubresource(resource);
        return CompileContents(ctx2, resource.Contents);
    }

    private static Schema CompileContents(Context ctx, JsonNode? contents) => Normalize(CompileContentsInner(ctx, contents), ctx);

    private static Schema CompileContentsInner(Context ctx, JsonNode? contents)
    {
        if (JsonUtil.AsBool(contents) is { } b) return b ? Schema.Any.Instance : Schema.FalseSchema();
        // TODO: validate against metaschema & check for unimplemented keys
        if (contents is not JsonObject schemadict) throw new LLGuidanceException("schema must be an object or boolean");
        return CompileContentsMap(ctx, schemadict);
    }

    private static Schema CompileContentsMap(Context ctx, JsonObject schemadict)
    {
        ctx.Increment();

        // We don't need to compile the schema if it's just meta and annotations
        if (schemadict.All(kv => META_AND_ANNOTATIONS.Contains(kv.Key) || !ctx.Draft.IsKnownKeyword(kv.Key))) return Schema.Any.Instance;

        // Check for unimplemented keys and bail if any are found
        var unimplementedKeys = schemadict.Select(kv => kv.Key).Where(k => !ctx.IsValidKeyword(k)).ToList();
        if (unimplementedKeys.Count != 0)
        {
            // ensure consistent order for tests
            unimplementedKeys.Sort(string.CompareOrdinal);
            var msg = $"Unimplemented keys: [{string.Join(", ", unimplementedKeys.Select(RustFmt.DebugStr))}]";
            if (ctx.Options.Lenient) ctx.RecordWarning(msg);
            else throw new LLGuidanceException(msg);
        }

        JsonObject? dummyProperties = null;
        if (schemadict.TryGetPropertyValue("properties", out var props))
        {
            if (props is not JsonObject po) throw new LLGuidanceException("properties must be an object");
            dummyProperties = new JsonObject();
            foreach (var (k, _) in po) dummyProperties[k] = true;
        }
        JsonArray? dummyPrefixItems = null;
        if (schemadict.TryGetPropertyValue("prefixItems", out var pi))
        {
            if (pi is not JsonArray pa) throw new LLGuidanceException("prefixItems must be an array");
            dummyPrefixItems = [];
            foreach (var _ in pa) dummyPrefixItems.Add(true);
        }

        Schema result = Schema.Any.Instance;
        var current = new Dictionary<string, JsonNode?>(StringComparer.Ordinal);
        string[] inPlaceApplicatorKwds = ["const", "enum", "allOf", "anyOf", "oneOf", "$ref"];
        foreach (var (k, v) in schemadict)
        {
            if (inPlaceApplicatorKwds.Contains(k))
            {
                if (current.Count != 0)
                {
                    // Make sure we always give type information to ensure we get the smallest union we can
                    if (schemadict.TryGetPropertyValue("type", out var types)) current["type"] = types;
                    var currentSchema = CompileContentsSimple(ctx, current);
                    current = new Dictionary<string, JsonNode?>(StringComparer.Ordinal);
                    result = Intersect(result, currentSchema, ctx, 0);
                }
                // Finally apply the applicator
                result = Apply(result, k, v, ctx);
            }
            else if (!META_AND_ANNOTATIONS.Contains(k))
            {
                current[k] = v;
                // additionalProperties needs to know about properties: insert a dummy version of properties into
                // current (not the real deal, as we don't want to intersect it out of order)
                if (k == "additionalProperties" && !current.ContainsKey("properties") && dummyProperties != null)
                    current["properties"] = dummyProperties;
                // items needs to know about prefixItems
                if (k == "items" && !current.ContainsKey("prefixItems") && dummyPrefixItems != null) current["prefixItems"] = dummyPrefixItems;
            }
        }
        if (current.Count != 0)
        {
            if (schemadict.TryGetPropertyValue("type", out var types)) current["type"] = types;
            var currentSchema = CompileContentsSimple(ctx, current);
            result = Intersect(result, currentSchema, ctx, 0);
        }
        return result;
    }

    private static Schema CompileContentsSimple(Context ctx, Dictionary<string, JsonNode?> schemadict)
    {
        if (schemadict.Count == 0) return Schema.Any.Instance;
        if (!schemadict.TryGetValue("type", out var types)) return CompileTypes(ctx, TYPES, schemadict);
        if (JsonUtil.AsStr(types) is { } tp) return CompileType(ctx, tp, schemadict);
        if (types is JsonArray arr)
        {
            var options = arr.Select(t => JsonUtil.AsStr(t) ?? throw new LLGuidanceException("type must be a string")).ToList();
            return CompileTypes(ctx, options, schemadict);
        }
        throw new LLGuidanceException("type must be a string or array of strings");
    }

    private static void DefineRef(Context ctx, string refUri)
    {
        if (!ctx.BeenSeen(refUri))
        {
            ctx.MarkSeen(refUri);
            var resource = ctx.LookupResource(refUri);
            var resolvedSchema = CompileResource(ctx, resource);
            ctx.InsertRef(refUri, resolvedSchema);
        }
    }

    /// <summary>Merge pattern properties from two object schemas during intersection.</summary>
    private static OrderedDictionary<string, Schema> IntersectPatternProperties(OrderedDictionary<string, Schema> o1Pp,
        OrderedDictionary<string, Schema> o2Pp, Schema? o1Ap, Schema? o2Ap, Context ctx, int stackLevel)
    {
        var result = new OrderedDictionary<string, Schema>(StringComparer.Ordinal);
        // When a pattern exists only on one side, properties matching it are "additional" from the other side's
        // perspective and must be intersected with that side's additionalProperties.
        var o2Remaining = new OrderedDictionary<string, Schema>(o2Pp, StringComparer.Ordinal);
        foreach (var (key, prop1) in o1Pp)
        {
            if (o2Remaining.Remove(key, out var prop2)) result[key] = Intersect(prop1, prop2, ctx, stackLevel + 1);
            else if (o2Ap != null) result[key] = Intersect(prop1, o2Ap, ctx, stackLevel + 1);
            else result[key] = prop1;
        }
        foreach (var (key, prop2) in o2Remaining)
        {
            result[key] = o1Ap != null ? Intersect(prop2, o1Ap, ctx, stackLevel + 1) : prop2;
        }
        var keys = result.Keys.ToList();
        if (keys.Count != 0) ctx.CheckDisjointPatternProperties(keys);
        return result;
    }

    private static Schema IntersectRef(Context ctx, string refUri, Schema schema, bool refFirst, int stackLevel)
    {
        DefineRef(ctx, refUri);
        // The ref might not have been defined if we're in a recursive loop and every ref in the loop has a sibling key.
        var resolvedSchema = ctx.GetRefCloned(refUri) ??
                             throw new LLGuidanceException($"circular references with sibling keys are not supported: {refUri}");
        return refFirst ? Intersect(resolvedSchema, schema, ctx, stackLevel + 1) : Intersect(schema, resolvedSchema, ctx, stackLevel + 1);
    }

    private static Schema CompileConst(JsonNode? instance)
    {
        switch (instance)
        {
            case null:
                return Schema.Null.Instance;
            case JsonObject mapping:
            {
                var properties = new OrderedDictionary<string, Schema>(StringComparer.Ordinal);
                foreach (var (k, v) in mapping) properties[k] = CompileConst(v);
                return new Schema.Object(new ObjectSchema
                {
                    Properties = properties,
                    AdditionalProperties = Schema.FalseSchema(),
                    Required = [.. properties.Keys],
                });
            }
            case JsonArray items:
            {
                var prefixItems = items.Select(CompileConst).ToList();
                return new Schema.Array(new ArraySchema
                {
                    MinItems = prefixItems.Count,
                    MaxItems = prefixItems.Count,
                    PrefixItems = prefixItems,
                    Items = Schema.FalseSchema(),
                });
            }
        }
        if (JsonUtil.IsNull(instance)) return Schema.Null.Instance;
        if (JsonUtil.AsBool(instance) is { } b) return new Schema.Boolean(b);
        if (JsonUtil.AsNumber(instance) is { } n)
        {
            var value = n.AsF64;
            return new Schema.Number(new NumberSchema { Minimum = value, Maximum = value, Integer = n.AsI64.HasValue });
        }
        if (JsonUtil.AsStr(instance) is { } s) return new Schema.String(new StringSchema { MinLength = 0, MaxLength = null, Regex = new RegexAst.Literal(s) });
        throw new LLGuidanceException("unexpected JSON value");
    }

    private static Schema CompileTypes(Context ctx, IReadOnlyList<string> types, Dictionary<string, JsonNode?> schema)
    {
        var options = new List<Schema>();
        foreach (var tp in types) options.Add(CompileType(ctx, tp, schema));
        return options.Count == 1 ? options[0] : new Schema.AnyOf(options);
    }

    private static Schema CompileType(Context ctx, string tp, Dictionary<string, JsonNode?> schema)
    {
        ctx.Increment();
        return tp switch
        {
            "null" => Schema.Null.Instance,
            "boolean" => new Schema.Boolean(null),
            "number" or "integer" => CompileNumeric(schema, tp == "integer"),
            "string" => CompileString(ctx, schema),
            "array" => CompileArray(ctx, schema),
            "object" => CompileObject(ctx, schema),
            _ => throw new LLGuidanceException($"Invalid type: {tp}"),
        };
    }

    private static double? GetF64(Dictionary<string, JsonNode?> schema, string name)
    {
        if (!schema.TryGetValue(name, out var val)) return null;
        return JsonUtil.AsF64(val) ?? throw new LLGuidanceException($"Expected f64 for '{name}', got {LimitedStr(val)}");
    }

    private static Schema CompileNumeric(Dictionary<string, JsonNode?> schema, bool integer)
    {
        var minimum = GetF64(schema, "minimum");
        var maximum = GetF64(schema, "maximum");
        // TODO: actually use ctx.draft to determine which style of exclusiveMinimum/Maximum to use
        double? Excl(string name, double? inclusive)
        {
            if (!schema.TryGetValue(name, out var v)) return null;
            switch (JsonUtil.AsBool(v))
            {
                // Draft4-style boolean values
                case false: return null;
                case true: return inclusive;
            }
            // Draft2020-12-style numeric values
            return JsonUtil.AsF64(v) ?? throw new LLGuidanceException($"Expected f64 for '{name}', got {LimitedStr(v)}");
        }
        var exclusiveMinimum = Excl("exclusiveMinimum", minimum);
        var exclusiveMaximum = Excl("exclusiveMaximum", maximum);
        JsonDecimal? multipleOf = null;
        if (schema.TryGetValue("multipleOf", out var mv))
        {
            var f = JsonUtil.AsF64(mv) ?? throw new LLGuidanceException($"Expected f64 for 'multipleOf', got {LimitedStr(mv)}");
            // Can discard the sign of f
            multipleOf = JsonDecimal.TryFrom(Math.Abs(f));
        }
        return new Schema.Number(new NumberSchema
        {
            Minimum = minimum,
            Maximum = maximum,
            ExclusiveMinimum = exclusiveMinimum,
            ExclusiveMaximum = exclusiveMaximum,
            Integer = integer,
            MultipleOf = multipleOf,
        });
    }

    private static Schema CompileString(Context ctx, Dictionary<string, JsonNode?> schema)
    {
        var minLength = GetUsize(schema, "minLength") ?? 0;
        var maxLength = GetUsize(schema, "maxLength");

        RegexAst? patternRx = null;
        if (schema.TryGetValue("pattern", out var pattern))
        {
            var s = JsonUtil.AsStr(pattern) ?? throw new LLGuidanceException($"Expected string for 'pattern', got {LimitedStr(pattern)}");
            patternRx = new RegexAst.SearchRegex(RegexRewrite.RegexToLark(s, "dw"));
        }
        RegexAst? formatRx = null;
        if (schema.TryGetValue("format", out var format))
        {
            var key = JsonUtil.AsStr(format) ?? throw new LLGuidanceException($"Expected string for 'format', got {LimitedStr(format)}");
            if (Formats.LookupFormat(key) is { } fmt)
            {
                formatRx = new RegexAst.Regex(fmt);
            }
            else
            {
                var msg = $"Unknown format: {key}";
                if (ctx.Options.Lenient) ctx.RecordWarning(msg);
                else throw new LLGuidanceException(msg);
            }
        }
        RegexAst? regex = (patternRx, formatRx) switch
        {
            (null, null) => null,
            (null, { } f) => f,
            ({ } p, null) => p,
            ({ } p, { } f) => new RegexAst.And([p, f]),
        };
        return new Schema.String(new StringSchema { MinLength = minLength, MaxLength = maxLength, Regex = regex });
    }

    private static Schema CompileArray(Context ctx, Dictionary<string, JsonNode?> schema)
    {
        var minItems = GetUsize(schema, "minItems") ?? 0;
        var maxItems = GetUsize(schema, "maxItems");
        var hasPrefix = schema.TryGetValue("prefixItems", out var prefixItems0);
        var hasItems = schema.TryGetValue("items", out var items0);
        var hasAdditional = schema.TryGetValue("additionalItems", out var additionalItems);

        bool havePrefix, haveItems;
        JsonNode? prefixItems, items;
        // Note that draft detection falls back to Draft202012 if the draft is unknown, so relax the draft constraint
        // a bit and assume we're in an old draft if additionalItems is present or items is an array
        if (ctx.Draft <= Draft.Draft201909 || hasAdditional || (hasItems && items0 is JsonArray))
        {
            if (hasItems && items0 is JsonArray)
            {
                // Treat array items as prefixItems and additionalItems as items in draft 2019-09 and earlier
                (havePrefix, prefixItems, haveItems, items) = (true, items0, hasAdditional, additionalItems);
            }
            else
            {
                // items is treated as items, and additionalItems is ignored if items is not an array (or is missing)
                (havePrefix, prefixItems, haveItems, items) = (false, null, hasItems, items0);
            }
        }
        else
        {
            (havePrefix, prefixItems, haveItems, items) = (hasPrefix, prefixItems0, hasItems, items0);
        }

        var prefix = new List<Schema>();
        if (havePrefix)
        {
            if (prefixItems is not JsonArray pa) throw new LLGuidanceException($"Expected array for 'prefixItems', got {LimitedStr(prefixItems)}");
            foreach (var item in pa) prefix.Add(CompileResource(ctx, ctx.AsResourceRef(item)));
        }
        Schema? itemsSchema = haveItems ? CompileResource(ctx, ctx.AsResourceRef(items)) : null;
        return new Schema.Array(new ArraySchema { MinItems = minItems, MaxItems = maxItems, PrefixItems = prefix, Items = itemsSchema });
    }

    private static OrderedDictionary<string, Schema> CompilePropMap(Context ctx, string lbl, bool has, JsonNode? propMap)
    {
        var r = new OrderedDictionary<string, Schema>(StringComparer.Ordinal);
        if (!has) return r;
        if (propMap is not JsonObject o) throw new LLGuidanceException($"Expected object for '{lbl}', got {LimitedStr(propMap)}");
        foreach (var (k, v) in o) r[k] = CompileResource(ctx, ctx.AsResourceRef(v));
        return r;
    }

    private static int? GetUsize(Dictionary<string, JsonNode?> schema, string name)
    {
        if (!schema.TryGetValue(name, out var val)) return null;
        if (JsonUtil.AsU64(val) is { } u) return (int)Math.Min(u, int.MaxValue);
        throw new LLGuidanceException($"Expected positive integer for '{name}', got {LimitedStr(val)}");
    }

    private static Schema CompileObject(Context ctx, Dictionary<string, JsonNode?> schema)
    {
        var hasProps = schema.TryGetValue("properties", out var properties0);
        var hasPatterns = schema.TryGetValue("patternProperties", out var patternProperties0);
        var hasAdditional = schema.TryGetValue("additionalProperties", out var additionalProperties0);
        var hasRequired = schema.TryGetValue("required", out var required0);
        var minProperties = GetUsize(schema, "minProperties") ?? 0;
        var maxProperties = GetUsize(schema, "maxProperties");

        var properties = CompilePropMap(ctx, "properties", hasProps, properties0);
        var patternProperties = CompilePropMap(ctx, "patternProperties", hasPatterns, patternProperties0);
        ctx.CheckDisjointPatternProperties(patternProperties.Keys.ToList());

        // Per JSON Schema spec, a named property must validate against BOTH its properties schema AND any matching
        // patternProperties schema (gen_json_object excludes named properties from pattern property regexes).
        if (patternProperties.Count != 0)
        {
            foreach (var name in properties.Keys.ToList())
            {
                foreach (var (pattern, patSchema) in patternProperties)
                {
                    if (ctx.PropertySchemaMatches(pattern, name))
                    {
                        properties[name] = Intersect(properties[name], patSchema, ctx, 0);
                        break; // patterns are disjoint, at most one match
                    }
                }
            }
        }

        Schema? additional = hasAdditional ? CompileResource(ctx, ctx.AsResourceRef(additionalProperties0)) : null;
        var required = new List<string>();
        if (hasRequired)
        {
            if (required0 is not JsonArray ra) throw new LLGuidanceException($"Expected array for 'required', got {LimitedStr(required0)}");
            foreach (var item in ra)
            {
                var s = JsonUtil.AsStr(item) ?? throw new LLGuidanceException($"Expected string for 'required' item, got {LimitedStr(item)}");
                if (!required.Contains(s)) required.Add(s);
            }
        }

        return MkObjectSchema(new ObjectSchema
        {
            Properties = properties,
            PatternProperties = patternProperties,
            AdditionalProperties = additional,
            Required = required,
            MinProperties = minProperties,
            MaxProperties = maxProperties,
        });
    }

    private static Schema MkObjectSchema(ObjectSchema obj)
    {
        if (obj.MaxProperties is { } max && obj.MinProperties > max) return Schema.Unsat("minProperties > maxProperties");
        if (obj.Required.Count > (obj.MaxProperties ?? int.MaxValue)) return Schema.Unsat("required > maxProperties");
        return new Schema.Object(obj);
    }
}
