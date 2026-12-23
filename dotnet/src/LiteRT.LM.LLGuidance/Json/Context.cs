// Port of llguidance-1.9.1/src/json/context_ref.rs and json/shared_context.rs (Context, PreContext, SharedContext,
// PatternPropertyCache, BuiltSchema), with a C# replacement for the parts of the `referencing` crate (0.29) they use.
//
// Port note: `referencing` (registry of JSON-schema resources, draft detection, URI resolution, $id / $anchor / JSON
// pointer lookup) is replaced by a small implementation here: resources are found by walking the document's
// subschema keywords for $id / id; $anchor (and draft 4-7 "#name" ids) register anchors; $ref values found while
// walking are checked eagerly (resolved against the root base URI, like the crate's registry crawl) so that external
// references fail at construction with referencing's message. The default retriever never fetches anything. Error
// messages are referencing's ("Pointer '...' does not exist", "Anchor '...' does not exist", "Resource '...' is not
// present in a registry and retrieving it failed: Default retriever does not fetch resources", ...).

using System.Text;
using System.Text.Json.Nodes;
using LiteRT.LM.LLGuidance.Derivre;

namespace LiteRT.LM.LLGuidance.Json;

public enum Draft { Draft4 = 4, Draft6 = 6, Draft7 = 7, Draft201909 = 201909, Draft202012 = 202012 }

internal static class DraftExt
{
    private static readonly string[] Common4 =
    [
        "$ref", "$schema", "additionalItems", "additionalProperties", "allOf", "anyOf", "default", "definitions",
        "dependencies", "description", "enum", "exclusiveMaximum", "exclusiveMinimum", "format", "items", "maxItems",
        "maxLength", "maxProperties", "maximum", "minItems", "minLength", "minProperties", "minimum", "multipleOf", "not",
        "oneOf", "pattern", "patternProperties", "properties", "required", "title", "type", "uniqueItems",
    ];

    private static readonly HashSet<string> K4 = [.. Common4, "id"];
    private static readonly HashSet<string> K6 = [.. Common4, "$id", "const", "contains", "examples", "propertyNames"];
    private static readonly HashSet<string> K7 =
        [.. K6, "$comment", "if", "then", "else", "contentEncoding", "contentMediaType", "readOnly", "writeOnly"];
    private static readonly HashSet<string> K201909 =
    [
        .. K7, "$anchor", "$defs", "$recursiveAnchor", "$recursiveRef", "$vocabulary", "dependentRequired", "dependentSchemas",
        "maxContains", "minContains", "unevaluatedItems", "unevaluatedProperties", "deprecated", "contentSchema",
    ];
    private static readonly HashSet<string> K202012 =
        [.. K201909.Where(k => k is not ("$recursiveAnchor" or "$recursiveRef")), "$dynamicAnchor", "$dynamicRef", "prefixItems"];

    public static bool IsKnownKeyword(this Draft d, string k) => d switch
    {
        Draft.Draft4 => K4.Contains(k),
        Draft.Draft6 => K6.Contains(k),
        Draft.Draft7 => K7.Contains(k),
        Draft.Draft201909 => K201909.Contains(k),
        _ => K202012.Contains(k),
    };

    /// <summary>Draft from "$schema" (Rust <c>Draft::detect</c>): null when unknown, the default when absent.</summary>
    public static Draft? Detect(this Draft self, JsonNode? contents)
    {
        if (contents is not JsonObject o || JsonUtil.AsStr(o["$schema"]) is not { } s) return self;
        var t = s.TrimEnd('#');
        return t switch
        {
            "http://json-schema.org/draft-04/schema" => Draft.Draft4,
            "http://json-schema.org/draft-06/schema" => Draft.Draft6,
            "http://json-schema.org/draft-07/schema" => Draft.Draft7,
            "https://json-schema.org/draft/2019-09/schema" => Draft.Draft201909,
            "https://json-schema.org/draft/2020-12/schema" => Draft.Draft202012,
            _ => null,
        };
    }

    public static string? IdOf(this Draft d, JsonNode? contents)
    {
        if (contents is not JsonObject o) return null;
        var id = JsonUtil.AsStr(d == Draft.Draft4 ? o["id"] : o["$id"]);
        if (id == null) return null;
        // draft 4-7 "#name" ids are anchors, not resource ids
        if (d <= Draft.Draft7 && id.StartsWith('#')) return null;
        return id;
    }
}

/// <summary>A JSON-schema document with its draft (referencing's ResourceRef).</summary>
internal readonly record struct ResourceRef(JsonNode? Contents, Draft Draft);

/// <summary>RFC 3986 reference resolution and normalization (the subset referencing / fluent_uri use here).</summary>
internal static class UriUtil
{
    public static (string? Scheme, string? Authority, string Path, string? Query, string? Fragment) Split(string s)
    {
        string? fragment = null, query = null, scheme = null, authority = null;
        var h = s.IndexOf('#');
        if (h >= 0)
        {
            fragment = s[(h + 1)..];
            s = s[..h];
        }
        var q = s.IndexOf('?');
        if (q >= 0)
        {
            query = s[(q + 1)..];
            s = s[..q];
        }
        var c = s.IndexOf(':');
        var sl = s.IndexOf('/');
        if (c > 0 && (sl < 0 || c < sl) && char.IsAsciiLetter(s[0]) && s[..c].All(ch => char.IsAsciiLetterOrDigit(ch) || ch is '+' or '-' or '.'))
        {
            scheme = s[..c];
            s = s[(c + 1)..];
        }
        if (s.StartsWith("//", StringComparison.Ordinal))
        {
            var e = s.IndexOf('/', 2);
            authority = e < 0 ? s[2..] : s[2..e];
            s = e < 0 ? "" : s[e..];
        }
        return (scheme, authority, s, query, fragment);
    }

    private static string RemoveDotSegments(string path)
    {
        var input = path;
        var output = new List<string>();
        var segs = input.Split('/');
        var abs = input.StartsWith('/');
        for (var i = abs ? 1 : 0; i < segs.Length; i++)
        {
            var seg = segs[i];
            if (seg == ".")
            {
                if (i == segs.Length - 1) output.Add("");
                continue;
            }
            if (seg == "..")
            {
                if (output.Count > 0) output.RemoveAt(output.Count - 1);
                if (i == segs.Length - 1) output.Add("");
                continue;
            }
            output.Add(seg);
        }
        return (abs ? "/" : "") + string.Join("/", output);
    }

    public static string Join(string? scheme, string? authority, string path, string? query, string? fragment)
    {
        var sb = new StringBuilder();
        if (scheme != null) sb.Append(scheme).Append(':');
        if (authority != null) sb.Append("//").Append(authority);
        sb.Append(path);
        if (query != null) sb.Append('?').Append(query);
        if (fragment != null) sb.Append('#').Append(fragment);
        return sb.ToString();
    }

    public static string Resolve(string baseUri, string reference)
    {
        var (bs, ba, bp, bq, _) = Split(baseUri);
        var (rs, ra, rp, rq, rf) = Split(reference);
        string? ts, ta, tq;
        string tp;
        if (rs != null)
        {
            ts = rs;
            ta = ra;
            tp = RemoveDotSegments(rp);
            tq = rq;
        }
        else
        {
            if (ra != null)
            {
                ta = ra;
                tp = RemoveDotSegments(rp);
                tq = rq;
            }
            else
            {
                if (rp.Length == 0)
                {
                    tp = bp;
                    tq = rq ?? bq;
                }
                else
                {
                    if (rp.StartsWith('/'))
                    {
                        tp = RemoveDotSegments(rp);
                    }
                    else
                    {
                        string merged;
                        if (ba != null && bp.Length == 0) merged = "/" + rp;
                        else
                        {
                            var i = bp.LastIndexOf('/');
                            merged = (i >= 0 ? bp[..(i + 1)] : "") + rp;
                        }
                        tp = RemoveDotSegments(merged);
                    }
                    tq = rq;
                }
                ta = ba;
            }
            ts = bs;
        }
        return Normalize(Join(ts, ta, tp, tq, rf));
    }

    /// <summary>fluent_uri's normalize: lowercase scheme / host, uppercase percent-encodings, decode unreserved.</summary>
    public static string Normalize(string uri)
    {
        var (s, a, p, q, f) = Split(uri);
        return Join(s?.ToLowerInvariant(), a?.ToLowerInvariant(), NormPct(p), q == null ? null : NormPct(q), f == null ? null : NormPct(f));
    }

    private static string NormPct(string s)
    {
        if (!s.Contains('%')) return s;
        var sb = new StringBuilder();
        for (var i = 0; i < s.Length; i++)
        {
            if (s[i] == '%' && i + 2 < s.Length && Uri.IsHexDigit(s[i + 1]) && Uri.IsHexDigit(s[i + 2]))
            {
                var v = Convert.ToInt32(s.Substring(i + 1, 2), 16);
                var ch = (char)v;
                if (char.IsAsciiLetterOrDigit(ch) || ch is '-' or '.' or '_' or '~') sb.Append(ch);
                else sb.Append('%').Append(s.Substring(i + 1, 2).ToUpperInvariant());
                i += 2;
            }
            else
            {
                sb.Append(s[i]);
            }
        }
        return sb.ToString();
    }

    public static string WithoutFragment(string uri)
    {
        var h = uri.IndexOf('#');
        return h < 0 ? uri : uri[..h];
    }

    public static string PercentDecode(string s)
    {
        if (!s.Contains('%')) return s;
        var bytes = new List<byte>();
        for (var i = 0; i < s.Length; i++)
        {
            if (s[i] == '%' && i + 2 < s.Length && Uri.IsHexDigit(s[i + 1]) && Uri.IsHexDigit(s[i + 2]))
            {
                bytes.Add(Convert.ToByte(s.Substring(i + 1, 2), 16));
                i += 2;
            }
            else
            {
                bytes.AddRange(Encoding.UTF8.GetBytes(s[i].ToString()));
            }
        }
        return Encoding.UTF8.GetString(bytes.ToArray());
    }
}

internal sealed class Registry
{
    private sealed class Resource(JsonNode? contents, Draft draft)
    {
        public JsonNode? Contents { get; } = contents;
        public Draft Draft { get; } = draft;
        public Dictionary<string, JsonNode?> Anchors { get; } = [];
    }

    private readonly Dictionary<string, Resource> _resources = [];
    private readonly List<(string Base, string Ref)> _refs = [];

    private static readonly string[] SchemaMapKeys = ["properties", "patternProperties", "$defs", "definitions", "dependentSchemas"];
    private static readonly string[] SchemaKeys =
    [
        "additionalProperties", "additionalItems", "not", "if", "then", "else", "contains", "propertyNames",
        "unevaluatedItems", "unevaluatedProperties", "contentSchema",
    ];
    private static readonly string[] SchemaArrayKeys = ["allOf", "anyOf", "oneOf", "prefixItems"];

    private static string Unretrievable(string uri) =>
        $"Resource '{uri}' is not present in a registry and retrieving it failed: Default retriever does not fetch resources";

    public Registry(string baseUri, JsonNode? contents, Draft draft)
    {
        _rootBase = UriUtil.WithoutFragment(baseUri);
        var root = new Resource(contents, draft);
        _resources[UriUtil.WithoutFragment(baseUri)] = root;
        Crawl(contents, draft, root, UriUtil.WithoutFragment(baseUri), true);
        // eager retrieval of external references (referencing's registry crawl)
        foreach (var (b, r) in _refs)
        {
            var uri = UriUtil.WithoutFragment(UriUtil.Resolve(b, r));
            if (!_resources.ContainsKey(uri)) throw new LLGuidanceException(Unretrievable(uri));
        }
    }

    private void Crawl(JsonNode? node, Draft draft, Resource resource, string baseUri, bool isRoot)
    {
        if (node is not JsonObject o) return;
        if (JsonUtil.AsStr(o["$schema"]) is not null && !isRoot)
        {
            // nested $schema switches the draft (unknown ones keep the current draft)
            draft = draft.Detect(o) ?? draft;
        }
        if (!isRoot && draft.IdOf(o) is { } id)
        {
            var uri = UriUtil.WithoutFragment(UriUtil.Resolve(baseUri, id));
            resource = new Resource(o, draft);
            _resources[uri] = resource;
            baseUri = uri;
        }
        if (draft >= Draft.Draft201909)
        {
            if (JsonUtil.AsStr(o["$anchor"]) is { } a) resource.Anchors[a] = o;
            if (JsonUtil.AsStr(o["$dynamicAnchor"]) is { } da) resource.Anchors[da] = o;
        }
        else if (JsonUtil.AsStr(draft == Draft.Draft4 ? o["id"] : o["$id"]) is { } lid && lid.StartsWith('#'))
        {
            resource.Anchors[lid[1..]] = o;
        }
        if (JsonUtil.AsStr(o["$ref"]) is { } r && !r.StartsWith('#')) _refs.Add((_rootBase!, r));
        foreach (var k in SchemaMapKeys)
        {
            if (o[k] is JsonObject m)
            {
                foreach (var (_, v) in m) Crawl(v, draft, resource, baseUri, false);
            }
        }
        foreach (var k in SchemaKeys) Crawl(o[k], draft, resource, baseUri, false);
        foreach (var k in SchemaArrayKeys)
        {
            if (o[k] is JsonArray a)
            {
                foreach (var v in a) Crawl(v, draft, resource, baseUri, false);
            }
        }
        if (o["items"] is JsonArray ia)
        {
            foreach (var v in ia) Crawl(v, draft, resource, baseUri, false);
        }
        else
        {
            Crawl(o["items"], draft, resource, baseUri, false);
        }
        if (o["dependencies"] is JsonObject deps)
        {
            foreach (var (_, v) in deps)
            {
                if (v is JsonObject) Crawl(v, draft, resource, baseUri, false);
            }
        }
    }

    private string? _rootBase;

    public ResourceRef Lookup(string baseUri, string reference)
    {
        var uri = UriUtil.Resolve(baseUri, reference);
        var h = uri.IndexOf('#');
        var docUri = h < 0 ? uri : uri[..h];
        var fragment = h < 0 ? "" : uri[(h + 1)..];
        if (!_resources.TryGetValue(docUri, out var res)) throw new LLGuidanceException(Unretrievable(docUri));
        if (fragment.Length == 0) return new ResourceRef(res.Contents, res.Draft);
        if (fragment.StartsWith('/'))
        {
            var pointer = UriUtil.PercentDecode(fragment);
            var cur = res.Contents;
            foreach (var seg0 in pointer[1..].Split('/'))
            {
                var seg = seg0.Replace("~1", "/").Replace("~0", "~");
                if (cur is JsonArray arr)
                {
                    if (!RustParse.TryParseInt(seg, false, 0, ulong.MaxValue, out var idx, out _))
                        throw new LLGuidanceException($"Failed to parse array index '{seg}' in pointer '{pointer}'");
                    if (idx >= arr.Count) throw new LLGuidanceException($"Pointer '{pointer}' does not exist");
                    cur = arr[(int)idx];
                }
                else if (cur is JsonObject obj && obj.TryGetPropertyValue(seg, out var next))
                {
                    cur = next;
                }
                else
                {
                    throw new LLGuidanceException($"Pointer '{pointer}' does not exist");
                }
            }
            return new ResourceRef(cur, res.Draft);
        }
        if (res.Anchors.TryGetValue(fragment, out var a)) return new ResourceRef(a, res.Draft);
        throw new LLGuidanceException($"Anchor '{fragment}' does not exist");
    }
}

internal sealed class PreContext
{
    public Registry Registry { get; }
    public Draft Draft { get; }
    public string BaseUri { get; }

    private const string DEFAULT_ROOT_URI = "json-schema:///";

    public PreContext(JsonNode? contents)
    {
        var detected = Draft.Draft202012.Detect(contents);
        Draft = detected ?? Draft.Draft202012;
        if (detected == null)
        {
            // referencing tries to retrieve an unknown meta-schema
            var s = JsonUtil.AsStr(contents!["$schema"])!;
            throw new LLGuidanceException(
                $"Resource '{UriUtil.WithoutFragment(UriUtil.Normalize(s))}' is not present in a registry and retrieving it failed: Default retriever does not fetch resources");
        }
        var id = Draft.IdOf(contents);
        BaseUri = id != null ? UriUtil.WithoutFragment(UriUtil.Resolve(DEFAULT_ROOT_URI, id)) : DEFAULT_ROOT_URI;
        Registry = new Registry(BaseUri, contents, Draft);
    }
}

internal sealed class SchemaBuilderOptions
{
    public int MaxSize = 50_000;
    public int MaxStackLevel = 128;
    public bool Lenient;

    public SchemaBuilderOptions Clone() => (SchemaBuilderOptions)MemberwiseClone();
}

internal sealed class PatternPropertyCache
{
    private const ulong CHECK_LIMIT = 10_000;
    private readonly Dictionary<string, Derivre.Regex> _inner = [];

    public bool IsMatch(string regex, string value)
    {
        var larkRegex = RegexRewrite.RegexToLark(regex, "dw");
        if (_inner.TryGetValue(larkRegex, out var cached)) return cached.IsMatch(value);
        var builder = new RegexBuilder();
        var eref = builder.MkRegexForSerach(larkRegex);
        var rx = builder.ToRegexLimited(eref, CHECK_LIMIT);
        var res = rx.IsMatch(value);
        _inner[larkRegex] = rx;
        return res;
    }

    public void CheckDisjoint(IReadOnlyList<string> regexes)
    {
        var builder = new RegexBuilder();
        var erefs = regexes.Select(r => builder.MkRegexForSerach(RegexRewrite.RegexToLark(r, "dw"))).ToList();
        for (var ai = 0; ai < erefs.Count; ai++)
        {
            for (var bi = 0; bi < erefs.Count; bi++)
            {
                if (ai >= bi) continue;
                var intersect = builder.Mk(new RegexAst.And([new RegexAst.ExprRef(erefs[ai]), new RegexAst.ExprRef(erefs[bi])]));
                Derivre.Regex rx;
                try
                {
                    rx = builder.ToRegexLimited(intersect, CHECK_LIMIT);
                }
                catch (LLGuidanceException)
                {
                    throw new LLGuidanceException(
                        $"can't determine if patternProperty regexes /{RegexRewrite.RegexToLark(regexes[ai], "")}/ and /{RegexRewrite.RegexToLark(regexes[bi], "")}/ are disjoint");
                }
                if (!rx.AlwaysEmpty())
                {
                    throw new LLGuidanceException(
                        $"patternProperty regexes /{RegexRewrite.RegexToLark(regexes[ai], "")}/ and /{RegexRewrite.RegexToLark(regexes[bi], "")}/ are not disjoint");
                }
            }
        }
    }

    public Schema PropertySchema(ObjectSchema obj, string prop)
    {
        if (obj.Properties.TryGetValue(prop, out var schema)) return schema;
        foreach (var (key, s) in obj.PatternProperties)
        {
            if (IsMatch(key, prop)) return s;
        }
        return obj.AdditionalProperties ?? Schema.Any.Instance;
    }
}

internal sealed class SharedContext
{
    public Dictionary<string, Schema> Defs = [];
    public HashSet<string> Seen = [];
    public int NCompiled;
    public List<string> PendingWarnings = [];
    public PatternPropertyCache PatternCache = new();
}

internal sealed class BuiltSchema(Schema schema, Dictionary<string, Schema> definitions, List<string> warnings, PatternPropertyCache patternCache)
{
    public Schema Schema { get; } = schema;
    public Dictionary<string, Schema> Definitions { get; } = definitions;
    public List<string> Warnings { get; } = warnings;
    public PatternPropertyCache PatternCache { get; } = patternCache;

    public static BuiltSchema Simple(Schema schema) => new(schema, [], [], new PatternPropertyCache());
}

internal sealed class Context
{
    private readonly Registry _registry;
    private readonly string _baseUri;
    public Draft Draft { get; }
    public SharedContext Shared { get; }
    public SchemaBuilderOptions Options { get; }

    private Context(Registry registry, string baseUri, Draft draft, SharedContext shared, SchemaBuilderOptions options)
    {
        _registry = registry;
        _baseUri = baseUri;
        Draft = draft;
        Shared = shared;
        Options = options;
    }

    public static Context New(PreContext pre) => new(pre.Registry, pre.BaseUri, pre.Draft, new SharedContext(), new SchemaBuilderOptions());

    public Context InSubresource(ResourceRef resource)
    {
        var baseUri = resource.Draft.IdOf(resource.Contents) is { } id ? UriUtil.WithoutFragment(UriUtil.Resolve(_baseUri, id)) : _baseUri;
        return new Context(_registry, baseUri, resource.Draft, Shared, Options.Clone());
    }

    public ResourceRef AsResourceRef(JsonNode? contents) => new(contents, Draft.Detect(contents) ?? Draft.Draft202012);

    public string NormalizeRef(string reference) => UriUtil.Resolve(_baseUri, reference);

    public ResourceRef LookupResource(string reference)
    {
        var r = _registry.Lookup(_baseUri, reference);
        return AsResourceRef(r.Contents);
    }

    // shared_context.rs
    public void InsertRef(string uri, Schema schema) => Shared.Defs[uri] = schema;

    public Schema? GetRefCloned(string uri) => Shared.Defs.TryGetValue(uri, out var s) ? s : null;

    public void MarkSeen(string uri) => Shared.Seen.Add(uri);

    public bool BeenSeen(string uri) => Shared.Seen.Contains(uri);

    public bool IsValidKeyword(string keyword) =>
        !Draft.IsKnownKeyword(keyword) || SchemaCompiler.IMPLEMENTED.Contains(keyword) || SchemaCompiler.META_AND_ANNOTATIONS.Contains(keyword);

    public void Increment()
    {
        Shared.NCompiled++;
        if (Shared.NCompiled > Options.MaxSize) throw new LLGuidanceException("schema too large");
    }

    public void RecordWarning(string msg) => Shared.PendingWarnings.Add(msg);

    public Schema PropertySchema(ObjectSchema obj, string prop) => Shared.PatternCache.PropertySchema(obj, prop);

    public bool PropertySchemaMatches(string pattern, string name) => Shared.PatternCache.IsMatch(pattern, name);

    public void CheckDisjointPatternProperties(IReadOnlyList<string> regexes) => Shared.PatternCache.CheckDisjoint(regexes);

    public BuiltSchema IntoResult(Schema schema)
    {
        var r = new BuiltSchema(schema, Shared.Defs, Shared.PendingWarnings, Shared.PatternCache);
        Shared.Defs = [];
        Shared.PendingWarnings = [];
        Shared.PatternCache = new PatternPropertyCache();
        return r;
    }
}
