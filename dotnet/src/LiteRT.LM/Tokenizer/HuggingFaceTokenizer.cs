// Port of support/tokenizer/huggingface_tokenizer.{h,cc}. Upstream links the Rust `tokenizers` crate 0.21.0 through
// mlc-ai's tokenizers-cpp shim; the port reimplements what that path uses (Tokenizer/HuggingFace/*.cs, from the crate's
// tokenizer/mod.rs and serialization.rs): encode without special tokens, decode, token <-> id, the vocabulary.
using System.Text.Json;
using LiteRT.LM.Tokenizer.HuggingFace;

namespace LiteRT.LM.Tokenizer;

/// <summary>Port of <c>litert::support::HuggingFaceTokenizer</c>: a tokenizer from a HuggingFace <c>tokenizer.json</c>.</summary>
public sealed class HuggingFaceTokenizer : Tokenizer
{
    private readonly IHfNormalizer? _normalizer;
    private readonly IHfPreTokenizer? _preTokenizer;
    private readonly IHfModel _model;
    private readonly IHfDecoder? _decoder;
    private readonly HfAddedVocabulary _added = new();
    private readonly (int MaxLength, bool Left)? _truncation;
    private readonly (int? Length, int PadToMultipleOf, int PadId, bool Left)? _padding;
    private readonly int _vocabSize;

    private HuggingFaceTokenizer(JsonElement root)
    {
        if (HfJson.String(root, "version") is string v && v != "1.0")
            throw LiteRtLmException.InvalidArgument($"Unknown tokenizer version '{v}'");
        _normalizer = root.TryGetProperty("normalizer", out var n) ? HfNormalizers.Parse(n) : null;
        _preTokenizer = root.TryGetProperty("pre_tokenizer", out var p) ? HfPreTokenizers.Parse(p) : null;
        _model = HfModels.Parse(root.GetProperty("model"));
        _decoder = root.TryGetProperty("decoder", out var d) ? HfDecoders.Parse(d) : null;
        if (root.TryGetProperty("truncation", out var t) && t.ValueKind == JsonValueKind.Object)
            _truncation = (t.GetProperty("max_length").GetInt32(), HfJson.String(t, "direction") == "Left");
        if (root.TryGetProperty("padding", out var pad) && pad.ValueKind == JsonValueKind.Object)
        {
            int? fixedLength = pad.TryGetProperty("strategy", out var st) && st.ValueKind == JsonValueKind.Object && st.TryGetProperty("Fixed", out var f)
                ? f.GetInt32() : null;
            int multiple = pad.TryGetProperty("pad_to_multiple_of", out var mo) && mo.ValueKind == JsonValueKind.Number ? mo.GetInt32() : 0;
            _padding = (fixedLength, multiple, pad.TryGetProperty("pad_id", out var pid) ? pid.GetInt32() : 0, HfJson.String(pad, "direction") == "Left");
        }
        if (root.TryGetProperty("added_tokens", out var at) && at.ValueKind == JsonValueKind.Array)
            _added.AddTokens([.. at.EnumerateArray().Select(HfAddedToken.Parse)], _model, _normalizer);
        // get_vocab_size(true): the distinct tokens of the model's and the added vocabulary.
        var all = new HashSet<string>(_model.VocabTokens, StringComparer.Ordinal);
        all.UnionWith(_added.Map.Keys);
        _vocabSize = all.Count;
    }

    /// <summary>Port of <c>CreateFromJson</c>.</summary>
    public static HuggingFaceTokenizer CreateFromJson(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            return new HuggingFaceTokenizer(doc.RootElement);
        }
        catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException)
        {
            throw LiteRtLmException.InvalidArgument($"Failed to create tokenizer from JSON. ({e.Message})");
        }
    }

    /// <summary>Port of <c>CreateFromFile</c>.</summary>
    public static HuggingFaceTokenizer CreateFromFile(string jsonPath) => CreateFromJson(File.ReadAllText(jsonPath));

    public override TokenizerType TokenizerType => TokenizerType.HuggingFace;

    public override int VocabSize => _vocabSize;

    /// <summary><c>Tokenizer::encode(text, add_special_tokens = false)</c>'s ids.</summary>
    public override int[] TextToTokenIds(string text)
    {
        var pieces = _added.ExtractAndNormalize(_normalizer, HfChars.Sanitize(text));
        _preTokenizer?.PreTokenize(pieces);
        var ids = new List<int>();
        foreach (var piece in pieces)
            if (piece.Tokens != null) ids.AddRange(piece.Tokens);
            else _model.Tokenize(piece.Text, ids);
        if (_truncation is { } tr && ids.Count > tr.MaxLength)
            ids = tr.Left ? ids[^tr.MaxLength..] : ids[..tr.MaxLength];
        if (_padding is { } pad)
        {
            int target = pad.Length ?? ids.Count;
            if (pad.PadToMultipleOf > 0 && target % pad.PadToMultipleOf != 0) target += pad.PadToMultipleOf - target % pad.PadToMultipleOf;
            if (ids.Count < target)
            {
                var fill = Enumerable.Repeat(pad.PadId, target - ids.Count);
                ids = pad.Left ? [.. fill, .. ids] : [.. ids, .. fill];
            }
        }
        return [.. ids];
    }

    public override int TokenToId(string token) =>
        _added.TokenToId(token, _model) ?? throw LiteRtLmException.NotFound($"Unknown token: {token}");

    private string? IdToToken(int id) => _added.SimpleIdToToken(id) ?? _model.IdToToken(id);

    /// <summary><c>Tokenizer::decode</c>: unknown ids are skipped; without a decoder the tokens are joined by spaces.</summary>
    public override string TokenIdsToText(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens)
    {
        var tokens = new List<string>(tokenIds.Length);
        foreach (int id in tokenIds)
        {
            if (id < 0 || IdToToken(id) is not string t) continue;
            if (skipSpecialTokens && _added.IsSpecialToken(t)) continue;
            tokens.Add(t);
        }
        return _decoder != null ? string.Concat(_decoder.DecodeChain(tokens)) : string.Join(" ", tokens);
    }

    /// <summary>Port of <c>GetTokens</c>: <c>id_to_token(i)</c> for every id below the vocabulary size ("" if none).</summary>
    public override IReadOnlyList<string> GetTokens()
    {
        var tokens = new string[_vocabSize];
        for (int i = 0; i < tokens.Length; i++) tokens[i] = IdToToken(i) ?? "";
        return tokens;
    }
}
