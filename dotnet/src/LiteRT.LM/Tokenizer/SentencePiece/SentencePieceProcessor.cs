// Port of SentencePiece src/sentencepiece_processor.{h,cc} (0.2.2, the version LiteRT-LM pins): Load,
// EncodeOptimized and DecodeOptimized (ids and pieces), the extra options (SetEncodeExtraOptions /
// SetDecodeExtraOptions: bos, eos, reverse, unk / unk_piece; ParseExtraOptions, ApplyExtraOptions), NBestEncode,
// SampleEncode, SampleEncodeAndScore, CalculateEntropy, and the piece / id accessors.
// Port notes: the SentencePieceText / NBestSentencePieceText protos (surfaces and byte offsets of the pieces) are not
// ported; NBestEncode, SampleEncode and SampleEncodeAndScore return the pieces / ids that PopulateSentencePieceText
// puts there (with the encode extra options applied to them), and the scores of the n-best and scored encodings.
// The serialized-proto and parallel encoding APIs, SetVocabulary / LoadVocabulary and the self test are not ported.
using System.Text;
using Google.Protobuf;
using Sentencepiece;
using PieceType = Sentencepiece.ModelProto.Types.SentencePiece.Types.Type;

namespace LiteRT.LM.Tokenizer.SentencePiece;

/// <summary>A SentencePiece model failed to load or to encode / decode (upstream's absl::Status errors).</summary>
public sealed class SentencePieceException(string message) : Exception(message);

/// <summary>Port of <c>sentencepiece::SentencePieceProcessor</c>.</summary>
public sealed class SentencePieceProcessor
{
    private static readonly byte[] SpaceSymbol = "\u2581"u8.ToArray();
    private static readonly byte[] DefaultUnknownSymbol = " \u2047 "u8.ToArray();
    private static readonly byte[] ReplacementCharacter = [0xEF, 0xBF, 0xBD];

    private readonly ModelProto _proto;
    private readonly ModelInterface _model;
    private readonly Normalizer _normalizer;
    private readonly Normalizer? _denormalizer;

    /// <summary>Upstream <c>ExtraOption</c>.</summary>
    private enum ExtraOption { Reverse, Bos, Eos, UnkPiece }

    private readonly List<ExtraOption> _encodeExtraOptions = [];
    private readonly List<ExtraOption> _decodeExtraOptions = [];

    // kMaxNBestSize.
    private const int MaxNBestSize = 512;

    public int UnkId { get; } = -1;
    public int BosId { get; } = -1;
    public int EosId { get; } = -1;
    public int PadId { get; } = -1;

    private SentencePieceProcessor(ModelProto proto)
    {
        _proto = proto;
        if (proto.TrainerSpec?.ByteFallback == true)
        {
            // A "\0" piece with byte fallback is treated as UNUSED (it would shadow the <0x00> byte piece).
            foreach (var sp in proto.Pieces)
                if (sp.Piece == "\0") sp.Type = PieceType.Unused;
        }
        _model = ModelInterface.Create(proto) ?? throw new SentencePieceException($"Unknown model_type: {proto.TrainerSpec?.ModelType}");
        _normalizer = new Normalizer(proto.NormalizerSpec ?? new NormalizerSpec(), proto.TrainerSpec);
        if (proto.DenormalizerSpec != null && !proto.DenormalizerSpec.PrecompiledCharsmap.IsEmpty)
            _denormalizer = new Normalizer(proto.DenormalizerSpec);
        _normalizer.SetPrefixMatcher(_model.PrefixMatcherOrNull);
        string? status = _model.Status ?? _normalizer.Status ?? _denormalizer?.Status;
        if (status != null) throw new SentencePieceException(status);
        UnkId = PieceToId(_model.UnkPiece);
        if (UnkId >= 0 && !_model.IsUnknown(UnkId)) UnkId = -1;
        BosId = PieceToId(_model.BosPiece);
        if (BosId >= 0 && !IsControl(BosId)) BosId = -1;
        EosId = PieceToId(_model.EosPiece);
        if (EosId >= 0 && !IsControl(EosId)) EosId = -1;
        PadId = PieceToId(_model.PadPiece);
        if (PadId >= 0 && !IsControl(PadId)) PadId = -1;
    }

    /// <summary>Port of <c>Load(filename)</c>.</summary>
    public static SentencePieceProcessor Load(string path) => LoadFromSerializedProto(File.ReadAllBytes(path));

    /// <summary>Port of <c>LoadFromSerializedProto</c>.</summary>
    public static SentencePieceProcessor LoadFromSerializedProto(ReadOnlySpan<byte> serialized)
    {
        ModelProto proto;
        try { proto = ModelProto.Parser.ParseFrom(serialized); }
        catch (InvalidProtocolBufferException e) { throw new SentencePieceException($"Cannot parse the model proto: {e.Message}"); }
        return new SentencePieceProcessor(proto);
    }

    /// <summary>Port of <c>Load(const ModelProto&amp;)</c> (copies the proto).</summary>
    public static SentencePieceProcessor Load(ModelProto proto) => new(proto.Clone());

    public ModelProto ModelProto => _proto;
    public int GetPieceSize() => _model.GetPieceSize();
    public int PieceToId(string piece) => _model.PieceToId(Encoding.UTF8.GetBytes(piece));
    public int PieceToId(ReadOnlySpan<byte> piece) => _model.PieceToId(piece);
    public string IdToPiece(int id) => id < 0 || id >= GetPieceSize() ? "" : Encoding.UTF8.GetString(_model.IdToPiece(id));
    public float GetScore(int id) => id < 0 || id >= GetPieceSize() ? 0.0f : _model.GetScore(id);
    public bool IsControl(int id) => id >= 0 && id < GetPieceSize() && _model.IsControl(id);
    public bool IsUnknown(int id) => id == UnkId || (id >= 0 && id < GetPieceSize() && _model.IsUnknown(id));
    public bool IsUnused(int id) => id >= 0 && id < GetPieceSize() && _model.IsUnused(id);
    public bool IsByte(int id) => id >= 0 && id < GetPieceSize() && _model.IsByte(id);

    /// <summary>Port of <c>Normalize</c>.</summary>
    public string Normalize(string input) => Encoding.UTF8.GetString(_normalizer.Normalize(Encoding.UTF8.GetBytes(input)));

    /// <summary>Port of <c>SetEncodeExtraOptions</c>: colon-separated options applied to every encoding ("bos", "eos",
    /// "reverse", "unk" / "unk_piece"), in order.</summary>
    public void SetEncodeExtraOptions(string extraOptions) => ParseExtraOptions(extraOptions, _encodeExtraOptions);

    /// <summary>Port of <c>SetDecodeExtraOptions</c>: options applied to the ids / pieces before decoding.</summary>
    public void SetDecodeExtraOptions(string extraOptions) => ParseExtraOptions(extraOptions, _decodeExtraOptions);

    // ParseExtraOptions: an invalid option fails, keeping the options before it (like upstream).
    private void ParseExtraOptions(string extraOption, List<ExtraOption> options)
    {
        options.Clear();
        if (string.IsNullOrEmpty(extraOption)) return;
        foreach (var s in extraOption.Split(':'))
        {
            ExtraOption option = s switch
            {
                "bos" => ExtraOption.Bos,
                "eos" => ExtraOption.Eos,
                "reverse" => ExtraOption.Reverse,
                "unk" or "unk_piece" => ExtraOption.UnkPiece,
                _ => throw new SentencePieceException($"[it != extra_option_map.end()] option \"{s}\" is not available."),
            };
            options.Add(option);
            if (option == ExtraOption.Bos && BosId == -1)
                throw new SentencePieceException($"[bos_id() != -1] id for `{_model.BosPiece}` is not defined.");
            if (option == ExtraOption.Eos && EosId == -1)
                throw new SentencePieceException($"[eos_id() != -1] id for `{_model.EosPiece}` is not defined.");
        }
    }

    // ApplyExtraOptions on an id / piece sequence (std::vector<int> / std::vector<std::string>): UNK_PIECE only applies
    // to SentencePieceText (Populate's output).
    private void ApplyExtraOptions<T>(List<ExtraOption> extraOptions, List<T> output, Func<int, string, T> make)
    {
        foreach (var option in extraOptions)
        {
            switch (option)
            {
                case ExtraOption.Reverse:
                    output.Reverse();
                    break;
                case ExtraOption.Eos:
                    if (EosId != -1) output.Add(make(EosId, _model.EosPiece));
                    break;
                case ExtraOption.Bos:
                    if (BosId != -1) output.Insert(0, make(BosId, _model.BosPiece));
                    break;
            }
        }
    }

    private bool HasUnkPieceOption => _encodeExtraOptions.Contains(ExtraOption.UnkPiece);

    /// <summary>Port of <c>Encode(input, std::vector&lt;int&gt;*)</c>.</summary>
    public List<int> Encode(string input) => Encode(Encoding.UTF8.GetBytes(input));

    public List<int> Encode(ReadOnlySpan<byte> input)
    {
        var ids = new List<int>();
        EncodeOptimized(input, ids, null);
        ApplyExtraOptions(_encodeExtraOptions, ids, (id, _) => id);
        return ids;
    }

    /// <summary>Port of <c>Encode(input, std::vector&lt;std::string&gt;*)</c>.</summary>
    public List<string> EncodeAsPieces(string input)
    {
        var pieces = new List<byte[]>();
        EncodeOptimized(Encoding.UTF8.GetBytes(input), null, pieces);
        ApplyExtraOptions(_encodeExtraOptions, pieces, (_, piece) => Encoding.UTF8.GetBytes(piece));
        return pieces.ConvertAll(p => Encoding.UTF8.GetString(p));
    }

    private void EncodeOptimized(ReadOnlySpan<byte> input, List<int>? ids, List<byte[]>? pieces)
    {
        if (input.IsEmpty) return;
        var normalized = _normalizer.Normalize(input);
        var result = _model.Encode(normalized);
        bool byteFallback = _model.ByteFallbackEnabled;
        bool hasUnkPiece = HasUnkPieceOption;
        bool isPrevUnk = false;
        foreach (var piece in result)
        {
            if (piece.Length == 0) throw new SentencePieceException("Empty piece is not allowed.");
            var w = normalized.AsSpan(piece.Start, piece.Length);
            int id = piece.Id;
            if (id >= 0 && id < _model.GetPieceSize() && _model.IsControl(id))
            {
                ids?.Add(id);
                pieces?.Add(w.ToArray());
                isPrevUnk = false;
                continue;
            }
            bool isUnk = IsUnknown(id);
            if (isUnk && byteFallback)
            {
                // Decomposes an unknown piece into its bytes.
                foreach (byte b in w)
                {
                    ids?.Add(_model.PieceToId(ModelInterface.ByteToPiece(b)));
                    pieces?.Add(ModelInterface.ByteToPiece(b));
                }
            }
            else if (!isPrevUnk || !isUnk)
            {
                ids?.Add(id);
                pieces?.Add(isUnk && hasUnkPiece ? Encoding.UTF8.GetBytes(_model.UnkPiece) : w.ToArray());
            }
            else if (pieces != null && !hasUnkPiece)
            {
                // Merges consecutive unknown pieces.
                pieces[^1] = [.. pieces[^1], .. w];
            }
            isPrevUnk = isUnk;
        }
    }

    // A piece of a SentencePieceText (without its surface and offsets).
    private readonly record struct TextPiece(byte[] Piece, int Id);

    /// <summary>Port of <c>PopulateSentencePieceText</c> (pieces and ids): byte fallback for unknown pieces, merged runs of
    /// unknown pieces, then the encode extra options.</summary>
    private List<TextPiece> Populate(byte[] normalized, List<EncodedPiece> result)
    {
        var spt = new List<TextPiece>();
        int consumed = 0;
        bool isPrevUnk = false;
        foreach (var p in result)
        {
            var w = normalized.AsSpan(p.Start, p.Length);
            int id = p.Id;
            if (w.IsEmpty) throw new SentencePieceException("[!w.empty()] Empty piece is not allowed.");
            bool isUnk = IsUnknown(id);
            if (IsControl(id))
            {
                // A control symbol has no source surface.
                spt.Add(new TextPiece(w.ToArray(), id));
            }
            else
            {
                if (isUnk && _model.ByteFallbackEnabled)
                {
                    // Decomposes an unknown piece into UTF-8 bytes.
                    foreach (byte b in w)
                    {
                        var piece = ModelInterface.ByteToPiece(b);
                        spt.Add(new TextPiece(piece, _model.PieceToId(piece)));
                    }
                }
                else if (isPrevUnk && isUnk)
                {
                    // Merges continuous runs of unknown pieces (still unknown).
                    spt[^1] = spt[^1] with { Piece = [.. spt[^1].Piece, .. w] };
                }
                else
                {
                    spt.Add(new TextPiece(w.ToArray(), id));
                }
                consumed += w.Length;
            }
            isPrevUnk = isUnk;
        }
        if (consumed != normalized.Length)
            throw new SentencePieceException("[(consumed) == (normalized.size())] all normalized characters are not consumed.");
        // ApplyExtraOptions(encode_extra_options_, spt).
        foreach (var option in _encodeExtraOptions)
        {
            switch (option)
            {
                case ExtraOption.Reverse:
                    spt.Reverse();
                    break;
                case ExtraOption.Eos:
                    if (EosId != -1) spt.Add(new TextPiece(Encoding.UTF8.GetBytes(_model.EosPiece), EosId));
                    break;
                case ExtraOption.Bos:
                    if (BosId != -1) spt.Insert(0, new TextPiece(Encoding.UTF8.GetBytes(_model.BosPiece), BosId));
                    break;
                case ExtraOption.UnkPiece:
                    for (int i = 0; i < spt.Count; i++)
                        if (IsUnknown(spt[i].Id)) spt[i] = spt[i] with { Piece = Encoding.UTF8.GetBytes(_model.UnkPiece) };
                    break;
            }
        }
        return spt;
    }

    private static List<int> Ids(List<TextPiece> spt) => spt.ConvertAll(p => p.Id);

    private static List<string> Pieces(List<TextPiece> spt) => spt.ConvertAll(p => Encoding.UTF8.GetString(p.Piece));

    /// <summary>Port of <c>NBestEncode(input, nbest_size, NBestSentencePieceText*)</c>: the n best segmentations (at
    /// most <paramref name="nbestSize"/>, best first) with their scores.</summary>
    private List<(List<TextPiece> Pieces, float Score)> NBestEncodeInternal(string input, int nbestSize)
    {
        if (nbestSize > MaxNBestSize)
            throw new SentencePieceException($"[(nbest_size) <= (kMaxNBestSize)] nbest_size must be nbest_size <= {MaxNBestSize}");
        var normalized = _normalizer.Normalize(Encoding.UTF8.GetBytes(input));
        if (!_model.IsNBestEncodeAvailable)
            throw new SentencePieceException("[model_->IsNBestEncodeAvailable()] NBestEncode is not available for the current model.");
        var nbests = _model.NBestEncode(normalized, nbestSize);
        if (nbests.Count == 0) throw new SentencePieceException("[!nbests.empty()] NBestEncode returns empty result.");
        return nbests.ConvertAll(r => (Populate(normalized, r.Pieces), r.Score));
    }

    /// <summary>Port of <c>NBestEncode(input, nbest_size, std::vector&lt;std::vector&lt;int&gt;&gt;*)</c>.</summary>
    public List<List<int>> NBestEncode(string input, int nbestSize) => NBestEncodeInternal(input, nbestSize).ConvertAll(r => Ids(r.Pieces));

    /// <summary>Port of <c>NBestEncode(input, nbest_size, std::vector&lt;std::vector&lt;std::string&gt;&gt;*)</c>.</summary>
    public List<List<string>> NBestEncodeAsPieces(string input, int nbestSize) => NBestEncodeInternal(input, nbestSize).ConvertAll(r => Pieces(r.Pieces));

    /// <summary>The n-best ids with their scores (the <c>score</c> of each NBestSentencePieceText entry).</summary>
    public List<(List<int> Ids, float Score)> NBestEncodeWithScores(string input, int nbestSize) =>
        NBestEncodeInternal(input, nbestSize).ConvertAll(r => (Ids(r.Pieces), r.Score));

    private static void CheckAlpha(float alpha)
    {
        if (float.IsNaN(alpha)) throw new SentencePieceException("[!std::isnan(alpha)] ");
        if (!(alpha >= 0.0f)) throw new SentencePieceException("[(alpha) >= (0.0)] ");
    }

    /// <summary>Port of <c>SampleEncode(input, nbest_size, alpha, SentencePieceText*)</c>: a segmentation sampled from
    /// the lattice (nbest_size &lt; 0, or a model without n-best: the model's own sampler with smoothing / dropout
    /// <paramref name="alpha"/>), the best one (nbest_size 0 or 1), or one of the n best, drawn with probability
    /// proportional to exp(alpha * score).</summary>
    private List<TextPiece> SampleEncodeInternal(string input, int nbestSize, float alpha)
    {
        CheckAlpha(alpha);
        if (nbestSize > MaxNBestSize)
            throw new SentencePieceException($"[(nbest_size) <= (kMaxNBestSize)] nbest_size must be nbest_size <= {MaxNBestSize}");
        var normalized = _normalizer.Normalize(Encoding.UTF8.GetBytes(input));
        if (!_model.IsNBestEncodeAvailable || nbestSize < 0)
        {
            if (!_model.IsSampleEncodeAvailable)
                throw new SentencePieceException("[model_->IsSampleEncodeAvailable()] SampleEncode is not available for the current model.");
            return Populate(normalized, _model.SampleEncode(normalized, alpha));
        }
        if (nbestSize == 1 || nbestSize == 0) return Populate(normalized, _model.Encode(normalized));
        var nbests = _model.NBestEncode(normalized, nbestSize);
        if (nbests.Count == 0) throw new SentencePieceException("[!nbests.empty()] NBestEncode returns empty result.");
        var logProbs = nbests.ConvertAll(n => (double)alpha * n.Score);
        double z = LogSum(logProbs);
        var probs = logProbs.ConvertAll(lp => Math.Exp(lp - z));
        int index = SentencePieceRandom.Discrete(SentencePieceRandom.GetRandomGenerator(), System.Runtime.InteropServices.CollectionsMarshal.AsSpan(probs));
        return Populate(normalized, nbests[index].Pieces);
    }

    // log_domain::LogSum.
    private static double LogSum(List<double> xs)
    {
        if (xs.Count == 0) return -1.0 * double.MaxValue;
        double sum = xs[0];
        for (int i = 1; i < xs.Count; i++)
        {
            double xa = sum, xb = xs[i];
            if (xa > xb) (xa, xb) = (xb, xa);
            sum = xb + Log1p(Math.Exp(xa - xb));
        }
        return sum;
    }

    // std::log1p (see UnigramLattice's port note).
    private static double Log1p(double x)
    {
        double u = 1.0 + x;
        return u == 1.0 ? x : Math.Log(u) * x / (u - 1.0);
    }

    /// <summary>Port of <c>SampleEncode(input, nbest_size, alpha, std::vector&lt;int&gt;*)</c>.</summary>
    public List<int> SampleEncode(string input, int nbestSize, float alpha) => Ids(SampleEncodeInternal(input, nbestSize, alpha));

    /// <summary>Port of <c>SampleEncode(input, nbest_size, alpha, std::vector&lt;std::string&gt;*)</c>.</summary>
    public List<string> SampleEncodeAsPieces(string input, int nbestSize, float alpha) => Pieces(SampleEncodeInternal(input, nbestSize, alpha));

    /// <summary>Port of <c>SampleEncodeAndScore(input, samples, alpha, wor, include_best, NBestSentencePieceText*)</c>:
    /// <paramref name="samples"/> sampled segmentations with their log probabilities, or, without replacement
    /// (<paramref name="wor"/>), the log of their inclusion probabilities.</summary>
    private List<(List<TextPiece> Pieces, float Score)> SampleEncodeAndScoreInternal(string input, int samples, float alpha, bool wor,
        bool includeBest)
    {
        CheckAlpha(alpha);
        if (samples < 0) throw new SentencePieceException("[(samples) >= (0)] ");
        if (samples > MaxNBestSize)
            throw new SentencePieceException($"[(samples) <= (kMaxNBestSize)] samples must be nbest_size <= {MaxNBestSize}");
        if (!_model.IsSampleEncodeAndScoreAvailable)
            throw new SentencePieceException("[model_->IsSampleEncodeAndScoreAvailable()] SampleEncodeAndScore is not available for the current model.");
        var normalized = _normalizer.Normalize(Encoding.UTF8.GetBytes(input));
        var results = _model.SampleEncodeAndScore(normalized, alpha, samples, wor, includeBest);
        if (results.Count == 0) throw new SentencePieceException("[!results.empty()] SampleEncodeAndScore returns empty result.");
        return results.ConvertAll(r => (Populate(normalized, r.Pieces), r.Score));
    }

    /// <summary>Port of <c>SampleEncodeAndScore(..., std::vector&lt;std::pair&lt;std::vector&lt;int&gt;, float&gt;&gt;*)</c>.</summary>
    public List<(List<int> Ids, float Score)> SampleEncodeAndScore(string input, int samples, float alpha, bool wor, bool includeBest) =>
        SampleEncodeAndScoreInternal(input, samples, alpha, wor, includeBest).ConvertAll(r => (Ids(r.Pieces), r.Score));

    /// <summary>Port of <c>SampleEncodeAndScore(..., std::vector&lt;std::pair&lt;std::vector&lt;std::string&gt;, float&gt;&gt;*)</c>.</summary>
    public List<(List<string> Pieces, float Score)> SampleEncodeAndScoreAsPieces(string input, int samples, float alpha, bool wor, bool includeBest) =>
        SampleEncodeAndScoreInternal(input, samples, alpha, wor, includeBest).ConvertAll(r => (Pieces(r.Pieces), r.Score));

    /// <summary>Port of <c>CalculateEntropy</c>: the entropy of the segmentations of <paramref name="input"/> under the
    /// lattice's distribution smoothed by <paramref name="alpha"/>.</summary>
    public float CalculateEntropy(string input, float alpha)
    {
        CheckAlpha(alpha);
        if (!_model.IsCalculateEntropyAvailable)
            throw new SentencePieceException("[model_->IsCalculateEntropyAvailable()] CalculateEntropy is not available for the current model.");
        var normalized = _normalizer.Normalize(Encoding.UTF8.GetBytes(input));
        return _model.CalculateEntropy(normalized, alpha);
    }

    /// <summary>Port of <c>Decode(absl::Span&lt;const int&gt;, std::string*)</c>.</summary>
    public string Decode(ReadOnlySpan<int> ids) => Encoding.UTF8.GetString(DecodeToBytes(ids));

    /// <summary>The detokenized UTF-8 bytes (upstream's std::string), before any conversion to a .NET string.</summary>
    public byte[] DecodeToBytes(ReadOnlySpan<int> ids)
    {
        if (ids.IsEmpty) return [];
        var input = new List<int>(ids.Length);
        foreach (int id in ids) input.Add(id);
        // The decode extra options apply to a copy of the input.
        if (_decodeExtraOptions.Count > 0) ApplyExtraOptions(_decodeExtraOptions, input, (id, _) => id);
        int numPieces = _model.GetPieceSize();
        return DecodeOptimized(input.Count, i =>
        {
            int id = input[i];
            if (id < 0 || id >= numPieces) throw new SentencePieceException($"Invalid id: {id}");
            return (id, _model.IdToPiece(id));
        });
    }

    /// <summary>Port of <c>Decode(absl::Span&lt;const std::string&gt;, std::string*)</c>: the pieces' ids are looked up
    /// (an unknown piece other than the unknown symbol itself is copied as is).</summary>
    public string DecodePieces(IReadOnlyList<string> pieces)
    {
        if (pieces.Count == 0) return "";
        var input = new List<byte[]>(pieces.Count);
        foreach (var piece in pieces) input.Add(Encoding.UTF8.GetBytes(piece));
        if (_decodeExtraOptions.Count > 0) ApplyExtraOptions(_decodeExtraOptions, input, (_, piece) => Encoding.UTF8.GetBytes(piece));
        return Encoding.UTF8.GetString(DecodeOptimized(input.Count, i => (_model.PieceToId(input[i]), input[i])));
    }

    // DecodeOptimized over the (id, piece) of each item.
    private byte[] DecodeOptimized(int count, Func<int, (int Id, byte[] Piece)> item)
    {
        var output = new List<byte>();
        ReadOnlySpan<byte> unkSurface = DefaultUnknownSymbol;
        byte[]? unkSurfaceBytes = _proto.TrainerSpec?.HasUnkSurface == true ? Encoding.UTF8.GetBytes(_proto.TrainerSpec.UnkSurface) : null;
        if (unkSurfaceBytes != null) unkSurface = unkSurfaceBytes;
        var byteQueue = new List<byte>();
        var spec = _proto.NormalizerSpec ?? new NormalizerSpec();
        bool isBosWs = true;
        for (int i = 0; i < count; i++)
        {
            var (id, piece) = item(i);
            if (IsByte(id))
            {
                int b = ModelInterface.PieceToByte(piece);
                if (b < 0) throw new SentencePieceException("[(0) <= (byte)] ");
                byteQueue.Add((byte)b);
                continue;
            }
            ProcessByteQueue(byteQueue, output);
            if (output.Count > 0) isBosWs = false;
            if (IsControl(id)) continue;
            ReadOnlySpan<byte> p = piece;
            bool hasBosWs = false;
            if (isBosWs && (spec.AddDummyPrefix || spec.RemoveExtraWhitespaces))
            {
                // Removes the dummy prefix space of the first piece.
                if (p.StartsWith(SpaceSymbol))
                {
                    p = p[SpaceSymbol.Length..];
                    hasBosWs = true;
                }
                if (spec.RemoveExtraWhitespaces) hasBosWs = false;
            }
            if (IsUnknown(id))
            {
                // Port note: a piece of a model without an unknown piece has id -1 (upstream reads out of bounds).
                if (id >= 0 && id < _model.GetPieceSize() && _model.IdToPiece(id).AsSpan().SequenceEqual(piece))
                {
                    foreach (byte b in unkSurface) output.Add(b);
                }
                else
                {
                    foreach (byte b in piece) output.Add(b);
                }
            }
            else
            {
                ReplaceSpaceSymbol(p, output);
            }
            if (hasBosWs || output.Count > 0) isBosWs = false;
        }
        ProcessByteQueue(byteQueue, output);
        var bytes = output.ToArray();
        return _denormalizer != null ? _denormalizer.Normalize(bytes) : bytes;
    }

    private static void ReplaceSpaceSymbol(ReadOnlySpan<byte> p, List<byte> output)
    {
        while (!p.IsEmpty)
        {
            int k = p.IndexOf(SpaceSymbol);
            if (k < 0)
            {
                foreach (byte b in p) output.Add(b);
                return;
            }
            foreach (byte b in p[..k]) output.Add(b);
            output.Add((byte)' ');
            p = p[(k + SpaceSymbol.Length)..];
        }
    }

    /// <summary>Byte pieces are collected and emitted as UTF-8, with U+FFFD for each invalid byte.</summary>
    private static void ProcessByteQueue(List<byte> queue, List<byte> output)
    {
        if (queue.Count == 0) return;
        var q = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(queue);
        int offset = 0;
        while (offset < q.Length)
        {
            bool valid = Utf8Util.IsValidDecodeUTF8(q[offset..], out int consumed);
            if (!valid)
            {
                foreach (byte b in ReplacementCharacter) output.Add(b);
            }
            else
            {
                foreach (byte b in q.Slice(offset, consumed)) output.Add(b);
            }
            offset += consumed;
        }
        queue.Clear();
    }
}
