// Port of SentencePiece src/sentencepiece_processor.{h,cc}: Load, EncodeOptimized (ids and pieces),
// DecodeOptimized, and the piece / id accessors. Extra options (bos/eos/reverse), NBest, sampling and the
// SentencePieceText APIs are not ported: LiteRT-LM's tokenizer uses none of them.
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

    /// <summary>Port of <c>Encode(input, std::vector&lt;int&gt;*)</c>.</summary>
    public List<int> Encode(string input) => Encode(Encoding.UTF8.GetBytes(input));

    public List<int> Encode(ReadOnlySpan<byte> input)
    {
        var ids = new List<int>();
        EncodeOptimized(input, ids, null);
        return ids;
    }

    /// <summary>Port of <c>Encode(input, std::vector&lt;std::string&gt;*)</c>.</summary>
    public List<string> EncodeAsPieces(string input)
    {
        var pieces = new List<byte[]>();
        EncodeOptimized(Encoding.UTF8.GetBytes(input), null, pieces);
        return pieces.ConvertAll(p => Encoding.UTF8.GetString(p));
    }

    private void EncodeOptimized(ReadOnlySpan<byte> input, List<int>? ids, List<byte[]>? pieces)
    {
        if (input.IsEmpty) return;
        var normalized = _normalizer.Normalize(input);
        var result = _model.Encode(normalized);
        bool byteFallback = _model.ByteFallbackEnabled;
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
                pieces?.Add(w.ToArray());
            }
            else if (pieces != null)
            {
                // Merges consecutive unknown pieces.
                pieces[^1] = [.. pieces[^1], .. w];
            }
            isPrevUnk = isUnk;
        }
    }

    /// <summary>Port of <c>Decode(absl::Span&lt;const int&gt;, std::string*)</c>.</summary>
    public string Decode(ReadOnlySpan<int> ids) => Encoding.UTF8.GetString(DecodeToBytes(ids));

    /// <summary>The detokenized UTF-8 bytes (upstream's std::string), before any conversion to a .NET string.</summary>
    public byte[] DecodeToBytes(ReadOnlySpan<int> ids)
    {
        var output = new List<byte>();
        if (ids.IsEmpty) return [];
        ReadOnlySpan<byte> unkSurface = DefaultUnknownSymbol;
        byte[]? unkSurfaceBytes = _proto.TrainerSpec?.HasUnkSurface == true ? Encoding.UTF8.GetBytes(_proto.TrainerSpec.UnkSurface) : null;
        if (unkSurfaceBytes != null) unkSurface = unkSurfaceBytes;
        var byteQueue = new List<byte>();
        var spec = _proto.NormalizerSpec ?? new NormalizerSpec();
        bool isBosWs = true;
        int numPieces = _model.GetPieceSize();
        foreach (int id in ids)
        {
            if (id < 0 || id >= numPieces) throw new SentencePieceException($"Invalid id: {id}");
            var piece = _model.IdToPiece(id);
            if (_model.IsByte(id))
            {
                byteQueue.Add((byte)ModelInterface.PieceToByte(piece));
                continue;
            }
            ProcessByteQueue(byteQueue, output);
            if (output.Count > 0) isBosWs = false;
            if (_model.IsControl(id)) continue;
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
                // id is in range here, and the piece is the model's own, so the unknown surface is used.
                foreach (byte b in unkSurface) output.Add(b);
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
