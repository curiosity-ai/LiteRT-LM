// Port of SentencePiece src/model_interface.{h,cc} (with LiteRT-LM's third_party/sentencepiece/sentencepiece.patch),
// src/char_model.cc, src/word_model.cc and src/model_factory.cc.
using System.Runtime.InteropServices;
using System.Text;
using Sentencepiece;
using PieceType = Sentencepiece.ModelProto.Types.SentencePiece.Types.Type;

namespace LiteRT.LM.Tokenizer.SentencePiece;

/// <summary>A piece of an encoding: a byte range of the normalized input and its id.</summary>
internal readonly record struct EncodedPiece(int Start, int Length, int Id);

/// <summary>Byte-array keys compared by content, with span lookups (the <c>absl::string_view</c> maps upstream).</summary>
internal sealed class BytesComparer : IEqualityComparer<byte[]>, IAlternateEqualityComparer<ReadOnlySpan<byte>, byte[]>
{
    public static readonly BytesComparer Instance = new();
    public bool Equals(byte[]? x, byte[]? y) => x.AsSpan().SequenceEqual(y);
    public int GetHashCode(byte[] obj) => GetHashCode((ReadOnlySpan<byte>)obj);
    public bool Equals(ReadOnlySpan<byte> alternate, byte[] other) => alternate.SequenceEqual(other);
    public int GetHashCode(ReadOnlySpan<byte> alternate)
    {
        var h = new HashCode();
        h.AddBytes(alternate);
        return h.ToHashCode();
    }
    public byte[] Create(ReadOnlySpan<byte> alternate) => alternate.ToArray();
}

/// <summary>Port of <c>normalizer::PrefixMatcher</c>: longest user-defined symbol at the start of a string.</summary>
internal sealed class PrefixMatcher
{
    private readonly ByteTrie? _trie;

    public PrefixMatcher(IEnumerable<byte[]> dic)
    {
        foreach (var k in dic)
        {
            _trie ??= new ByteTrie();
            _trie.Add(k, 0);
        }
    }

    /// <summary>Port of <c>PrefixMatch</c>: the length of the match, or of one character if none.</summary>
    public int PrefixMatch(ReadOnlySpan<byte> w, out bool found)
    {
        found = false;
        if (w.IsEmpty) return 0;
        if (_trie == null) return Math.Min(w.Length, Utf8Util.OneCharLen(w[0]));
        Span<(int, int)> results = stackalloc (int, int)[64];
        int n = Math.Min(_trie.CommonPrefixSearch(w, results), 64);
        found = n > 0;
        if (n == 0) return Math.Min(w.Length, Utf8Util.OneCharLen(w[0]));
        int mblen = 0;
        for (int i = 0; i < n; i++) mblen = Math.Max(results[i].Item2, mblen);
        return mblen;
    }
}

/// <summary>Port of <c>ModelInterface</c>.</summary>
internal abstract class ModelInterface
{
    private static readonly byte[] SpaceSymbol = "\u2581"u8.ToArray();
    private static readonly byte[][] BytePieces = Enumerable.Range(0, 256).Select(i => Encoding.ASCII.GetBytes($"<0x{i:X2}>")).ToArray();
    private static readonly Dictionary<byte[], int> PieceToByteMap = CreatePieceToByteMap();

    protected readonly ModelProto Proto;
    protected readonly byte[][] PieceBytes;
    protected readonly PieceType[] Types;
    protected readonly float[] Scores;
    protected Dictionary<byte[], int> Pieces = new(BytesComparer.Instance);
    protected Dictionary<byte[], int> ReservedIdMap = new(BytesComparer.Instance);
    protected int UnkId;
    protected PrefixMatcher? Matcher;

    /// <summary>The model's status (upstream <c>status_</c>); null when OK.</summary>
    public string? Status { get; protected set; }
    public bool HasInternalSpaceSymbol { get; private set; } = true;

    protected ModelInterface(ModelProto proto)
    {
        Proto = proto;
        int n = proto.Pieces.Count;
        PieceBytes = new byte[n][];
        Types = new PieceType[n];
        Scores = new float[n];
        for (int i = 0; i < n; i++)
        {
            var sp = proto.Pieces[i];
            PieceBytes[i] = Encoding.UTF8.GetBytes(sp.Piece);
            Types[i] = sp.Type;
            Scores[i] = sp.Score;
        }
    }

    private static Dictionary<byte[], int> CreatePieceToByteMap()
    {
        var m = new Dictionary<byte[], int>(BytesComparer.Instance);
        for (int i = 0; i < 256; i++) m[BytePieces[i]] = i;
        return m;
    }

    public static byte[] ByteToPiece(byte c) => BytePieces[c];

    public static int PieceToByte(ReadOnlySpan<byte> piece) =>
        PieceToByteMap.GetAlternateLookup<ReadOnlySpan<byte>>().TryGetValue(piece, out int b) ? b : -1;

    private string TrainerPiece(string value, string fallback) => string.IsNullOrEmpty(value) ? fallback : value;
    public string UnkPiece => TrainerPiece(Proto.TrainerSpec?.UnkPiece ?? "", "<unk>");
    public string BosPiece => TrainerPiece(Proto.TrainerSpec?.BosPiece ?? "", "<s>");
    public string EosPiece => TrainerPiece(Proto.TrainerSpec?.EosPiece ?? "", "</s>");
    public string PadPiece => TrainerPiece(Proto.TrainerSpec?.PadPiece ?? "", "<pad>");

    public PrefixMatcher? PrefixMatcherOrNull => Matcher;
    public ModelProto ModelProto => Proto;

    public abstract List<EncodedPiece> Encode(ReadOnlySpan<byte> normalized);

    /// <summary>Port of <c>NBestEncode</c> (not implemented by default: empty).</summary>
    public virtual List<(List<EncodedPiece> Pieces, float Score)> NBestEncode(ReadOnlySpan<byte> normalized, int nbestSize) => [];

    /// <summary>Port of <c>SampleEncode</c> (not implemented by default: empty).</summary>
    public virtual List<EncodedPiece> SampleEncode(ReadOnlySpan<byte> normalized, float alpha) => [];

    /// <summary>Port of <c>SampleEncodeAndScore</c> (not implemented by default: one empty result).</summary>
    public virtual List<(List<EncodedPiece> Pieces, float Score)> SampleEncodeAndScore(ReadOnlySpan<byte> normalized, float alpha, int samples,
        bool wor, bool includeBest) => [([], 0.0f)];

    /// <summary>Port of <c>CalculateEntropy</c> (not implemented by default: 0).</summary>
    public virtual float CalculateEntropy(ReadOnlySpan<byte> normalized, float alpha) => 0.0f;

    public virtual bool IsSampleEncodeAvailable => false;
    public virtual bool IsNBestEncodeAvailable => false;
    public virtual bool IsSampleEncodeAndScoreAvailable => false;
    public virtual bool IsCalculateEntropyAvailable => false;

    public int PieceToId(ReadOnlySpan<byte> piece)
    {
        if (ReservedIdMap.GetAlternateLookup<ReadOnlySpan<byte>>().TryGetValue(piece, out int id)) return id;
        return PieceToIdNoReserved(piece);
    }

    public int PieceToIdNoReserved(ReadOnlySpan<byte> piece) =>
        Pieces.GetAlternateLookup<ReadOnlySpan<byte>>().TryGetValue(piece, out int id) ? id : UnkId;

    public byte[] IdToPiece(int id) => PieceBytes[id];
    public int GetPieceSize() => PieceBytes.Length;
    public float GetScore(int id) => Scores[id];
    public bool IsUnknown(int id) => Types[id] == PieceType.Unknown;
    public bool IsControl(int id) => Types[id] == PieceType.Control;
    public bool IsUnused(int id) => Types[id] == PieceType.Unused;
    public bool IsUserDefined(int id) => Types[id] == PieceType.UserDefined;
    public bool IsByte(int id) => Types[id] == PieceType.Byte;
    public bool ByteFallbackEnabled => Proto.TrainerSpec?.ByteFallback ?? false;

    protected bool IsReservedId(int id) =>
        Types[id] != PieceType.Normal && Types[id] != PieceType.UserDefined && Types[id] != PieceType.Unused;

    private static bool IsNormalPiece(PieceType t) => t == PieceType.Normal || t == PieceType.UserDefined || t == PieceType.Unused;

    /// <summary>Port of <c>InitializePieces</c>.</summary>
    protected void InitializePieces(bool useReservedIdMap)
    {
        Pieces = new Dictionary<byte[], int>(BytesComparer.Instance);
        ReservedIdMap = new Dictionary<byte[], int>(BytesComparer.Instance);
        UnkId = -1;
        HasInternalSpaceSymbol = false;
        var userDefined = new SortedSet<byte[]>(Comparer<byte[]>.Create((a, b) => a.AsSpan().SequenceCompareTo(b)));
        var byteFound = new bool[256];
        bool byteFallback = ByteFallbackEnabled;
        var modelType = Proto.TrainerSpec?.ModelType ?? TrainerSpec.Types.ModelType.Unigram;
        for (int i = 0; i < PieceBytes.Length; i++)
        {
            if (PieceBytes[i].Length >= 8000) { Status = "piece is too long."; return; }
        }
        for (int i = 0; i < PieceBytes.Length; i++)
        {
            var piece = PieceBytes[i];
            var type = Types[i];
            if (piece.Length == 0) { Status = "piece must not be empty."; return; }
            if (piece is [0] && type == PieceType.Unused) continue;
            // LiteRT-LM's sentencepiece.patch: "\0" and "\0\0" NORMAL pieces are allowed in BPE models without byte fallback.
            if (piece.AsSpan().Contains((byte)0) &&
                !((piece is [0] || piece is [0, 0]) && type == PieceType.Normal && modelType == TrainerSpec.Types.ModelType.Bpe && !byteFallback))
            {
                Status = "piece must not include null character.";
                return;
            }
            var target = useReservedIdMap && !IsNormalPiece(type) ? ReservedIdMap : Pieces;
            if (!target.TryAdd(piece, i)) { Status = $"{Encoding.UTF8.GetString(piece)} is already defined."; return; }
            if (!HasInternalSpaceSymbol && type != PieceType.Control && type != PieceType.Unknown && type != PieceType.Byte)
            {
                var rem = piece.AsSpan();
                if (rem.StartsWith(SpaceSymbol)) rem = rem[SpaceSymbol.Length..];
                if (rem.IndexOf(SpaceSymbol) >= 0) HasInternalSpaceSymbol = true;
            }
            if (type == PieceType.UserDefined) userDefined.Add(piece);
            if (type == PieceType.Unknown)
            {
                if (UnkId >= 0) { Status = "unk is already defined."; return; }
                UnkId = i;
            }
            if (type == PieceType.Byte)
            {
                if (!byteFallback) { Status = $"byte piece {Encoding.UTF8.GetString(piece)} is found although `byte_fallback` is false."; return; }
                int b = PieceToByte(piece);
                if (b < 0) { Status = $"byte piece {Encoding.UTF8.GetString(piece)} is invalid."; return; }
                byteFound[b] = true;
            }
        }
        if (UnkId == -1 && !byteFallback) { Status = "unk is not defined."; return; }
        if (byteFallback && Array.IndexOf(byteFound, false) >= 0)
        {
            Status = "there are not 256 byte pieces although `byte_fallback` is true.";
            return;
        }
        Matcher = new PrefixMatcher(userDefined);
    }

    /// <summary>Port of <c>SplitIntoWords</c>: (start, length) ranges.</summary>
    public static List<(int Start, int Length)> SplitIntoWords(ReadOnlySpan<byte> text, bool treatWsAsSuffix = false, bool allowWsOnlyPieces = false)
    {
        var result = new List<(int Start, int Length)>();
        int begin = 0, end = text.Length;
        bool inWs = false;
        if (treatWsAsSuffix)
        {
            if (begin < end) result.Add((begin, 0));
            while (begin < end)
            {
                int mblen = Math.Min(Utf8Util.OneCharLen(text[begin]), end - begin);
                bool isWs = text.Slice(begin, mblen).SequenceEqual(SpaceSymbol);
                if (isWs) inWs = true;
                else if (inWs)
                {
                    if (allowWsOnlyPieces) result.Add((begin, 0));
                    inWs = false;
                }
                var last = result[^1];
                result[^1] = (last.Start, last.Length + mblen);
                begin += mblen;
                if (begin < end && isWs && !allowWsOnlyPieces) result.Add((begin, 0));
            }
        }
        else
        {
            while (begin < end)
            {
                int mblen = Math.Min(Utf8Util.OneCharLen(text[begin]), end - begin);
                bool isWs = text.Slice(begin, mblen).SequenceEqual(SpaceSymbol);
                if (begin == 0 || (isWs && (!inWs || !allowWsOnlyPieces)))
                {
                    result.Add((begin, 0));
                    inWs = true;
                }
                if (inWs && !isWs) inWs = false;
                var last = result[^1];
                result[^1] = (last.Start, last.Length + mblen);
                begin += mblen;
            }
        }
        return result;
    }

    /// <summary>Port of <c>ModelFactory::Create</c>.</summary>
    public static ModelInterface? Create(ModelProto proto) => (proto.TrainerSpec?.ModelType ?? TrainerSpec.Types.ModelType.Unigram) switch
    {
        TrainerSpec.Types.ModelType.Unigram => new UnigramModel(proto),
        TrainerSpec.Types.ModelType.Bpe => new BpeModel(proto),
        TrainerSpec.Types.ModelType.Word => new WordModel(proto),
        TrainerSpec.Types.ModelType.Char => new CharModel(proto),
        _ => null,
    };
}

/// <summary>Port of <c>character::Model</c>.</summary>
internal sealed class CharModel : ModelInterface
{
    public CharModel(ModelProto proto) : base(proto) => InitializePieces(useReservedIdMap: true);

    public override List<EncodedPiece> Encode(ReadOnlySpan<byte> normalized)
    {
        var output = new List<EncodedPiece>();
        if (Status != null || normalized.IsEmpty) return output;
        int pos = 0;
        while (pos < normalized.Length)
        {
            int mblen = Matcher!.PrefixMatch(normalized[pos..], out _);
            int id = PieceToIdNoReserved(normalized.Slice(pos, mblen));
            output.Add(new EncodedPiece(pos, mblen, id != UnkId && IsUnused(id) ? UnkId : id));
            pos += mblen;
        }
        return output;
    }
}

/// <summary>Port of <c>word::Model</c>.</summary>
internal sealed class WordModel : ModelInterface
{
    public WordModel(ModelProto proto) : base(proto) => InitializePieces(useReservedIdMap: true);

    public override List<EncodedPiece> Encode(ReadOnlySpan<byte> normalized)
    {
        var output = new List<EncodedPiece>();
        if (Status != null || normalized.IsEmpty) return output;
        foreach (var (start, len) in SplitIntoWords(normalized))
        {
            int id = PieceToIdNoReserved(normalized.Slice(start, len));
            output.Add(new EncodedPiece(start, len, id != UnkId && IsUnused(id) ? UnkId : id));
        }
        return output;
    }
}
