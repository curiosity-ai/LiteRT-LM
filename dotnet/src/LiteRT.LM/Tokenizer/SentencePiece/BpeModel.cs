// Port of SentencePiece src/bpe_model.{h,cc}: SampleEncode (BPE-dropout: each merge is skipped with probability
// alpha) and Encode = SampleEncode with alpha 0 (deterministic merges).
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sentencepiece;

namespace LiteRT.LM.Tokenizer.SentencePiece;

internal sealed class BpeModel : ModelInterface
{
    private const int MaxBpeResegmentDepth = 100;

    private struct SymbolPair
    {
        public int IntScore; // the float score's bits, compared as upstream's SymbolPairComparator does
        public uint Left;
        public int Right;
        public uint Size;
    }

    private struct Symbol
    {
        public int Prev, Next;
        public bool Freeze;
        public int Start, Length;
    }

    public BpeModel(ModelProto proto) : base(proto) => InitializePieces(useReservedIdMap: false);

    /// <summary>Port of <c>SymbolPairComparator</c> (the "less" of upstream's max-heap): float order on the bit
    /// patterns, then the larger left index is less, so ties go to the leftmost pair.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool Less(in SymbolPair h1, in SymbolPair h2)
    {
        int i1 = h1.IntScore, i2 = h2.IntScore;
        if ((i1 & i2) < 0) return i1 > i2 || (i1 == i2 && h1.Left > h2.Left);
        bool scoreLess = (i1 ^ i2) < 0 ? i1 < 0 : i1 < i2;
        return scoreLess || (i1 == i2 && h1.Left > h2.Left);
    }

    // Port note: std::priority_queue over libstdc++'s heap algorithms (make_heap / push_heap / pop_heap with
    // __adjust_heap), reproduced so that pairs that compare equal leave the queue in the same order.
    private static void PushHeap(List<SymbolPair> h, int hole, int top, SymbolPair value)
    {
        int parent = (hole - 1) / 2;
        while (hole > top && Less(h[parent], value))
        {
            h[hole] = h[parent];
            hole = parent;
            parent = (hole - 1) / 2;
        }
        h[hole] = value;
    }

    private static void AdjustHeap(List<SymbolPair> h, int hole, int len, SymbolPair value)
    {
        int top = hole, second = hole;
        while (second < (len - 1) / 2)
        {
            second = 2 * (second + 1);
            if (Less(h[second], h[second - 1])) second--;
            h[hole] = h[second];
            hole = second;
        }
        if ((len & 1) == 0 && second == (len - 2) / 2)
        {
            second = 2 * (second + 1);
            h[hole] = h[second - 1];
            hole = second - 1;
        }
        PushHeap(h, hole, top, value);
    }

    private static void MakeHeap(List<SymbolPair> h)
    {
        int len = h.Count;
        if (len < 2) return;
        for (int parent = (len - 2) / 2; ; parent--)
        {
            AdjustHeap(h, parent, len, h[parent]);
            if (parent == 0) return;
        }
    }

    private static void Push(List<SymbolPair> h, SymbolPair v)
    {
        h.Add(v);
        PushHeap(h, h.Count - 1, 0, h[^1]);
    }

    private static void Pop(List<SymbolPair> h)
    {
        int last = h.Count - 1;
        if (last > 0)
        {
            var value = h[last];
            h[last] = h[0];
            AdjustHeap(h, 0, last, value);
        }
        h.RemoveAt(last);
    }

    public override bool IsSampleEncodeAvailable => true;

    public override List<EncodedPiece> Encode(ReadOnlySpan<byte> normalized) => SampleEncode(normalized, 0.0f);

    /// <summary>Port of <c>SampleEncode</c>.</summary>
    public override List<EncodedPiece> SampleEncode(ReadOnlySpan<byte> normalized, float alpha)
    {
        var output = new List<EncodedPiece>();
        if (Status != null || normalized.IsEmpty) return output;

        // Splits the input into characters (user-defined symbols are frozen whole).
        var symbols = new List<Symbol>(normalized.Length);
        int pos = 0, index = 0;
        while (pos < normalized.Length)
        {
            int mblen = Matcher!.PrefixMatch(normalized[pos..], out bool freeze);
            var s = new Symbol { Start = pos, Length = mblen, Freeze = freeze, Prev = index == 0 ? -1 : index - 1 };
            pos += mblen;
            s.Next = pos >= normalized.Length ? -1 : index + 1;
            index++;
            symbols.Add(s);
        }
        if (symbols.Count == 0) return output;

        var syms = CollectionsMarshal.AsSpan(symbols);
        var agenda = new List<SymbolPair>(symbols.Count);
        Dictionary<byte[], (byte[] L, byte[] R)>? revMerge = null;
        for (int left = 0, right = 1; right < syms.Length; left = right, right++)
        {
            if (syms[left].Freeze || syms[right].Freeze) continue;
            var piece = normalized.Slice(syms[left].Start, syms[left].Length + syms[right].Length);
            int id = PieceToIdNoReserved(piece);
            if (id == UnkId || IsReservedId(id)) continue;
            agenda.Add(new SymbolPair { Left = (uint)left, Right = right, IntScore = BitConverter.SingleToInt32Bits(Scores[id]), Size = (uint)piece.Length });
            if (IsUnused(id)) AddRevMerge(ref revMerge, piece, normalized, syms[left], syms[right]);
        }

        // If alpha is >= 1.0, all merges are dropped, so the merging is skipped.
        if (alpha < 1.0f) MakeHeap(agenda);
        else agenda.Clear();
        bool useDropout = alpha > 0.0f;
        var randGen = useDropout ? SentencePieceRandom.GetRandomGenerator() : null;
        while (agenda.Count > 0)
        {
            var top = agenda[0];
            ref var ls = ref syms[(int)top.Left];
            ref var rs = ref syms[top.Right];
            // The symbols of the pair may already be merged into others.
            if (ls.Length == 0 || rs.Length == 0 || (uint)(ls.Length + rs.Length) != top.Size)
            {
                Pop(agenda);
                continue;
            }
            Pop(agenda);
            // BPE-dropout (https://arxiv.org/pdf/1910.13267.pdf): the merge is skipped at random, which is equivalent
            // to dropping it from the precomputed merges.
            if (useDropout && SentencePieceRandom.Bernoulli(randGen!, alpha)) continue;
            ls.Length += rs.Length;
            ls.Next = rs.Next;
            if (rs.Next >= 0) syms[rs.Next].Prev = (int)top.Left;
            rs.Length = 0; // right_symbol.piece = ""
            MaybeAddNewSymbolPair(agenda, syms, normalized, ls.Prev, (int)top.Left, ref revMerge);
            MaybeAddNewSymbolPair(agenda, syms, normalized, (int)top.Left, ls.Next, ref revMerge);
        }

        output.Capacity = symbols.Count;
        for (int i = 0; i != -1; i = syms[i].Next)
            if (i >= 0 && i < syms.Length) Resegment(normalized, syms[i].Start, syms[i].Length, revMerge, output, 0);
        return output;
    }

    private void MaybeAddNewSymbolPair(List<SymbolPair> agenda, Span<Symbol> syms, ReadOnlySpan<byte> normalized, int left, int right,
        ref Dictionary<byte[], (byte[] L, byte[] R)>? revMerge)
    {
        if (left == -1 || right == -1) return;
        if (syms[left].Freeze || syms[right].Freeze) return;
        var piece = normalized.Slice(syms[left].Start, syms[left].Length + syms[right].Length);
        int id = PieceToIdNoReserved(piece);
        if (id == UnkId || IsReservedId(id)) return;
        Push(agenda, new SymbolPair { Left = (uint)left, Right = right, IntScore = BitConverter.SingleToInt32Bits(Scores[id]), Size = (uint)piece.Length });
        if (IsUnused(id)) AddRevMerge(ref revMerge, piece, normalized, syms[left], syms[right]);
    }

    private static void AddRevMerge(ref Dictionary<byte[], (byte[] L, byte[] R)>? revMerge, ReadOnlySpan<byte> piece, ReadOnlySpan<byte> normalized,
        in Symbol l, in Symbol r)
    {
        revMerge ??= new Dictionary<byte[], (byte[] L, byte[] R)>(BytesComparer.Instance);
        revMerge[piece.ToArray()] = (normalized.Slice(l.Start, l.Length).ToArray(), normalized.Slice(r.Start, r.Length).ToArray());
    }

    /// <summary>Unused pieces are split back into the pieces they were merged from (upstream's resegment lambda).</summary>
    private void Resegment(ReadOnlySpan<byte> normalized, int start, int length, Dictionary<byte[], (byte[] L, byte[] R)>? revMerge,
        List<EncodedPiece> output, int depth)
    {
        var w = normalized.Slice(start, length);
        int id = PieceToIdNoReserved(w);
        if (depth > MaxBpeResegmentDepth) { output.Add(new EncodedPiece(start, length, id)); return; }
        if (id == UnkId || IsReservedId(id)) { output.Add(new EncodedPiece(start, length, UnkId)); return; }
        if (!IsUnused(id)) { output.Add(new EncodedPiece(start, length, id)); return; }
        if (revMerge == null || !revMerge.GetAlternateLookup<ReadOnlySpan<byte>>().TryGetValue(w, out var p))
        {
            output.Add(new EncodedPiece(start, length, UnkId));
            return;
        }
        // The halves are contiguous parts of w: the left one starts at w, the right one follows it.
        Resegment(normalized, start, p.L.Length, revMerge, output, depth + 1);
        Resegment(normalized, start + p.L.Length, p.R.Length, revMerge, output, depth + 1);
    }
}
