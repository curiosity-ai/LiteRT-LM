// Port of SentencePiece src/unigram_model.{h,cc}: Model (constructor, BuildTrie) and EncodeOptimized, the
// Viterbi search that Encode uses. NBest / sampling encodings and the training lattice are not ported.
using Sentencepiece;
using PieceType = Sentencepiece.ModelProto.Types.SentencePiece.Types.Type;

namespace LiteRT.LM.Tokenizer.SentencePiece;

internal sealed class UnigramModel : ModelInterface
{
    private const float UnkPenalty = 10.0f;
    private readonly ByteTrie _trie = new();
    private readonly float _minScore = float.MaxValue;

    public UnigramModel(ModelProto proto) : base(proto)
    {
        InitializePieces(useReservedIdMap: true);
        for (int i = 0; i < Scores.Length; i++)
        {
            if (float.IsNaN(Scores[i]) || float.IsInfinity(Scores[i])) { Status ??= "score is NaN or Inf."; return; }
            if (Types[i] == PieceType.Normal) _minScore = Math.Min(_minScore, Scores[i]);
        }
        if (Status != null) return;
        if (Pieces.Count == 0) { Status = "no pieces are loaded."; return; }
        foreach (var (piece, id) in Pieces) _trie.Add(piece, id);
        // Port note: upstream clears pieces_ here and resolves PieceToId by an exact match in the trie, which returns
        // what the map does (empty piece -> unk included), so the map is kept.
    }

    public float MinScore => _minScore;

    private static float GetUserDefinedScore(int length) => (float)(0.1 * (length - 1));

    private struct BestPathNode
    {
        public int Id;
        public float BestPathScore;
        public int StartsAt;
    }

    /// <summary>Port of <c>EncodeOptimized</c>.</summary>
    public override List<EncodedPiece> Encode(ReadOnlySpan<byte> normalized)
    {
        var results = new List<EncodedPiece>();
        if (Status != null || normalized.IsEmpty) return results;
        int size = normalized.Length;
        float unkScore = _minScore - UnkPenalty;
        var best = new BestPathNode[size + 1];
        for (int i = 0; i <= size; i++) best[i] = new BestPathNode { Id = -1, StartsAt = -1 };
        const float scoreResetThreshold = 100000.0f;
        int startsAt = 0, maxFrontier = 0;
        int pieceSize = GetPieceSize();
        while (startsAt < size)
        {
            int nodePos = 0, keyPos = startsAt;
            float tillHere = best[startsAt].BestPathScore;
            // Re-centres the scores of long inputs so that float precision is kept.
            if (tillHere < -scoreResetThreshold || tillHere > scoreResetThreshold)
            {
                float offset = tillHere;
                for (int i = startsAt; i <= maxFrontier; i++)
                    if (i == startsAt || best[i].StartsAt != -1) best[i].BestPathScore -= offset;
                tillHere = 0.0f;
            }
            bool hasSingleNode = false;
            int mblen = Math.Min(Utf8Util.OneCharLen(normalized[startsAt]), size - startsAt);
            while (keyPos < size)
            {
                int ret = _trie.Traverse(normalized, ref nodePos, ref keyPos);
                if (ret == -2) break;
                if (ret >= 0 && ret < pieceSize)
                {
                    if (IsUnused(ret)) continue;
                    maxFrontier = Math.Max(maxFrontier, keyPos);
                    ref var target = ref best[keyPos];
                    int length = keyPos - startsAt;
                    float score = IsUserDefined(ret) ? GetUserDefinedScore(length) : Scores[ret];
                    float candidate = score + tillHere;
                    if (target.StartsAt == -1 || candidate > target.BestPathScore)
                    {
                        target.BestPathScore = candidate;
                        target.StartsAt = startsAt;
                        target.Id = ret;
                    }
                    if (!hasSingleNode && length == mblen) hasSingleNode = true;
                }
            }
            if (!hasSingleNode)
            {
                maxFrontier = Math.Max(maxFrontier, startsAt + mblen);
                ref var target = ref best[startsAt + mblen];
                float candidate = unkScore + tillHere;
                if (target.StartsAt == -1 || candidate > target.BestPathScore)
                {
                    target.BestPathScore = candidate;
                    target.StartsAt = startsAt;
                    target.Id = UnkId;
                }
            }
            startsAt += mblen;
        }
        for (int endsAt = size; endsAt > 0;)
        {
            var node = best[endsAt];
            results.Add(new EncodedPiece(node.StartsAt, endsAt - node.StartsAt, node.Id));
            endsAt = node.StartsAt;
        }
        results.Reverse();
        return results;
    }
}
