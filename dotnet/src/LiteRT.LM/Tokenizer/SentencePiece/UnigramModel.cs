// Port of SentencePiece src/unigram_model.{h,cc}: Model (constructor, BuildTrie), EncodeOptimized (the Viterbi search
// that Encode uses), PopulateNodes, NBestEncode, SampleEncode, SampleEncodeAndScore and CalculateEntropy (on the
// Lattice of UnigramLattice.cs). VerifyOutputsEquivalent (a training check) is not ported.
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

    public override bool IsSampleEncodeAvailable => true;
    public override bool IsSampleEncodeAndScoreAvailable => true;
    public override bool IsCalculateEntropyAvailable => true;
    public override bool IsNBestEncodeAvailable => true;

    /// <summary>Port of <c>PopulateNodes</c>: a node for every piece that starts at each position of the lattice (and an
    /// unknown node where no single-character piece does).</summary>
    private void PopulateNodes(Lattice lattice, ReadOnlySpan<byte> sentence)
    {
        float unkScore = _minScore - UnkPenalty;
        int len = lattice.Size;
        var trieResults = new (int Value, int Length)[64];
        for (int beginPos = 0; beginPos < len; beginPos++)
        {
            int begin = lattice.Surface(beginPos);
            // Finds all pieces which are prefixes of surface(begin_pos).
            int numNodes = _trie.CommonPrefixSearch(sentence[begin..], trieResults);
            if (numNodes > trieResults.Length)
            {
                trieResults = new (int, int)[numNodes + 1];
                numNodes = _trie.CommonPrefixSearch(sentence[begin..], trieResults);
            }
            bool hasSingleNode = false;
            for (int k = 0; k < numNodes; k++)
            {
                // The length in characters.
                int end = begin + trieResults[k].Length, pos = beginPos;
                while (lattice.Surface(pos) < end) ++pos;
                int length = pos - beginPos;
                int id = trieResults[k].Value;
                if (IsUnused(id)) continue;
                var node = lattice.Insert(beginPos, length);
                node.Id = id;
                // A user defined symbol receives an extra bonus to always be selected.
                node.Score = IsUserDefined(id) ? GetUserDefinedScore(length) : Scores[id];
                if (!hasSingleNode && node.Length == 1) hasSingleNode = true;
            }
            if (!hasSingleNode)
            {
                var node = lattice.Insert(beginPos, 1);
                node.Id = UnkId; // The UNK node.
                node.Score = unkScore;
            }
        }
    }

    private Lattice BuildLattice(ReadOnlySpan<byte> normalized)
    {
        var lattice = new Lattice();
        lattice.SetSentence(normalized);
        PopulateNodes(lattice, normalized);
        return lattice;
    }

    private static List<EncodedPiece> ToPieces(List<Lattice.Node> path)
    {
        var result = new List<EncodedPiece>(path.Count);
        foreach (var node in path) result.Add(new EncodedPiece(node.PieceStart, node.PieceLength, node.Id));
        return result;
    }

    /// <summary>Port of <c>NBestEncode</c>.</summary>
    public override List<(List<EncodedPiece> Pieces, float Score)> NBestEncode(ReadOnlySpan<byte> normalized, int nbestSize)
    {
        if (Status != null || normalized.IsEmpty) return [([], 0.0f)];
        nbestSize = Math.Max(1, Math.Min(nbestSize, 1024));
        if (nbestSize <= 1) return [(Encode(normalized), 0.0f)];
        var lattice = BuildLattice(normalized);
        var results = new List<(List<EncodedPiece>, float)>();
        foreach (var (path, score) in lattice.NBest(nbestSize, sample: false, invTheta: 0.0f)) results.Add((ToPieces(path), score));
        return results;
    }

    /// <summary>Port of <c>SampleEncode</c>.</summary>
    public override List<EncodedPiece> SampleEncode(ReadOnlySpan<byte> normalized, float alpha)
    {
        if (Status != null || normalized.IsEmpty) return [];
        return ToPieces(BuildLattice(normalized).Sample(alpha));
    }

    /// <summary>Port of <c>SampleEncodeAndScore</c>: <paramref name="samples"/> samples with their log probabilities, or,
    /// without replacement (<paramref name="wor"/>), with the log of their inclusion probabilities (the best path first,
    /// with 0, if <paramref name="includeBest"/>).</summary>
    public override List<(List<EncodedPiece> Pieces, float Score)> SampleEncodeAndScore(ReadOnlySpan<byte> normalized, float alpha, int samples,
        bool wor, bool includeBest)
    {
        if (Status != null || normalized.IsEmpty) return [];
        var results = new List<(List<EncodedPiece> Pieces, float Score)>();
        var lattice = BuildLattice(normalized);
        var forward = lattice.ForwardAlgorithm(alpha);
        float marginal = forward[lattice.EosNode.NodeId];
        if (includeBest)
        {
            if (!wor) return []; // "include_best not supported for wor false"
            // The inclusion probability of the best path, which is always included, is 1.
            results.Add((ToPieces(lattice.Viterbi().Path), 0.0f));
        }
        if (wor)
        {
            // Draws k + 1 samples: the perturbed score of the (k + 1)-th is needed.
            var nbestSamples = lattice.NBest(samples + 1, sample: true, invTheta: alpha);
            if (includeBest)
            {
                // Removes the best result from the samples if it is there.
                var bestPath = lattice.Viterbi().Path;
                int indexOfBest = nbestSamples.FindIndex(s => s.Path.SequenceEqual(bestPath));
                if (indexOfBest >= 0) nbestSamples.RemoveAt(indexOfBest);
                else if (nbestSamples.Count > 0) nbestSamples.RemoveAt(nbestSamples.Count - 1);
            }
            // No additional samples (e.g. only one path exists): the best path added above.
            if (nbestSamples.Count == 0) return results;
            // The perturbed score of the (k + 1)-th element gives the inclusion probabilities.
            double kappa = nbestSamples[^1].Score;
            nbestSamples.RemoveAt(nbestSamples.Count - 1);
            foreach (var (path, _) in nbestSamples)
            {
                float score = 0.0f;
                foreach (var node in path) score += alpha * node.Score;
                results.Add((ToPieces(path), score - marginal));
            }
            // The inclusion probabilities of the samples other than the best path.
            for (int i = 0; i < results.Count; i++)
            {
                if (results[i].Score == 0.0f) continue;
                double x = results[i].Score - kappa;
                double y = Math.Exp(x);
                // Series expansion of the log Gumbel survival function up to eps.
                double inclusionProb = x <= -10 ? x - y / 2 + Math.Pow(y, 2) / 24 - Math.Pow(y, 4) / 2880 : Math.Log(-ExpM1(-y));
                results[i] = (results[i].Pieces, (float)inclusionProb);
            }
        }
        else
        {
            while (results.Count < samples)
            {
                var sampleLattice = BuildLattice(normalized);
                float score = 0.0f;
                var sample = sampleLattice.Sample(alpha);
                foreach (var node in sample) score += alpha * node.Score;
                results.Add((ToPieces(sample), score - marginal));
            }
        }
        return results;
    }

    // std::expm1. Port note: .NET has no expm1; exp(x) - 1 is corrected for small |x| with the classic
    // (u - 1) * x / log(u) for u = exp(x).
    private static double ExpM1(double x)
    {
        double u = Math.Exp(x);
        if (u == 1.0) return x;
        double um1 = u - 1.0;
        return um1 == -1.0 ? -1.0 : um1 * x / Math.Log(u);
    }

    /// <summary>Port of <c>CalculateEntropy</c>.</summary>
    public override float CalculateEntropy(ReadOnlySpan<byte> normalized, float alpha) => BuildLattice(normalized).CalculateEntropy(alpha);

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
