// Port of SentencePiece src/unigram_model.{h,cc}: Lattice (SetSentence, Insert, Viterbi, ForwardAlgorithm,
// CalculateEntropy, NBest with the A* search and the stochastic Gumbel search, Sample) and Model::PopulateNodes.
// Port notes: nodes are objects (upstream: a FreeList); the agenda shrinking of NBest keeps the hypotheses by reference
// instead of cloning them into a new FreeList (same hypotheses, same order). PopulateMarginal / BackwardAlgorithm
// (training only) are not ported.
using System.Diagnostics;

namespace LiteRT.LM.Tokenizer.SentencePiece;

internal sealed class Lattice
{
    internal sealed class Node
    {
        public int PieceStart;     // Byte offset of the piece in the sentence.
        public int PieceLength;    // Byte length of the piece.
        public int Pos;            // Unicode position in the sentence.
        public int Length;         // Unicode length, not UTF-8 bytes.
        public int NodeId;         // Unique id in the current lattice.
        public int Id;             // Vocab id (maybe -1 for UNK).
        public float Score;        // Logprob of this sentencepiece.
        public float BacktraceScore; // Backtrace info used in Viterbi.
        public Node? Prev;         // Best previous node on the Viterbi path.
    }

    private readonly List<Node> _nodes = [];
    private readonly List<int> _surface = []; // Byte offsets of the characters (and of the end).
    private List<Node>[] _beginNodes = [];
    private List<Node>[] _endNodes = [];

    /// <summary>The number of nodes allocated (upstream <c>node_allocator_.size()</c>).</summary>
    public int NodeCount => _nodes.Count;

    /// <summary>Unicode character length.</summary>
    public int Size => Math.Max(0, _surface.Count - 1);

    public int Surface(int pos) => _surface[pos];

    public Node BosNode => _endNodes[0][0];
    public Node EosNode => _beginNodes[Size][0];
    public List<Node> BeginNodes(int pos) => _beginNodes[pos];
    public List<Node> EndNodes(int pos) => _endNodes[pos];

    private Node NewNode()
    {
        var node = new Node { NodeId = _nodes.Count };
        _nodes.Add(node);
        return node;
    }

    public void SetSentence(ReadOnlySpan<byte> sentence)
    {
        _nodes.Clear();
        _surface.Clear();
        int at = 0;
        while (at < sentence.Length)
        {
            int mblen = Math.Min(Utf8Util.OneCharLen(sentence[at]), sentence.Length - at);
            _surface.Add(at);
            at += mblen;
        }
        _surface.Add(at);
        int len = Size;
        _beginNodes = new List<Node>[len + 1];
        _endNodes = new List<Node>[len + 1];
        for (int i = 0; i <= len; i++)
        {
            _beginNodes[i] = [];
            _endNodes[i] = [];
        }
        var bos = NewNode();
        bos.Id = -1;
        bos.Pos = 0;
        _endNodes[0].Add(bos);
        var eos = NewNode();
        eos.Id = -1;
        eos.Pos = len;
        _beginNodes[len].Add(eos);
    }

    /// <summary>Inserts a new node at [pos, pos + length - 1]; the caller sets its score and id.</summary>
    public Node Insert(int pos, int length)
    {
        var node = NewNode();
        node.Pos = pos;
        node.Length = length;
        node.PieceStart = Surface(pos);
        node.PieceLength = Surface(pos + length) - Surface(pos);
        _beginNodes[pos].Add(node);
        _endNodes[pos + length].Add(node);
        return node;
    }

    /// <summary>Port of <c>Viterbi</c>: the best path and its score (empty when no path is found).</summary>
    public (List<Node> Path, float Score) Viterbi()
    {
        int len = Size;
        for (int pos = 0; pos <= len; pos++)
        {
            foreach (var rnode in _beginNodes[pos])
            {
                rnode.Prev = null;
                float bestScore = 0.0f;
                Node? bestNode = null;
                foreach (var lnode in _endNodes[pos])
                {
                    float score = lnode.BacktraceScore + rnode.Score;
                    if (bestNode == null || score > bestScore)
                    {
                        bestNode = lnode;
                        bestScore = score;
                    }
                }
                if (bestNode == null) return ([], 0.0f); // "Failed to find the best path in Viterbi."
                rnode.Prev = bestNode;
                rnode.BacktraceScore = bestScore;
            }
        }
        var results = new List<Node>();
        float total = _beginNodes[len][0].BacktraceScore;
        for (var node = _beginNodes[len][0].Prev; node!.Prev != null; node = node.Prev) results.Add(node);
        results.Reverse();
        return (results, total);
    }

    // LogSumExp: log(exp(x) + exp(y)); y in init mode.
    private static float LogSumExp(float x, float y, bool initMode)
    {
        if (initMode) return y;
        float vmin = Math.Min(x, y), vmax = Math.Max(x, y);
        const float minusLogEpsilon = 50;
        if (vmax > vmin + minusLogEpsilon) return vmax;
        return (float)(vmax + Math.Log(Math.Exp((double)(vmin - vmax)) + 1.0));
    }

    /// <summary>Port of <c>ForwardAlgorithm</c>.</summary>
    public float[] ForwardAlgorithm(float invTheta)
    {
        int len = Size;
        var alpha = new float[_nodes.Count];
        for (int pos = 0; pos <= len; pos++)
        {
            foreach (var rnode in _beginNodes[pos])
            {
                var ends = _endNodes[pos];
                foreach (var lnode in ends)
                    alpha[rnode.NodeId] = LogSumExp(alpha[rnode.NodeId], invTheta * lnode.Score + alpha[lnode.NodeId], lnode == ends[0]);
            }
        }
        return alpha;
    }

    /// <summary>Port of <c>CalculateEntropy</c>.</summary>
    public float CalculateEntropy(float invTheta)
    {
        int len = Size;
        // alpha[node_id] is the marginal prob of the sequence up to the start of the node; H the entropy.
        var h = new float[_nodes.Count];
        var alpha = ForwardAlgorithm(invTheta);
        for (int pos = 0; pos <= len; pos++)
        {
            foreach (var rnode in _beginNodes[pos])
            {
                foreach (var lnode in _endNodes[pos])
                {
                    // Contribution each lnode makes = p(lnode) * (H(lnode) + log p(lnode)), p(lnode) normalised by the
                    // marginal contribution it makes.
                    float lnodeTransitionProb = invTheta * lnode.Score + alpha[lnode.NodeId] - alpha[rnode.NodeId];
                    h[rnode.NodeId] += MathF.Exp(lnodeTransitionProb) * (h[lnode.NodeId] + lnodeTransitionProb);
                }
            }
        }
        return -h[_beginNodes[len][0].NodeId];
    }

    // A partial path of the A* search, from EOS to `Node`.
    private sealed class Hypothesis
    {
        public required Node Node;
        public Hypothesis? Next;
        public float Fx; // The priority to pop a new hypothesis from the priority queue.
        public float Gx; // The sum of scores from EOS to the left-most node in x.
    }

    // Gumbel: a sample from a standard Gumbel distribution (-log(-log U) for U ~ U[0, 1]).
    private static float Gumbel()
    {
        const float epsilon = 1e-7f;
        var gen = SentencePieceRandom.GetRandomGenerator();
        return -MathF.Log(-MathF.Log(SentencePieceRandom.UniformFloat(gen) + epsilon));
    }

    /// <summary>The time limit of an NBest search (upstream <c>GetNBestTimeout</c>, 30 s): when the agenda has to be
    /// shrunk after it, the search falls back to the Viterbi path.</summary>
    internal static int NBestTimeoutMilliseconds { get; set; } = 30000;

    /// <summary>Port of <c>NBest</c>: the n best paths (A*), or n samples without replacement (stochastic beam
    /// search with Gumbel perturbations) if <paramref name="sample"/>.</summary>
    public List<(List<Node> Path, float Score)> NBest(int nbestSize, bool sample, float invTheta)
    {
        if (nbestSize < 1) return []; // "nbest_size >= 1. Returns empty result."
        if (nbestSize == 1 && !sample) return [Viterbi()];

        int timeoutMs = NBestTimeoutMilliseconds;
        long start = Stopwatch.GetTimestamp();
        // f(x) = g(x) + h(x): g(x) the sum of scores from EOS to the left-most node in x, h(x) the largest score from
        // x to BOS (exact from the left-to-right Viterbi search).
        var agenda = new LibstdcxxPriorityQueue<Hypothesis>((h1, h2) => h1.Fx < h2.Fx);
        var results = new List<(List<Node> Path, float Score)>();
        var eos = new Hypothesis { Node = EosNode, Next = null, Gx = 0.0f };
        var alpha = new float[_nodes.Count];
        if (sample)
        {
            // Forward algorithm for the normalising constants; f(eos) = Gumbel(0), the perturbed score of the whole
            // lattice.
            alpha = ForwardAlgorithm(invTheta);
            eos.Fx = Gumbel();
        }
        else
        {
            // Viterbi first, to fill the backtrace scores.
            Viterbi();
            eos.Fx = eos.Node.BacktraceScore;
        }
        agenda.Push(eos);
        var probs = new List<float>();
        var perturbedProbs = new List<float>();
        var adjustedProbs = new List<double>();
        while (!agenda.IsEmpty)
        {
            var top = agenda.Top;
            agenda.Pop();
            var node = top.Node;
            // Reaches BOS.
            if (node == BosNode)
            {
                var path = new List<Node>();
                for (var n = top.Next; n!.Next != null; n = n.Next) path.Add(n.Node);
                results.Add((path, top.Fx));
                if (results.Count == nbestSize) break;
                continue;
            }

            var ends = EndNodes(node.Pos);
            probs.Clear();
            perturbedProbs.Clear();
            adjustedProbs.Clear();
            for (int i = 0; i < ends.Count; i++)
            {
                probs.Add(0.0f);
                perturbedProbs.Add(0.0f);
                adjustedProbs.Add(0.0);
            }
            float z = alpha[node.NodeId];
            if (sample)
            {
                float maxScore = -1e8f;
                // The marginal and perturbed scores for the stochastic search.
                for (int i = 0; i < ends.Count; i++)
                {
                    var lnode = ends[i];
                    // Backwards transition score.
                    probs[i] = top.Gx + alpha[lnode.NodeId] + invTheta * lnode.Score - z;
                    perturbedProbs[i] = probs[i] + Gumbel();
                    if (perturbedProbs[i] > maxScore) maxScore = perturbedProbs[i];
                }
                // Constrains the sampled continuations to match the score of the parent (the numerically stable
                // truncated Gumbel, https://arxiv.org/pdf/1903.06059.pdf appendix B.3).
                for (int i = 0; i < adjustedProbs.Count; i++)
                {
                    float v = top.Fx - perturbedProbs[i] + Log1pF(-MathF.Exp(perturbedProbs[i] - maxScore));
                    adjustedProbs[i] = top.Fx - Math.Max(0.0f, v) - Log1pF(MathF.Exp(-Math.Abs(v)));
                }
            }

            // Expands the new nodes ending at node.Pos.
            for (int i = 0; i < ends.Count; i++)
            {
                var lnode = ends[i];
                var hyp = new Hypothesis { Node = lnode, Next = top };
                if (sample)
                {
                    hyp.Gx = probs[i];
                    hyp.Fx = (float)adjustedProbs[i];
                }
                else
                {
                    hyp.Gx = lnode.Score + top.Gx; // Just adds the node's score.
                    hyp.Fx = lnode.BacktraceScore + top.Gx; // backtrace_score is h(node).
                }
                agenda.Push(hyp);
            }

            // A long input or one with repeated phrases makes the agenda extremely big: it is shrunk.
            const int maxAgendaSize = 10000, minAgendaSize = 512;
            if (agenda.Count >= maxAgendaSize)
            {
                if (timeoutMs > 0 && Stopwatch.GetElapsedTime(start).TotalMilliseconds >= timeoutMs)
                    return [Viterbi()]; // "NBest search timed out ... Falling back to Viterbi best path."
                // Keeps the top `minAgendaSize` hypotheses (and the ones on their "next" paths).
                var newAgenda = new LibstdcxxPriorityQueue<Hypothesis>((h1, h2) => h1.Fx < h2.Fx);
                int size = Math.Min(minAgendaSize, nbestSize * 10);
                for (int i = 0; i < size; i++)
                {
                    newAgenda.Push(agenda.Top);
                    agenda.Pop();
                }
                agenda = newAgenda;
            }
        }
        return results;
    }

    // std::log1p of a float (log1pf), computed in double. Port note: .NET has no log1p; log(u) * x / (u - 1) with
    // u = 1 + x avoids the cancellation of log(1 + x) for small |x|.
    private static float Log1pF(float x)
    {
        double u = 1.0 + x;
        return (float)(u == 1.0 ? x : Math.Log(u) * x / (u - 1.0));
    }

    /// <summary>Port of <c>Sample</c>: one path drawn by its generation probability (the product of the piece
    /// probabilities, smoothed by <paramref name="invTheta"/>) with forward-filtering backward-sampling.</summary>
    public List<Node> Sample(float invTheta)
    {
        int len = Size;
        if (len == 0) return [];
        var alpha = ForwardAlgorithm(invTheta);
        var gen = SentencePieceRandom.GetRandomGenerator();
        var results = new List<Node>();
        var probs = new List<double>();
        float z = alpha[EosNode.NodeId];
        var node = EosNode;
        while (true)
        {
            probs.Clear();
            foreach (var lnode in _endNodes[node.Pos])
                probs.Add(Math.Exp((double)(alpha[lnode.NodeId] + invTheta * lnode.Score - z)));
            node = _endNodes[node.Pos][SentencePieceRandom.Discrete(gen, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(probs))];
            if (node == BosNode) break;
            z = alpha[node.NodeId];
            results.Add(node);
        }
        results.Reverse();
        return results;
    }
}
