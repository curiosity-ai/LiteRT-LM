// Port of llguidance-1.9.1/src/earley/slicer.rs (SlicedBiasComputer, TokenizerSlice, topological_sort).

using System.Diagnostics;
using System.Text;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance.Earley;

internal sealed class TokenizerSlice
{
    public int Idx;
    public string RegexStr = "";
    // trie_without_child[child_idx] is a trie for all tokens in this slice, excluding the child
    public List<TokTrie.TokTrie> TrieWithoutChild = [];
    public TokTrie.TokTrie TrieWithoutChildren = null!;
    public TokTrie.TokTrie TrieWithChildren = null!;
    public SimpleVob MaskWithChildren = null!;
    public SimpleVob MaskTrimmed = null!;
    // each of these is a subset of the current one
    public List<TokenizerSlice> Children = [];

    public static TokenizerSlice FromTopoNode(TopoNode node, TokTrie.TokTrie trie, List<string> regexes)
    {
        var regex = regexes[node.Value];
        var nVocab = (uint)trie.VocabSize;
        var children = new List<TokenizerSlice>();

        var maskWithChildren = trie.AllocTokenSet();
        if (regex.Length == 0)
        {
            maskWithChildren.SetAll(true);
        }
        else
        {
            Derivre.Regex rx;
            try
            {
                rx = Derivre.Regex.New(regex);
            }
            catch (LLGuidanceException e)
            {
                throw new LLGuidanceException($"invalid regex: {RustFmt.DebugStr(regex)}: {e.Message}");
            }
            for (uint tokIdx = 0; tokIdx < nVocab; tokIdx++)
            {
                var b = trie.Token(tokIdx);
                if (!b.IsEmpty && rx.IsMatchBytes(b)) maskWithChildren.AllowToken(tokIdx);
            }
        }

        var trieWithChildren = trie.Filter(maskWithChildren);
        var maskWithoutChildren = maskWithChildren.Clone();
        var trieWithoutChild = new List<TokTrie.TokTrie>();

        foreach (var c in node.Children)
        {
            var t = FromTopoNode(c, trie, regexes);
            var m = maskWithChildren.Clone();
            m.Sub(t.MaskWithChildren);
            trieWithoutChild.Add(trieWithChildren.Filter(m));
            maskWithoutChildren.Sub(t.MaskWithChildren);
            children.Add(t);
        }

        var trieWithoutChildren = trie.Filter(maskWithoutChildren);

        // we Or this mask with result; it's possible it's quite a bit shorter than the full tokenizer size (esp. if
        // there's lots of special tokens)
        var maskTrimmed = maskWithChildren.Clone();
        maskTrimmed.TrimTrailingZeros();

        return new TokenizerSlice
        {
            Idx = node.Value,
            RegexStr = regex,
            TrieWithoutChild = trieWithoutChild,
            TrieWithoutChildren = trieWithoutChildren,
            TrieWithChildren = trieWithChildren,
            MaskWithChildren = maskWithChildren,
            MaskTrimmed = maskTrimmed,
            Children = children,
        };
    }

    private bool Matches(ref ParserRecognizer rec)
    {
        if (rec.IsCancelled() || RegexStr.Length == 0) return false;
        // set to at least 500
        const ulong budget = 1000;
        var lexerState = rec.LexerState();
        bool res;
        try
        {
            res = rec.CheckSubsume(lexerState, Idx, budget);
        }
        catch (LLGuidanceException)
        {
            res = false;
        }
        if (CancellationCheckpoints.Enabled) CancellationCheckpoints.Checkpoint("slice");
        return res;
    }

    public void TrieApply(ref ParserRecognizer rec, SimpleVob trg)
    {
        if (rec.IsCancelled()) return;
        var t0 = Stopwatch.GetTimestamp();
        TrieWithChildren.AddBias(ref rec, trg, []);
        rec.MetricsMut().SlicerLeftoverUs += Stopwatch.GetElapsedTime(t0).Ticks / 10;
    }

    // possibly sets bits corresponding to matching tokens in the current slice; returns true if it did
    public bool Apply(ref ParserRecognizer rec, SimpleVob trg)
    {
        if (rec.IsCancelled()) return false;
        if (Matches(ref rec))
        {
            if (rec.IsCancelled()) return false;
            rec.StatsMut().SlicesApplied++;
            trg.Or(MaskTrimmed);
            return true;
        }

        var numApplied = 0;
        var firstAppliedIdx = -1;
        List<int>? appliedIndices = null;
        for (var idx = 0; idx < Children.Count; idx++)
        {
            if (Children[idx].Apply(ref rec, trg))
            {
                numApplied++;
                if (numApplied == 1)
                {
                    firstAppliedIdx = idx;
                }
                else
                {
                    // we didn't do this one in the first place (to avoid allocation)
                    if (numApplied == 2) appliedIndices = [firstAppliedIdx];
                    appliedIndices!.Add(idx);
                }
            }
        }

        if (rec.IsCancelled()) return false;
        TokTrie.TokTrie toApply;
        switch (numApplied)
        {
            case 0:
                // no children applied, we leave application to the caller
                return false;
            case 1:
                // only one child applied - use the trie built exactly for this purpose
                toApply = TrieWithoutChild[firstAppliedIdx];
                break;
            default:
                // otherwise apply children that have not been applied yet; only iterate over children if we didn't
                // apply some
                if (appliedIndices!.Count < Children.Count)
                {
                    for (var idx = 0; idx < Children.Count; idx++)
                    {
                        if (!appliedIndices.Contains(idx)) Children[idx].TrieApply(ref rec, trg);
                    }
                }
                // and then we'll apply nodes for this slice only
                toApply = TrieWithoutChildren;
                break;
        }

        var t0 = Stopwatch.GetTimestamp();
        toApply.AddBias(ref rec, trg, []);
        rec.MetricsMut().SlicerLeftoverUs += Stopwatch.GetElapsedTime(t0).Ticks / 10;
        return true;
    }
}

internal sealed class TopoNode
{
    public int Value;
    public List<TopoNode> Children = [];
}

public sealed class SlicedBiasComputer : IBiasComputer
{
    private readonly TokenizerSlice _topSlice;
    private readonly List<string> _sliceRegexes;
    private readonly ITokenizerEnv _tokEnv;

    // TODO this is stupid, but there is just a few nodes in num_nodes and this only runs once; complexity O(n^3)
    private static List<TopoNode> TopologicalSort(int numNodes, HashSet<(int, int)> edges)
    {
        TopoNode BuildTree(int node, HashSet<int> visited)
        {
            visited.Add(node);
            var children = Enumerable.Range(0, numNodes).Where(child =>
                edges.Contains((child, node)) && !visited.Contains(child) &&
                !Enumerable.Range(0, numNodes).Any(desc => desc != node && !visited.Contains(desc) && edges.Contains((child, desc))))
                .ToList();
            return new TopoNode { Value = node, Children = children.ConvertAll(child => BuildTree(child, visited)) };
        }

        var roots = Enumerable.Range(0, numNodes).Where(node => !edges.Any(e => e.Item1 == node)).ToList();
        var visited = new HashSet<int>();
        return roots.ConvertAll(root => BuildTree(root, visited));
    }

    public static List<string> JsonSlices() =>
    [
        @"[\x20\x0A\x0D\x09]+",
        // r#"[1-9][0-9]*"# - seems to make things slower
        @"[^""\\\x00-\x1F\x7F]{1,10}",
        @"[^""\\\x00-\x1F\x7F]{1,30}",
        @"[^""\\\x00-\x1F\x7F]+",
    ];

    public static List<string> GeneralSlices() =>
        // to be improved in future
        JsonSlices();

    public SlicedBiasComputer(ITokenizerEnv tokEnv, IReadOnlyList<string> regexes0)
    {
        var sliceRegexes = regexes0.ToList();
        var regexes = regexes0.ToList();
        regexes.Add("");

        var edges = new HashSet<(int, int)>();
        const ulong maxFuel = 100_000;
        var builder = new RegexBuilder();
        for (var i = 0; i < regexes.Count; i++)
        {
            for (var j = 0; j < regexes.Count; j++)
            {
                if (i != j && (regexes[j].Length == 0 || builder.IsContainedIn(regexes[i], regexes[j], maxFuel))) edges.Add((i, j));
            }
        }
        var roots = TopologicalSort(regexes.Count, edges);
        if (roots.Count != 1) throw new LLGuidanceException("expected only one top-slice");

        _topSlice = TokenizerSlice.FromTopoNode(roots[0], tokEnv.TokTrie, regexes);
        _tokEnv = tokEnv;
        _sliceRegexes = sliceRegexes;
    }

    public string Stats(bool includeTokens)
    {
        var totalNodes = 0;
        var s = new StringBuilder();
        var todo = new List<TokenizerSlice> { _topSlice };
        while (todo.Count > 0)
        {
            var slice = todo[^1];
            todo.RemoveAt(todo.Count - 1);
            var trie = slice.TrieWithoutChildren;
            totalNodes += trie.Node(trie.Root).SubtreeSize;
            s.Append($"slice{slice.Idx}: ch:[{string.Join(", ", slice.Children.Select(c => c.Idx))}] /{slice.RegexStr}/ -> {trie.TrieStats()}\n");
            if (includeTokens)
            {
                foreach (var (tokIdx, b) in trie.SortedTokens())
                {
                    if (b.Length != 0) s.Append($"  tok{tokIdx}-> {trie.TokenDbg(tokIdx)}\n");
                }
            }
            todo.AddRange(slice.Children);
        }
        s.Append($"total_nodes: {totalNodes}\n");
        s.Append($"WILDCARD: {_topSlice.TrieWithChildren.TrieStats()}\n");
        return s.ToString();
    }

    public List<string> ExtraLexemes() => [.. _sliceRegexes];

    public SimpleVob ComputeBias(ref ParserRecognizer rec, ReadOnlySpan<byte> start)
    {
        var set = Trie.AllocTokenSet();
        var lexerState = rec.LexerState();
        if (_topSlice.Children.Count != 0 && start.IsEmpty && rec.Lexer().SubsumePossible(lexerState) && _topSlice.Apply(ref rec, set))
        {
            // OK! applied
        }
        else if (!rec.IsCancelled())
        {
            // if not top-level applied, or cannot apply, do it by hand
            _topSlice.TrieWithChildren.AddBias(ref rec, set, start);
        }
        return set;
    }

    public TokTrie.TokTrie Trie => _tokEnv.TokTrie;
}
