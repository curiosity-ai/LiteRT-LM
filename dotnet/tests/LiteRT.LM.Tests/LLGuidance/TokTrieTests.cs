// Ports of toktrie-1.9.1/tests/common/mod.rs, tests/test_toktrie.rs, tests/test_recognizer.rs and the #[cfg(test)]
// modules of src/toktree.rs and src/bytes.rs.

using System.Text;
using LiteRT.LM.LLGuidance.TokTrie;
using Xunit;

namespace LiteRT.LM.Tests.LLGuidance;

internal static class TrieCommon
{
    public const uint EOS_TOKEN = 25;
    public const uint VOCAB_SIZE = 26;

    public static List<byte[]> Vocab() =>
    [
        .. new[]
        {
            "", "a", "an", "ant", "app", "apple", "apply", "apps", "b", "ba", "bat", "ban", "band", "c", "ca", "cat",
            "car", "card", "d", "do", "dog", "dot", "e", " ", "th", "the",
        }.Select(Encoding.ASCII.GetBytes),
    ];

    public static TokTrie BuildTestTrie() => TokTrie.From(new TokRxInfo(VOCAB_SIZE, EOS_TOKEN), Vocab());

    public static List<uint> AllowedSet(SimpleVob vob)
    {
        var v = new List<uint>();
        for (uint i = 0; i < VOCAB_SIZE; i++)
            if (vob.IsAllowed(i)) v.Add(i);
        return v;
    }

    public static byte[] B(string s) => Encoding.ASCII.GetBytes(s);
}

/// <summary>Accepts only lowercase ASCII letters.</summary>
internal struct AlphaOnly : IFunctionalRecognizer<FunctionalAnythingGoes.Unit>
{
    public readonly FunctionalAnythingGoes.Unit Initial() => default;

    public readonly bool TryAppend(FunctionalAnythingGoes.Unit state, byte b, out FunctionalAnythingGoes.Unit next)
    {
        next = state;
        return b is >= (byte)'a' and <= (byte)'z';
    }

    public readonly string? GetError(FunctionalAnythingGoes.Unit state) => "AlphaOnly: expected lowercase ASCII letter (a-z)";
}

/// <summary>Accepts /^ca[a-z]?$/ prefixes (state = number of bytes consumed).</summary>
internal struct CaPrefix : IFunctionalRecognizer<byte>
{
    public readonly byte Initial() => 0;

    public readonly bool TryAppend(byte state, byte b, out byte next)
    {
        next = 0;
        switch (state)
        {
            case 0 when b == 'c': next = 1; return true;
            case 1 when b == 'a': next = 2; return true;
            case 2 when b is >= (byte)'a' and <= (byte)'z': next = 3; return true;
            default: return false;
        }
    }

    public readonly string? GetError(byte state) => state switch
    {
        0 => "CaPrefix: expected 'c'",
        1 => "CaPrefix: expected 'a' after 'c'",
        2 => "CaPrefix: expected lowercase letter after \"ca\"",
        3 => "CaPrefix: pattern complete, no further bytes accepted",
        _ => $"CaPrefix: unexpected state {state}",
    };
}

/// <summary>Accepts at most max_len bytes (a direct IRecognizer implementation).</summary>
internal sealed class MaxLenRecognizer(int maxLen) : IRecognizer
{
    private readonly List<int> _stack = [0];

    public bool CancellationEnabled() => false;
    public bool CancellationRequested() => false;
    public void TrieStarted(string dbgLbl) { }
    public void SaveStats(int nodesWalked) { }

    public void PopBytes(int num) => _stack.RemoveRange(_stack.Count - num, num);

    public void Collapse()
    {
        var top = _stack[^1];
        _stack.Clear();
        _stack.Add(top);
    }

    public void TrieFinished() => _stack.RemoveRange(1, _stack.Count - 1);

    public bool TryPushByte(byte b)
    {
        var depth = _stack[^1];
        if (depth < maxLen)
        {
            _stack.Add(depth + 1);
            return true;
        }
        return false;
    }

    public string? GetError() =>
        _stack[^1] >= maxLen ? $"MaxLenRecognizer: reached maximum length of {maxLen} bytes" : null;
}

public class TokTrieSampleTests
{
    [Fact]
    public void TestConstructionAndLookups()
    {
        var trie = TrieCommon.BuildTestTrie();
        Assert.Equal((int)TrieCommon.VOCAB_SIZE, trie.VocabSize);
        Assert.Equal(""u8.ToArray(), trie.Token(0).ToArray());
        Assert.Equal("a"u8.ToArray(), trie.Token(1).ToArray());
        Assert.Equal("apple"u8.ToArray(), trie.Token(5).ToArray());
        Assert.Equal("cat"u8.ToArray(), trie.Token(15).ToArray());
        Assert.Equal("the"u8.ToArray(), trie.Token(25).ToArray());
        Assert.Equal(15u, trie.TokenId("cat"u8));
        Assert.Equal(12u, trie.TokenId("band"u8));
        Assert.Equal(25u, trie.TokenId("the"u8));
        Assert.Null(trie.TokenId("catz"u8));
        Assert.Null(trie.TokenId("ap"u8));
        Assert.Null(trie.TokenId("appl"u8));
    }

    [Fact]
    public void TestDecode()
    {
        var trie = TrieCommon.BuildTestTrie();
        Assert.Equal("cat dog"u8.ToArray(), trie.Decode([15, 23, 20]));
        Assert.Equal("the app"u8.ToArray(), trie.Decode([25, 23, 4]));
        Assert.Equal("apple"u8.ToArray(), trie.Decode([5]));
        Assert.Equal("<[0]>cat"u8.ToArray(), trie.Decode([0, 15]));
    }

    [Fact]
    public void TestGreedyTokenize()
    {
        var trie = TrieCommon.BuildTestTrie();
        Assert.Equal([5u], trie.GreedyTokenize("apple"u8));
        Assert.Equal([3u], trie.GreedyTokenize("ant"u8));
        Assert.Equal([25u, 23, 15], trie.GreedyTokenize("the cat"u8));
        Assert.Equal([12u], trie.GreedyTokenize("band"u8));
        Assert.Equal([11u, 2, 1], trie.GreedyTokenize("banana"u8));
        Assert.Equal([17u], trie.GreedyTokenize("card"u8));
    }

    [Fact]
    public void TestTrieNavigation()
    {
        var trie = TrieCommon.BuildTestTrie();
        var root = trie.Root;
        var rootChildBytes = new List<byte>();
        foreach (var c in trie.NodeChildren(root)) rootChildBytes.Add(trie.Node(c).Byte);
        Assert.Equal(" abcdet"u8.ToArray(), rootChildBytes.ToArray());

        var nodeA = trie.ChildAtByte(root, (byte)'a');
        Assert.True(nodeA >= 0);
        Assert.Equal(1u, trie.Node(nodeA).TokenId);
        var nodeAp = trie.ChildAtByte(nodeA, (byte)'p');
        Assert.Null(trie.Node(nodeAp).TokenId);
        var nodeApp = trie.ChildAtByte(nodeAp, (byte)'p');
        Assert.Equal(4u, trie.Node(nodeApp).TokenId);

        var nodeApp2 = trie.ChildAtBytes(root, "app"u8);
        Assert.Equal(4u, trie.Node(nodeApp2).TokenId);

        var appChildBytes = new List<byte>();
        foreach (var c in trie.NodeChildren(nodeApp)) appChildBytes.Add(trie.Node(c).Byte);
        Assert.Equal("ls"u8.ToArray(), appChildBytes.ToArray());

        Assert.True(trie.ChildAtByte(root, (byte)'z') < 0);
    }

    [Fact]
    public void TestAddBiasAlphaOnly()
    {
        var trie = TrieCommon.BuildTestTrie();
        var set = trie.AllocTokenSet();
        var rec = StackRecognizer<FunctionalAnythingGoes.Unit, AlphaOnly>.From(new AlphaOnly());
        trie.AddBias(ref rec, set, ""u8);
        var expected = Enumerable.Range(1, 22).Concat(Enumerable.Range(24, 2)).Select(x => (uint)x).ToList();
        Assert.Equal(expected, TrieCommon.AllowedSet(set));
        Assert.False(set.IsAllowed(23));
        Assert.True(set.IsAllowed(15));
    }

    [Fact]
    public void TestAddBiasWithPrefixConstraint()
    {
        var trie = TrieCommon.BuildTestTrie();
        var set = trie.AllocTokenSet();
        var rec = StackRecognizer<byte, CaPrefix>.From(new CaPrefix());
        trie.AddBias(ref rec, set, ""u8);
        Assert.Equal([13u, 14, 15, 16], TrieCommon.AllowedSet(set));
    }

    [Fact]
    public void TestAddBiasWithStartPrefix()
    {
        var trie = TrieCommon.BuildTestTrie();
        var set = trie.AllocTokenSet();
        var goes = new AnythingGoes();
        trie.AddBias(ref goes, set, "app"u8);
        Assert.Equal([1u, 4, 5, 6, 7], TrieCommon.AllowedSet(set));
    }

    [Fact]
    public void TestPrefixTokenId()
    {
        var trie = TrieCommon.BuildTestTrie();
        Assert.Equal((5u, 5), trie.PrefixTokenId("apple"u8));
        Assert.Equal((5u, 5), trie.PrefixTokenId("applesauce"u8));
        Assert.Equal((4u, 3), trie.PrefixTokenId("application"u8));
        Assert.Equal((11u, 3), trie.PrefixTokenId("banter"u8));
        Assert.Equal((25u, 3), trie.PrefixTokenId("them"u8));
        Assert.Equal((19u, 2), trie.PrefixTokenId("doodle"u8));
    }

    [Fact]
    public void TestAllPrefixes()
    {
        var trie = TrieCommon.BuildTestTrie();
        Assert.Equal([1u, 4, 5], trie.AllPrefixes("apple"u8));
        Assert.Equal([8u, 9, 11, 12], trie.AllPrefixes("band"u8));
        Assert.Equal([13u, 14, 16, 17], trie.AllPrefixes("card"u8));
        Assert.Equal([24u, 25], trie.AllPrefixes("the"u8));
        Assert.Equal([18u, 19, 20], trie.AllPrefixes("dog"u8));
        Assert.Empty(trie.AllPrefixes("xyz"u8));
    }

    [Fact]
    public void TestHasValidExtensions()
    {
        var trie = TrieCommon.BuildTestTrie();
        var goes = new AnythingGoes();
        Assert.True(trie.HasValidExtensions(ref goes, "app"u8));
        Assert.False(trie.HasValidExtensions(ref goes, "apple"u8));
        Assert.True(trie.HasValidExtensions(ref goes, "ba"u8));
        Assert.False(trie.HasValidExtensions(ref goes, "xyz"u8));
        var rec = StackRecognizer<FunctionalAnythingGoes.Unit, AlphaOnly>.From(new AlphaOnly());
        Assert.True(trie.HasValidExtensions(ref rec, "app"u8));
        Assert.False(trie.HasValidExtensions(ref goes, " "u8));
    }

    [Fact]
    public void TestSortedTokens()
    {
        var trie = TrieCommon.BuildTestTrie();
        var sorted = trie.SortedTokens();
        var sortedBytes = sorted.Select(x => Encoding.ASCII.GetString(x.Bytes)).ToList();
        Assert.Equal(
        [
            " ", "a", "an", "ant", "app", "apple", "apply", "apps", "b", "ba", "ban", "band", "bat", "c", "ca", "car",
            "card", "cat", "d", "do", "dog", "dot", "e", "th", "the",
        ], sortedBytes);
        Assert.Equal([23u, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 10, 13, 14, 16, 17, 15, 18, 19, 20, 21, 22, 24, 25],
            sorted.Select(x => x.TokenId).ToList());
    }
}

public class RecognizerSampleTests
{
    [Fact]
    public void SampleStatelessFunctionalRecognizer()
    {
        var trie = TrieCommon.BuildTestTrie();
        var set = trie.AllocTokenSet();
        var rec = StackRecognizer<FunctionalAnythingGoes.Unit, AlphaOnly>.From(new AlphaOnly());
        trie.AddBias(ref rec, set, ""u8);
        var expected = Enumerable.Range(1, 22).Concat(Enumerable.Range(24, 2)).Select(x => (uint)x).ToList();
        Assert.Equal(expected, TrieCommon.AllowedSet(set));
        Assert.False(set.IsAllowed(23));
        Assert.True(set.IsAllowed(15));
        Assert.True(set.IsAllowed(5));
    }

    [Fact]
    public void SampleStatefulFunctionalRecognizer()
    {
        var trie = TrieCommon.BuildTestTrie();
        var set = trie.AllocTokenSet();
        var rec = StackRecognizer<byte, CaPrefix>.From(new CaPrefix());
        trie.AddBias(ref rec, set, ""u8);
        Assert.Equal([13u, 14, 15, 16], TrieCommon.AllowedSet(set));
    }

    [Fact]
    public void SampleStackRecognizerApi()
    {
        var rec = StackRecognizer<byte, CaPrefix>.From(new CaPrefix());
        Assert.Equal(0, rec.Recognizer().Initial());
        var trie = TrieCommon.BuildTestTrie();
        var set = trie.AllocTokenSet();
        trie.AddBias(ref rec, set, ""u8);
        Assert.Equal(4, TrieCommon.AllowedSet(set).Count);
        rec.Reset();
        var set2 = trie.AllocTokenSet();
        trie.AddBias(ref rec, set2, ""u8);
        Assert.Equal(TrieCommon.AllowedSet(set), TrieCommon.AllowedSet(set2));
    }

    [Fact]
    public void SampleAnythingGoes()
    {
        var trie = TrieCommon.BuildTestTrie();
        var set1 = trie.AllocTokenSet();
        var goes = new AnythingGoes();
        trie.AddBias(ref goes, set1, ""u8);
        var allTokens = Enumerable.Range(1, 25).Select(x => (uint)x).ToList();
        Assert.Equal(allTokens, TrieCommon.AllowedSet(set1));
        var set2 = trie.AllocTokenSet();
        var rec = StackRecognizer<FunctionalAnythingGoes.Unit, FunctionalAnythingGoes>.From(new FunctionalAnythingGoes());
        trie.AddBias(ref rec, set2, ""u8);
        Assert.Equal(allTokens, TrieCommon.AllowedSet(set2));
    }

    [Fact]
    public void SampleAddBiasWithStartPrefix()
    {
        var trie = TrieCommon.BuildTestTrie();
        var set = trie.AllocTokenSet();
        var goes = new AnythingGoes();
        trie.AddBias(ref goes, set, "app"u8);
        Assert.Equal([1u, 4, 5, 6, 7], TrieCommon.AllowedSet(set));
        var set2 = trie.AllocTokenSet();
        var rec = StackRecognizer<FunctionalAnythingGoes.Unit, AlphaOnly>.From(new AlphaOnly());
        trie.AddBias(ref rec, set2, "ba"u8);
        Assert.Equal([8u, 9, 10, 11, 12], TrieCommon.AllowedSet(set2));
    }

    [Fact]
    public void SampleHasValidExtensions()
    {
        var trie = TrieCommon.BuildTestTrie();
        var rec = StackRecognizer<FunctionalAnythingGoes.Unit, AlphaOnly>.From(new AlphaOnly());
        Assert.True(trie.HasValidExtensions(ref rec, "app"u8));
        rec = StackRecognizer<FunctionalAnythingGoes.Unit, AlphaOnly>.From(new AlphaOnly());
        Assert.False(trie.HasValidExtensions(ref rec, "apple"u8));
        var goes = new AnythingGoes();
        Assert.False(trie.HasValidExtensions(ref goes, "xyz"u8));
        var ca = StackRecognizer<byte, CaPrefix>.From(new CaPrefix());
        Assert.False(trie.HasValidExtensions(ref ca, "c"u8));
        rec = StackRecognizer<FunctionalAnythingGoes.Unit, AlphaOnly>.From(new AlphaOnly());
        Assert.True(trie.HasValidExtensions(ref rec, "ba"u8));
    }

    [Fact]
    public void SampleDirectRecognizerImpl()
    {
        var trie = TrieCommon.BuildTestTrie();
        var set = trie.AllocTokenSet();
        var rec = new MaxLenRecognizer(2);
        trie.AddBias(ref rec, set, ""u8);
        Assert.Equal([1u, 2, 8, 9, 13, 14, 18, 19, 22, 23, 24], TrieCommon.AllowedSet(set));
    }

    [Fact]
    public void SampleCombiningTokenSets()
    {
        var trie = TrieCommon.BuildTestTrie();
        var setAlpha = trie.AllocTokenSet();
        var recAlpha = StackRecognizer<FunctionalAnythingGoes.Unit, AlphaOnly>.From(new AlphaOnly());
        trie.AddBias(ref recAlpha, setAlpha, ""u8);
        var setCa = trie.AllocTokenSet();
        var recCa = StackRecognizer<byte, CaPrefix>.From(new CaPrefix());
        trie.AddBias(ref recCa, setCa, ""u8);
        var intersection = setAlpha.Clone();
        intersection.And(setCa);
        Assert.Equal([13u, 14, 15, 16], TrieCommon.AllowedSet(intersection));
        var diff = setAlpha.Clone();
        diff.Sub(setCa);
        var diffSet = TrieCommon.AllowedSet(diff);
        Assert.DoesNotContain(13u, diffSet);
        Assert.DoesNotContain(15u, diffSet);
        Assert.Contains(1u, diffSet);
        Assert.Contains(5u, diffSet);
    }

    [Fact]
    public void SampleGetErrorAlphaOnly()
    {
        var rec = StackRecognizer<FunctionalAnythingGoes.Unit, AlphaOnly>.From(new AlphaOnly());
        Assert.Equal("AlphaOnly: expected lowercase ASCII letter (a-z)", rec.GetError());
        Assert.True(rec.TryPushByte((byte)'h'));
        Assert.Equal("AlphaOnly: expected lowercase ASCII letter (a-z)", rec.GetError());
    }

    [Fact]
    public void SampleGetErrorCaPrefix()
    {
        var rec = StackRecognizer<byte, CaPrefix>.From(new CaPrefix());
        Assert.Equal("CaPrefix: expected 'c'", rec.GetError());
        Assert.True(rec.TryPushByte((byte)'c'));
        Assert.Equal("CaPrefix: expected 'a' after 'c'", rec.GetError());
        Assert.True(rec.TryPushByte((byte)'a'));
        Assert.Equal("CaPrefix: expected lowercase letter after \"ca\"", rec.GetError());
        Assert.True(rec.TryPushByte((byte)'t'));
        Assert.Equal("CaPrefix: pattern complete, no further bytes accepted", rec.GetError());
        Assert.False(rec.TryPushByte((byte)'a'));
        Assert.False(rec.TryPushByte((byte)'z'));
    }

    [Fact]
    public void SampleGetErrorMaxLen()
    {
        var rec = new MaxLenRecognizer(2);
        Assert.Null(rec.GetError());
        Assert.True(rec.TryPushByte((byte)'x'));
        Assert.Null(rec.GetError());
        Assert.True(rec.TryPushByte((byte)'y'));
        Assert.Equal("MaxLenRecognizer: reached maximum length of 2 bytes", rec.GetError());
        Assert.False(rec.TryPushByte((byte)'z'));
        rec.PopBytes(1);
        Assert.Null(rec.GetError());
    }
}

/// <summary>Port of the #[cfg(test)] module of toktree.rs.</summary>
public class TokTreeInternalTests
{
    private sealed class CountingRecognizer : IRecognizer
    {
        public bool Enabled;
        public bool Cancelled;
        public int? CancelAt;
        public bool Accept;
        public int Visits;
        public int CancellationChecks;
        public int Stats;
        public int Started;
        public int Finished;
        public int StackDepth;

        public bool CancellationEnabled() => Enabled;

        public bool CancellationRequested()
        {
            CancellationChecks++;
            return Cancelled;
        }

        public void PopBytes(int count) => StackDepth -= count;
        public void Collapse() => StackDepth = StackDepth > 0 ? 1 : 0;

        public void TrieFinished()
        {
            Finished++;
            StackDepth = 0;
        }

        public void TrieStarted(string label) => Started++;

        public bool TryPushByte(byte b)
        {
            Visits++;
            StackDepth += Accept ? 1 : 0;
            if (CancelAt == Visits) Cancelled = true;
            return Accept;
        }

        public string? GetError() => null;
        public void SaveStats(int count) => Stats += count;
    }

    private const int CHUNK = TokTrie.TRIE_CANCELLATION_CHUNK;

    private static TokTrie WideTestTrie()
    {
        var tokens = new List<byte[]>();
        for (var first = 0; first < 64; first++)
        for (var second = 0; second < 64; second++)
            tokens.Add([(byte)first, (byte)second]);
        return TokTrie.From(new TokRxInfo((uint)tokens.Count, 0), tokens);
    }

    private static TokTrie RejectedSubtreeTrie()
    {
        var tokens = new List<byte[]>();
        for (var first = 0; first < 64; first++)
        for (var second = 0; second < 64; second++)
            tokens.Add([0, (byte)first, (byte)second]);
        for (var second = 0; second < 16; second++) tokens.Add([1, (byte)second]);
        return TokTrie.From(new TokRxInfo((uint)tokens.Count, 0), tokens);
    }

    private static TokTrie PrefixedWideTestTrie()
    {
        var tokens = new List<byte[]>();
        for (var first = 0; first < 64; first++)
        for (var second = 0; second < 64; second++)
            tokens.Add([0, (byte)first, (byte)second]);
        return TokTrie.From(new TokRxInfo((uint)tokens.Count, 0), tokens);
    }

    private static TokTrie MakeTestTrie(uint eos) =>
        TokTrie.From(new TokRxInfo(4, eos), [TrieCommon.B("a"), TrieCommon.B("b"), TrieCommon.B("c"), TrieCommon.B("d")]);

    [Fact]
    public void TestDefaultSingleEos()
    {
        var trie = MakeTestTrie(2);
        Assert.Equal(2u, trie.EosToken);
        Assert.Equal([2u], trie.EosTokens.ToArray());
    }

    [Fact]
    public void EnabledAndDisabledWalksReturnEqualCompleteMasks()
    {
        var trie = WideTestTrie();
        var disabled = new CountingRecognizer { Accept = true };
        var enabled = new CountingRecognizer { Enabled = true, Accept = true };
        var disabledMask = trie.AllocTokenSet();
        var enabledMask = trie.AllocTokenSet();
        disabledMask.AllowToken(17);
        enabledMask.AllowToken(17);
        trie.AddBias(ref disabled, disabledMask, []);
        trie.AddBias(ref enabled, enabledMask, []);
        Assert.Equal(disabledMask, enabledMask);
        Assert.Equal(disabled.Visits, enabled.Visits);
        Assert.Equal(0, disabled.CancellationChecks);
        Assert.Equal(1, disabled.Finished);
        Assert.Equal(1, enabled.Finished);
    }

    [Fact]
    public void CancellationStopsAfterABoundedChunkAndKeepsScratchBits()
    {
        var trie = WideTestTrie();
        var rec = new CountingRecognizer { Enabled = true, CancelAt = 11, Accept = true };
        var mask = trie.AllocTokenSet();
        mask.AllowToken(4095);
        trie.AddBias(ref rec, mask, []);
        Assert.Equal(CHUNK, rec.Visits);
        Assert.True(rec.Stats <= CHUNK + 1);
        Assert.True(mask.IsAllowed(4095));
        Assert.False(mask.IsAllowed(3000));
        Assert.Equal(1, rec.Finished);
        Assert.Equal(0, rec.StackDepth);
        Assert.False(mask.IsAllowed((uint)trie.VocabSize));
    }

    [Fact]
    public void CancellationAtChunkEdgesWaitsForTheNextPoll()
    {
        var trie = WideTestTrie();
        foreach (var (cancelAt, expectedVisits) in new[]
                 {
                     (CHUNK - 1, CHUNK), (CHUNK, CHUNK), (CHUNK + 1, CHUNK * 2), (CHUNK * 2 + 1, CHUNK * 3),
                 })
        {
            var rec = new CountingRecognizer { Enabled = true, CancelAt = cancelAt, Accept = true };
            var mask = trie.AllocTokenSet();
            trie.AddBias(ref rec, mask, []);
            Assert.True(rec.Cancelled);
            Assert.Equal(expectedVisits, rec.Visits);
            Assert.Equal(1, rec.Finished);
        }
    }

    [Fact]
    public void CancellationUnderNonemptyPrefixRestoresRecognizerStack()
    {
        var trie = PrefixedWideTestTrie();
        var rec = new CountingRecognizer { Enabled = true, CancelAt = 7, Accept = true };
        var mask = trie.AllocTokenSet();
        mask.AllowToken(4095);
        trie.AddBias(ref rec, mask, [0]);
        Assert.Equal(CHUNK, rec.Visits);
        Assert.Equal(0, rec.StackDepth);
        Assert.Equal(1, rec.Finished);
        Assert.True(mask.IsAllowed(4095));
        Assert.False(mask.IsAllowed(2048));
        Assert.False(mask.IsAllowed((uint)trie.VocabSize));
    }

    [Fact]
    public void CancellationIsCheckedAfterARejectedSubtreeSkip()
    {
        var trie = RejectedSubtreeTrie();
        var rec = new CountingRecognizer { Enabled = true, CancelAt = 1, Accept = false };
        var mask = trie.AllocTokenSet();
        trie.AddBias(ref rec, mask, []);
        Assert.Equal(1, rec.Visits);
        Assert.Equal(2, rec.Stats);
        Assert.False(mask.IsAllowed(4096));
        Assert.Equal(1, rec.Finished);
    }

    [Fact]
    public void CompletedShortWalkKeepsScratchForCallerCleanup()
    {
        var trie = MakeTestTrie(0);
        var rec = new CountingRecognizer { Enabled = true, CancelAt = 1, Accept = true };
        var mask = trie.AllocTokenSet();
        trie.AddBias(ref rec, mask, []);
        Assert.True(rec.Cancelled);
        Assert.Equal(4, rec.Visits);
        Assert.Equal(1, rec.Finished);
        Assert.Equal(4, mask.NumSet());
        Assert.False(mask.IsAllowed((uint)trie.VocabSize));
    }

    [Fact]
    public void ExtensionSearchChecksCancellationAfterMultipleChunks()
    {
        var trie = WideTestTrie();
        var rec = new CountingRecognizer { Enabled = true, CancelAt = 31, Accept = false };
        Assert.False(trie.HasValidExtensions(ref rec, []));
        Assert.True(rec.Cancelled);
        Assert.Equal(32, rec.Visits);
        Assert.Equal(1, rec.Started);
        Assert.Equal(1, rec.Finished);
        Assert.Equal(0, rec.StackDepth);
    }

    [Fact]
    public void ExtensionCancellationStopsTokenChopping()
    {
        var trie = TokTrie.From(new TokRxInfo(2, 0), [[0, 0, 0, 0], [0, 0, 0, 1]]);
        var rec = new CountingRecognizer { Enabled = true, CancelAt = 1, Accept = true };
        Assert.Equal((0, 0), trie.ChopTokens(ref rec, [0]));
        Assert.True(rec.Cancelled);
        Assert.Equal(2, rec.Started);
        Assert.Equal(2, rec.Finished);
    }

    [Fact]
    public void NonemptyPrefixAndDuplicateTokensMatchAcrossModes()
    {
        var trie = TokTrie.From(new TokRxInfo(4, 0),
            [TrieCommon.B("a"), TrieCommon.B("ab"), TrieCommon.B("ab"), TrieCommon.B("ac")]);
        var disabled = new CountingRecognizer { Accept = true };
        var enabled = new CountingRecognizer { Enabled = true, Accept = true };
        var disabledMask = trie.AllocTokenSet();
        var enabledMask = trie.AllocTokenSet();
        trie.AddBias(ref disabled, disabledMask, "a"u8);
        trie.AddBias(ref enabled, enabledMask, "a"u8);
        Assert.Equal(disabledMask, enabledMask);
        Assert.True(disabledMask.IsAllowed(0));
        Assert.True(disabledMask.IsAllowed(2));
        Assert.True(disabledMask.IsAllowed(3));
        Assert.Equal(0, disabled.StackDepth);
        Assert.Equal(0, enabled.StackDepth);
    }

    [Fact]
    public void TestWithEosTokensMultiple()
    {
        var trie = MakeTestTrie(0).WithEosTokens([1, 3]);
        Assert.Equal(1u, trie.EosToken);
        Assert.Equal([1u, 3], trie.EosTokens.ToArray());
        Assert.Equal(1u, trie.Info.TokEos);
    }

    [Fact]
    public void TestWithEosTokenBackwardsCompat()
    {
        var trie = MakeTestTrie(0).WithEosToken(2);
        Assert.Equal(2u, trie.EosToken);
        Assert.Equal([2u], trie.EosTokens.ToArray());
    }

    [Fact]
    public void TestWithInfoResetsEosTokens()
    {
        var trie = MakeTestTrie(0).WithEosTokens([1, 2]);
        var trie2 = trie.WithInfo(new TokRxInfo(4, 3));
        Assert.Equal(3u, trie2.EosToken);
        Assert.Equal([3u], trie2.EosTokens.ToArray());
    }

    [Fact]
    public void TestFilterPreservesEosTokens()
    {
        var trie = MakeTestTrie(0).WithEosTokens([1, 2]);
        var filter = trie.AllocTokenSet();
        for (uint i = 0; i < 4; i++) filter.AllowToken(i);
        Assert.Equal([1u, 2], trie.Filter(filter).EosTokens.ToArray());
    }

    [Fact]
    public void TestWithEosTokensEmptyPanics()
    {
        var e = Assert.Throws<ArgumentException>(() => MakeTestTrie(0).WithEosTokens([]));
        Assert.Contains("eos_tokens must not be empty", e.Message);
    }

    [Fact]
    public void TestEosTokenSetSingle()
    {
        var set = MakeTestTrie(2).EosTokenSet();
        Assert.True(set.IsAllowed(2));
        Assert.False(set.IsAllowed(0));
        Assert.False(set.IsAllowed(1));
        Assert.Equal(1, set.NumSet());
    }

    [Fact]
    public void TestEosTokenSetMultiple()
    {
        var set = MakeTestTrie(0).WithEosTokens([1, 3]).EosTokenSet();
        Assert.True(set.IsAllowed(1));
        Assert.True(set.IsAllowed(3));
        Assert.False(set.IsAllowed(0));
        Assert.False(set.IsAllowed(2));
        Assert.Equal(2, set.NumSet());
    }
}

/// <summary>Port of the #[cfg(test)] module of bytes.rs.</summary>
public class BytesTests
{
    [Fact] public void TestShortString() => Assert.Equal("hello", Bytes.LimitDisplay("hello", 10));
    [Fact] public void TestExactLength() => Assert.Equal("1234567890", Bytes.LimitDisplay("1234567890", 10));
    [Fact] public void TestTruncateWithEllipsis() => Assert.Equal("This is a ...", Bytes.LimitDisplay("This is a long string", 10));
    [Fact] public void TestUtf8Truncation() => Assert.Equal("😀😀...", Bytes.LimitDisplay("😀😀😀😀😀", 10));
    [Fact] public void TestUtf8PartialChar() => Assert.Equal("😀...", Bytes.LimitDisplay("😀😀😀", 7));
    [Fact] public void TestEmptyString() => Assert.Equal("", Bytes.LimitDisplay("", 10));
    [Fact] public void TestVerySmallLimit() => Assert.Equal("h...", Bytes.LimitDisplay("hello", 1));

    [Fact]
    public void TestWriteU32sExactFit()
    {
        var buf = new byte[8];
        Bytes.WriteU32sAsLeBytes([0xDEADBEEF, 0x01020304], buf);
        Assert.Equal(new byte[] { 0xEF, 0xBE, 0xAD, 0xDE, 0x04, 0x03, 0x02, 0x01 }, buf);
    }

    [Fact]
    public void TestWriteU32sDstShorterTruncates()
    {
        var buf = new byte[5];
        Bytes.WriteU32sAsLeBytes([0xDEADBEEF, 0x01020304], buf);
        Assert.Equal(new byte[] { 0xEF, 0xBE, 0xAD, 0xDE, 0x04 }, buf);
    }

    [Fact]
    public void TestWriteU32sDstLongerLeavesTail()
    {
        var buf = Enumerable.Repeat((byte)0xFF, 8).ToArray();
        Bytes.WriteU32sAsLeBytes([0x00000001], buf);
        Assert.Equal(new byte[] { 0x01, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF }, buf);
    }

    [Fact]
    public void TestWriteU32sEmptyInputs()
    {
        var buf = Enumerable.Repeat((byte)0xAA, 4).ToArray();
        Bytes.WriteU32sAsLeBytes([], buf);
        Assert.Equal(Enumerable.Repeat((byte)0xAA, 4).ToArray(), buf);
        Bytes.WriteU32sAsLeBytes([0x12345678], Span<byte>.Empty);
    }
}
