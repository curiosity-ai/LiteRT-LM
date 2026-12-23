// Port of llguidance 1.9.1's src/cancellation.rs tests (mod tests, case for case): cancellation handles of matchers
// and token parsers, clone ownership, terminal cancellation, and cancellation requests in flight at the crate's test
// checkpoints (trie walk, forced bytes, Earley agenda, skip rows, lexer transitions, hidden lexemes, slices, result
// publication), which the port keeps behind CancellationCheckpoints (see Cancellation.cs).
//
// Port notes: a worker thread runs the interrupted operation like the Rust tests' thread::spawn; the rendezvous
// sync_channel(0) pairs become semaphores (the worker's end releases the waiting test like a dropped sender). Rust's
// drop() of handles and matchers has no counterpart (the handles stay usable, which is what those steps check).
using System.Text;
using LiteRT.LM.LLGuidance;
using LiteRT.LM.LLGuidance.TokTrie;
using Xunit;

namespace LiteRT.LM.Tests.LLGuidance;

public sealed class LlgCrateCancellationTests
{
    /// <summary>The Progress of the calling worker thread (PROGRESS): counts the visits of one checkpoint and, at the
    /// threshold, reports it and waits to be resumed.</summary>
    private sealed class Progress(string point, int threshold)
    {
        private readonly SemaphoreSlim _reached = new(0);
        private readonly SemaphoreSlim _resume = new(0);
        private volatile bool _reachedFlag;
        public int Work;

        public void Checkpoint(string p)
        {
            if (p != point) return;
            Work++;
            if (Work == threshold)
            {
                _reachedFlag = true;
                _reached.Release();
                _resume.Wait();
            }
        }

        /// <summary>The worker ended: a test still waiting for the checkpoint stops waiting (a dropped sender).</summary>
        public void Finish() => _reached.Release();

        public bool WaitReached(TimeSpan timeout)
        {
            _reached.Wait(timeout);
            return _reachedFlag;
        }

        public void Resume() => _resume.Release();
    }

    /// <summary>Runs <paramref name="operation"/> on a worker thread with <paramref name="progress"/> installed.</summary>
    private static Thread Spawn(Progress progress, Action operation)
    {
        var worker = new Thread(() =>
        {
            try
            {
                using (CancellationCheckpoints.Install(progress.Checkpoint)) operation();
            }
            finally
            {
                progress.Finish();
            }
        }, 64 << 20);
        worker.Start();
        return worker;
    }

    private static Matcher MakeMatcher(string grammar, string[] slices, bool canonical)
    {
        ITokenizerEnv env;
        if (canonical) env = ApproximateTokEnv.SingleByteEnv();
        else
        {
            var words = new List<byte[]>();
            for (int x = 0; x <= 255; x++) words.Add([(byte)x]);
            words.Add([]);
            for (int n0 = 0; n0 < 8192; n0++)
            {
                int n = n0;
                var word = new byte[4];
                for (int i = 0; i < 4; i++)
                {
                    word[i] = (byte)('a' + n % 26);
                    n /= 26;
                }
                words.Add(word);
            }
            env = new ApproximateTokEnv(TokTrie.From(new TokRxInfo((uint)words.Count, 256), words));
        }
        var factory = new ParserFactory(env, new InferenceCapabilities(), slices);
        var matcher = Matcher.Create(() => factory.CreateParser(TopLevelGrammar.FromLark(grammar))).IntoCancellable();
        Assert.False(matcher.IsError, matcher.GetError());
        return matcher;
    }

    private static TokenParser MakeTokenParser(string grammar)
    {
        var env = ApproximateTokEnv.SingleByteEnv();
        var factory = new ParserFactory(env, new InferenceCapabilities(), []);
        var parser = factory.CreateParser(TopLevelGrammar.FromLark(grammar));
        parser.StartWithoutPrompt();
        return parser;
    }

    private static uint[] Bytes(string s) => Encoding.UTF8.GetBytes(s).Select(b => (uint)b).ToArray();

    private static void AssertCancelled(Action a) => Assert.Throws<CancelledException>(a);

    private static void AssertCancelled(Exception? e) => Assert.IsType<CancelledException>(e);

    private static (Exception? Result, TokenParser Parser) InterruptTokenParser(TokenParser parser, Action<TokenParser> operation)
    {
        var handle = parser.CancellationHandle!;
        var progress = new Progress("trie", 1);
        Exception? result = null;
        var worker = Spawn(progress, () =>
        {
            try { operation(parser); }
            catch (Exception e) { result = e; }
        });
        bool reached = progress.WaitReached(TimeSpan.FromSeconds(10));
        handle.Cancel();
        progress.Resume();
        worker.Join();
        Assert.True(reached);
        return (result, parser);
    }

    [Fact]
    public void ForcedResultsKeepFailureInMatcherState()
    {
        var tested = MakeMatcher("start: \"abcdef\"", [], true);
        var expected = Bytes("abcdef");
        Assert.Equal(expected, tested.ComputeFfTokens());
        Assert.Equal(Encoding.UTF8.GetBytes("abcdef"), tested.ComputeFfBytes());
        Assert.Equal(expected, tested.ConsumeFfTokens());
        Assert.False(tested.IsError);
        Assert.False(tested.IsCancelled);
        Assert.Null(tested.GetError());
        Assert.Equal(StopReason.NoExtension, tested.StopReason);

        var cancelled = MakeMatcher("start: \"abcdef\"", [], true).IntoCancellable();
        cancelled.CancellationHandle!.Cancel();
        Assert.Empty(cancelled.ComputeFfTokens());
        Assert.Empty(cancelled.ComputeFfBytes());
        Assert.Empty(cancelled.ConsumeFfTokens());
        Assert.True(cancelled.IsError);
        Assert.True(cancelled.IsCancelled);
        Assert.Equal("operation cancelled", cancelled.GetError());
        Assert.Equal(StopReason.Cancelled, cancelled.StopReason);

        var healthyEmpty = MakeMatcher("start: /[a-z]+/", [], true);
        Assert.Empty(healthyEmpty.ComputeFfTokens());
        Assert.False(healthyEmpty.IsError);
        Assert.False(healthyEmpty.IsCancelled);
        Assert.Null(healthyEmpty.GetError());
        Assert.Equal(StopReason.NotStopped, healthyEmpty.StopReason);
    }

    [Fact]
    public void CancellationIsOptIn()
    {
        var env = ApproximateTokEnv.SingleByteEnv();
        var factory = new ParserFactory(env, new InferenceCapabilities(), []);
        var matcher = Matcher.Create(() => factory.CreateParser(TopLevelGrammar.FromLark("start: /[a-z]+/")));
        Assert.Null(matcher.CancellationHandle);
        Assert.False(matcher.IsCancelled);
        Assert.Null(matcher.Clone().CancellationHandle);
        Assert.Null(matcher.DeepClone().CancellationHandle);
        var disabledMask = matcher.Clone().ComputeMask();
        var enabled = matcher.Clone().IntoCancellable();
        Assert.Equal(disabledMask, enabled.ComputeMask());
        matcher = matcher.IntoCancellable();
        Assert.NotNull(matcher.CancellationHandle);
        matcher.CancellationHandle!.Cancel();
        Assert.True(matcher.IsCancelled);
    }

    [Fact]
    public void TokenParserClonesSnapshotCancellationIndependently()
    {
        var parser = MakeTokenParser("start: /[a-z]+/");
        Assert.Null(parser.CancellationHandle);

        var first = parser.EnableCancellation();
        var second = parser.EnableCancellation();
        var shallow = parser.Clone();

        first.Cancel();
        var deep = parser.DeepClone();
        var shallowHandle = shallow.CancellationHandle!;
        var deepHandle = deep.CancellationHandle!;
        Assert.True(second.IsCancelled);
        Assert.False(shallowHandle.IsCancelled);
        Assert.True(deepHandle.IsCancelled);
        AssertCancelled(() => parser.ComputeMask());
        shallow.ComputeMask();
        AssertCancelled(() => deep.ComputeMask());
    }

    [Fact]
    public void TokenParserDoesNotPublishMaskAfterInFlightCancellation()
    {
        var parser = MakeTokenParser("start: /[a-z]+/");
        parser.EnableCancellation();
        var (result, p) = InterruptTokenParser(parser, tp => tp.ComputeMask());
        AssertCancelled(result);
        Assert.Equal(StopReason.Cancelled, p.StopReason);
    }

    [Fact]
    public void TokenParserDoesNotPublishPartialValidationAfterCancellation()
    {
        var parser = MakeTokenParser("start: /[a-z]+/");
        parser.EnableCancellation();
        var tokens = Enumerable.Repeat((uint)'a', 32).ToArray();
        var (result, p) = InterruptTokenParser(parser, tp => tp.ValidateTokensRaw(tokens));
        AssertCancelled(result);
        Assert.Equal(StopReason.Cancelled, p.StopReason);
    }

    [Fact]
    public void MatcherAdoptsTokenParserCancellation()
    {
        var parser = MakeTokenParser("start: /[a-z]+/");
        var handle = parser.EnableCancellation();
        var matcher = new Matcher(parser);
        var independent = matcher.Clone();

        Assert.NotNull(matcher.CancellationHandle);
        handle.Cancel();
        Assert.True(matcher.IsCancelled);
        AssertCancelled(() => matcher.ComputeMask());
        independent.ComputeMask();
    }

    [Fact]
    public void TerminalCancellationAndCloneOwnership()
    {
        var original = MakeMatcher("start: /[a-z]+/", [], false);
        var shallow = original.Clone();
        var deep = original.DeepClone();
        var handle = original.CancellationHandle!;
        var secondHandle = handle;
        secondHandle.Cancel();
        secondHandle.Cancel();
        Assert.True(original.IsCancelled);
        Assert.Equal(StopReason.Cancelled, original.StopReason);
        AssertCancelled(() => original.Clone().ComputeMask());
        AssertCancelled(() => original.DeepClone().ComputeMask());
        AssertCancelled(() => original.ComputeMaskOrEos());
        AssertCancelled(() => original.ConsumeToken('a'));
        Assert.Empty(original.ComputeFfTokens());
        Assert.Empty(original.ComputeFfBytes());
        Assert.Empty(original.ConsumeFfTokens());
        Assert.True(original.IsError);
        Assert.True(original.IsCancelled);
        Assert.Equal("operation cancelled", original.GetError());
        Assert.Equal(StopReason.Cancelled, original.StopReason);
        AssertCancelled(() => original.IsAccepting());
        AssertCancelled(() => original.Reset());
        AssertCancelled(() => original.Rollback(0));
        AssertCancelled(() => original.ValidateTokens([]));
        AssertCancelled(() => original.TryConsumeTokens([]));
        AssertCancelled(() => original.Clone().ComputeMask());
        AssertCancelled(() => original.DeepClone().ComputeMask());
        Assert.Equal(shallow.ComputeMask(), deep.ComputeMask());
        secondHandle.Cancel();
        var error = Matcher.FromError("original error").IntoCancellable();
        error.CancellationHandle!.Cancel();
        Assert.False(error.IsCancelled);
        Assert.Empty(error.ComputeFfTokens());
        Assert.Empty(error.ComputeFfBytes());
        Assert.Empty(error.ConsumeFfTokens());
        Assert.True(error.IsError);
        Assert.Equal("original error", error.GetError());
        Assert.Equal(StopReason.InternalError, error.StopReason);
        Assert.Equal("original error", Assert.Throws<LLGuidanceException>(() => error.ComputeMask()).Message);
    }

    /// <summary>Both runs wait at the same checkpoint after completed parser work.</summary>
    private static (int Work, Matcher Matcher) Interrupt(Matcher matcher, string point, int threshold, bool cancel, Action<Matcher> operation)
    {
        var handle = matcher.CancellationHandle!;
        var sibling = matcher.Clone();
        var control = matcher.DeepClone();
        var progress = new Progress(point, threshold);
        Exception? result = null;
        var worker = Spawn(progress, () =>
        {
            try { operation(matcher); }
            catch (Exception e) { result = e; }
        });
        // A timeout releases the worker before joining it, so no worker is detached.
        bool reached = progress.WaitReached(TimeSpan.FromSeconds(10));
        if (cancel || !reached) handle.Cancel();
        progress.Resume();
        worker.Join();
        Assert.True(reached, $"checkpoint {point} was not reached {threshold} times");
        if (cancel)
        {
            AssertCancelled(result);
            operation(sibling);
            operation(control);
            Assert.Equal(sibling.ComputeMask(), control.ComputeMask());
        }
        else Assert.Null(result);
        return (progress.Work, matcher);
    }

    private static void Mask(Matcher matcher) => matcher.ComputeMask();

    private static void Forced(Matcher matcher)
    {
        var result = matcher.ComputeFfBytes();
        if (matcher.IsCancelled)
        {
            Assert.Empty(result);
            throw new CancelledException();
        }
    }

    private static void ConsumeForced(Matcher matcher)
    {
        var result = matcher.ConsumeFfTokens();
        if (matcher.IsCancelled)
        {
            Assert.Empty(result);
            throw new CancelledException();
        }
    }

    private static void Consume(Matcher matcher) => matcher.ConsumeToken('x');

    [Fact]
    public void CancellationInsideTrieIsBoundedAndRestoresSharedLexer()
    {
        var original = MakeMatcher("start: /[a-z]+/", [], false);
        original.ConsumeToken('a');
        var sibling = original.Clone();
        var control = original.DeepClone();
        var (fullWork, _) = Interrupt(original.DeepClone(), "trie", 128, false, Mask);
        Assert.True(fullWork > 512 + 1024, $"fixture work was only {fullWork}");
        var (cancelledWork, _) = Interrupt(original, "trie", 512, true, Mask);
        Assert.True(cancelledWork <= 512 + 1024, $"performed {cancelledWork} byte visits after a request at visit 512");
        Assert.Equal(sibling.ComputeMask(), control.ComputeMask());
    }

    [Fact]
    public void CancellationInsideShortTrieReturnsTypedError()
    {
        var original = MakeMatcher("start: /[a-z]+/", [], true);
        var (visits, cancelled) = Interrupt(original, "trie", 1, true, Mask);
        Assert.InRange(visits, 1, 1023);
        Assert.True(cancelled.IsCancelled);
    }

    [Fact]
    public void CancellationInsideForcedBytes()
    {
        string grammar = $"start: \"{new string('a', 1024)}\"";
        var original = MakeMatcher(grammar, [], true);
        var (fullWork, _) = Interrupt(original.DeepClone(), "forced", 16, false, Forced);
        var (cancelledWork, cancelled) = Interrupt(original, "forced", 16, true, Forced);
        Assert.True(cancelledWork < fullWork / 2);
        Assert.True(cancelled.IsError);
        Assert.True(cancelled.IsCancelled);
        Assert.Equal("operation cancelled", cancelled.GetError());
        Assert.Equal(StopReason.Cancelled, cancelled.StopReason);
    }

    [Fact]
    public void CancellationDuringForcedTokenConsumptionDiscardsTokens()
    {
        var original = MakeMatcher("start: \"abcdef\" /[a-z]+/", [], true);
        var (work, cancelled) = Interrupt(original, "publication", 2, true, ConsumeForced);
        Assert.Equal(2, work);
        Assert.True(cancelled.IsError);
        Assert.True(cancelled.IsCancelled);
        Assert.Equal("operation cancelled", cancelled.GetError());
        Assert.Equal(StopReason.Cancelled, cancelled.StopReason);
    }

    private static string ChoicesGrammar(bool ignoreSpaces)
    {
        string alternatives = string.Join(" | ", Enumerable.Range(0, 1000).Select(i => $"r{i}"));
        var grammar = new StringBuilder($"start: \"x\" choices\nchoices: {alternatives}\n");
        if (ignoreSpaces) grammar.Append("%ignore /[ ]+/\n");
        for (int i = 0; i < 1000; i++) grammar.Append($"r{i}: \"a{i}\"\n");
        return grammar.ToString();
    }

    [Fact]
    public void CancellationInsideEarleyPrediction()
    {
        var original = MakeMatcher(ChoicesGrammar(false), [], false);
        var (fullWork, _) = Interrupt(original.DeepClone(), "agenda", 32, false, Consume);
        var (cancelledWork, _) = Interrupt(original, "agenda", 32, true, Consume);
        Assert.True(cancelledWork < fullWork / 2);
    }

    [Fact]
    public void CancellationWhileCopyingSkipRowDoesNotPanic()
    {
        var env = ApproximateTokEnv.SingleByteEnv();
        var factory = new ParserFactory(env, new InferenceCapabilities(), []);
        factory.Quiet();
        var parser = factory.CreateParser(TopLevelGrammar.FromLark(ChoicesGrammar(true)));
        parser.StartWithoutPrompt();
        parser.Parser.ApplyToken("x"u8, 'x');
        parser.Parser.ApplyToken(" "u8, ' ');

        var handle = new CancellationHandle();
        parser.Parser.SetCancellationHandle(handle);
        var progress = new Progress("skip", 32);
        Exception? result = null;
        var worker = Spawn(progress, () =>
        {
            try { parser.Parser.ApplyToken("a"u8, 'a'); }
            catch (Exception e) { result = e; }
        });

        Assert.True(progress.WaitReached(TimeSpan.FromSeconds(10)));
        handle.Cancel();
        progress.Resume();
        worker.Join();
        AssertCancelled(result);
    }

    [Fact]
    public void CancellationInsideLexerDoesNotPublishPartialTransition()
    {
        string grammar = string.Join(" | ", Enumerable.Range(0, 128).Select(i => $"/[a-z]{{{i + 1}}}/"));
        var original = MakeMatcher($"start: {grammar}", [], false);
        original.ConsumeToken('a');
        var sibling = original.Clone();
        var control = original.DeepClone();
        Interrupt(original, "lexer", 8, true, Mask);
        Assert.Equal(sibling.ComputeMask(), control.ComputeMask());
    }

    [Fact]
    public void CancellationInsideStartTransitionPreservesSharedCache()
    {
        string choices = string.Join(" | ", Enumerable.Range(1, 128).Select(n => $"/[b-z]{{{n}}}/"));
        string grammar = $"start: /a+/ choices\nchoices: {choices}";
        var original = MakeMatcher(grammar, [], false);
        original.ConsumeToken('a');
        static void StartNextLexeme(Matcher matcher) => matcher.ConsumeToken('b');
        var (fullWork, _) = Interrupt(original.DeepClone(), "start_transition", 8, false, StartNextLexeme);
        var (cancelledWork, _) = Interrupt(original, "start_transition", 8, true, StartNextLexeme);
        Assert.True(cancelledWork < fullWork / 2, $"{cancelledWork} / {fullWork}");
    }

    private const string Stop = "abcdefghijklmnopqrstuvwxyz";

    private static void FinishStop(Matcher matcher) => matcher.ConsumeToken('z');

    [Fact]
    public void CancellationInsideHiddenReplayRestoresStack()
    {
        string grammar = $"start: text \"{Stop}\" \"!\"\ntext[stop=\"{Stop}\"]: /x+/\n";
        var original = MakeMatcher(grammar, [], false);
        original.ConsumeTokens(Bytes("x" + Stop[..^1]));
        var (fullWork, _) = Interrupt(original.DeepClone(), "hidden", 4, false, FinishStop);
        var (cancelledWork, _) = Interrupt(original, "hidden", 4, true, FinishStop);
        Assert.True(cancelledWork < fullWork / 2);
    }

    [Fact]
    public void CancellationAtHiddenRecursiveAdvanceRestoresStack()
    {
        string grammar = $"start: text ending \"!\"\ntext[stop=\"{Stop}\"]: /x+/\nending[stop=\"\"]: \"{Stop}\"\n";
        var original = MakeMatcher(grammar, [], false);
        original.ConsumeTokens(Bytes("x" + Stop[..^1]));
        Interrupt(original.DeepClone(), "hidden_recursive", 1, false, FinishStop);
        Interrupt(original, "hidden_recursive", 1, true, FinishStop);
    }

    [Fact]
    public void CancellationAtMaskPublicationDiscardsCompleteResult()
    {
        var original = MakeMatcher("start: /[a-z]+/", [], false);
        Interrupt(original.DeepClone(), "publication", 1, false, Mask);
        Interrupt(original, "publication", 1, true, Mask);
    }

    [Fact]
    public void CancellationAtForcedResultPublicationReturnsEmpty()
    {
        var original = MakeMatcher("start: \"abcdef\"", [], true);
        Interrupt(original.DeepClone(), "publication", 1, false, Forced);
        var (_, cancelled) = Interrupt(original, "publication", 1, true, Forced);
        Assert.True(cancelled.IsError);
        Assert.True(cancelled.IsCancelled);
        Assert.Equal("operation cancelled", cancelled.GetError());
        Assert.Equal(StopReason.Cancelled, cancelled.StopReason);
    }

    [Fact]
    public void CancellationDefeatsCachedAndForcedMasks()
    {
        var cached = MakeMatcher("start: /[a-z]+/", [], false);
        cached.ConsumeToken('a');
        var expected = cached.ComputeMask();
        Assert.Equal(expected, cached.ComputeMask());
        cached.CancellationHandle!.Cancel();
        AssertCancelled(() => cached.ComputeMask());

        var forced = MakeMatcher("start: \"abcdef\"", [], true);
        Assert.NotEmpty(forced.ComputeFfTokens());
        forced.CancellationHandle!.Cancel();
        AssertCancelled(() => forced.ComputeMaskOrEos());

        var stopped = MakeMatcher("start: \"a\"", [], false);
        stopped.ConsumeToken('a');
        Assert.True(stopped.IsStopped);
        stopped.CancellationHandle!.Cancel();
        AssertCancelled(() => stopped.ComputeMaskOrEos());
    }

    [Fact]
    public void CancellationInsideSliceDiscardsMask()
    {
        var original = MakeMatcher("start: /[a-z]+/", ["[a-z]+"], false);
        var (_, cancelled) = Interrupt(original, "slice", 1, true, Mask);
        Assert.True(cancelled.IsCancelled);
    }
}
