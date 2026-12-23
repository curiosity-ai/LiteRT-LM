// Port of llguidance-1.9.1/src/constraint.rs (Constraint, CommitResult).

using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance;

public sealed class CommitResult
{
    public bool Stop;
    public uint Backtrack;
    public List<uint> FfTokens = [];

    public static CommitResult StopResult() => new() { Stop = true };

    public static CommitResult FromStepResult(Branch<SimpleVob> res)
    {
        var r = new CommitResult { Stop = res.IsStop() };
        if (res.UnconditionalSplice() is { } s)
        {
            r.Backtrack = s.Backtrack;
            r.FfTokens = [.. s.FfTokens];
        }
        return r;
    }

    public CommitResult Clone() => new() { Stop = Stop, Backtrack = Backtrack, FfTokens = [.. FfTokens] };
}

/// <summary>
/// High-level entry point for constrained decoding: <see cref="ComputeMask"/> returns the set of allowed tokens, and
/// <see cref="CommitToken"/> advances the grammar state after sampling.
/// </summary>
public sealed class Constraint
{
    public TokenParser Parser;
    public bool LogJsonProgress;
    public float Temperature;
    private Reporter _reporter = new();
    private Branch<SimpleVob> _lastRes = StepResult.Noop();
    private bool _started;
    private bool _pendingStop;

    /// <summary>Construct a state machine for a sequence constraint.</summary>
    public Constraint(TokenParser parser)
    {
        if (!parser.IsFresh) throw new InvalidOperationException("Parser was already used");
        Parser = parser;
    }

    /// <summary>Clone (shares the lexer caches; like Rust's derived Clone).</summary>
    public Constraint Clone()
    {
        var c = (Constraint)MemberwiseClone();
        c.Parser = Parser.Clone();
        c._reporter = _reporter.Clone();
        c._lastRes = CloneStep(_lastRes);
        return c;
    }

    private static Branch<SimpleVob> CloneStep(Branch<SimpleVob> b) => new()
    {
        SampleMask = b.SampleMask?.Clone(),
        Temperature = b.Temperature,
        Splices = b.Splices.ConvertAll(s => s.Clone()),
    };

    public Constraint DeepClone()
    {
        var copy = Clone();
        copy.Parser = Parser.DeepClone();
        return copy;
    }

    private void SaveProgressAndResult(Branch<SimpleVob> res)
    {
        _lastRes = res;
        if (LogJsonProgress)
        {
            foreach (var p in _reporter.GetProgress(Parser, _lastRes))
            {
                Parser.Logger.WriteBuffer("JSON-OUT: ");
                Parser.Logger.WriteBuffer(p.ToJsonString());
                Parser.Logger.WriteBuffer("\n");
            }
        }
        SaveTemperature();
    }

    private void SaveTemperature()
    {
        if (Parser.Parser.Temperature() is { } temp) Temperature = temp;
    }

    /// <summary>
    /// You can call this first with the prompt from the user, when not running in chat mode. This will return a new
    /// prompt, possibly with some tokens added as per the grammar (and possibly with some tokens removed, for token
    /// healing).
    /// </summary>
    public List<uint> ProcessPrompt(List<uint> prompt)
    {
        if (_started) throw new InvalidOperationException("assertion failed: !self.started");
        _started = true;
        List<uint> r;
        if (Parser.TokenEnv.TokenizeIsCanonical)
        {
            r = Parser.ProcessPrompt(prompt);
        }
        else
        {
            Parser.StartWithoutPrompt();
            r = prompt;
        }
        SaveTemperature();
        return r;
    }

    public void StartWithoutPrompt()
    {
        if (_started) throw new InvalidOperationException("assertion failed: !self.started");
        _started = true;
        Parser.StartWithoutPrompt();
        SaveTemperature();
    }

    /// <summary>Walk forward the parser with tokens generated in some previous run (before the first ComputeMask()).</summary>
    public void ForceTokens(ReadOnlySpan<uint> tokens)
    {
        foreach (var t in tokens) Parser.ConsumeToken(t);
    }

    public bool HasPendingStop => _pendingStop;

    /// <summary>
    /// Computes the token sampling mask. The result is either a mask of allowed tokens to sample, an unconditional
    /// splice (the parser wants to append tokens; never returned when ff_tokens are disabled), or a stop result.
    /// After this returns, CommitToken() must be called with the sampled token if any.
    /// </summary>
    public Branch<SimpleVob> ComputeMask()
    {
        CatchUnwind(() =>
        {
            ComputeMaskInner();
            return 0;
        });
        return _lastRes;
    }

    private void ComputeMaskInner()
    {
        if (Parser.Logger.LevelEnabled(2)) Parser.Logger.WriteInfo("\ncompute_mask()\n");

        if (!_started)
        {
            _started = true;
            Parser.StartWithoutPrompt();
            SaveTemperature();
        }

        if (_lastRes.IsStop()) throw new LLGuidanceException("compute_mask() called after stop");

        if (Parser.CheckStop())
        {
            _pendingStop = true;
            SaveProgressAndResult(StepResult.Stop());
        }
        else
        {
            SimpleVob mask;
            try
            {
                mask = Parser.ComputeMask();
            }
            catch (LLGuidanceException) when (Parser.StopReason == StopReason.NoExtensionBias)
            {
                SaveProgressAndResult(StepResult.Stop());
                return;
            }
            SaveProgressAndResult(StepResult.Sample(mask, Parser.Temperature()));
        }
    }

    public Branch<SimpleVob> StepResultValue => _lastRes;

    private CommitResult ResCommitResult() => CommitResult.FromStepResult(_lastRes);

    public int ValidateTokensRaw(ReadOnlySpan<uint> tokens)
    {
        if (_lastRes.UnconditionalSplice() != null)
            SaveProgressAndResult(StepResult.Sample(TokTrie.AllocTokenSet(), Parser.Temperature()));
        return Parser.ValidateTokensRaw(tokens);
    }

    private T CatchUnwind<T>(Func<T> f)
    {
        try
        {
            return f();
        }
        catch (LLGuidanceException e)
        {
            throw new LLGuidanceException(Parser.AugmentErr(e.Message), e);
        }
        catch (Exception e) when (e is InvalidOperationException or ArgumentException or IndexOutOfRangeException or NullReferenceException)
        {
            // Port note: panic_utils::catch_unwind.
            throw new LLGuidanceException(Parser.AugmentErr($"panic: {e.Message}"), e);
        }
    }

    /// <summary>
    /// Commits the sampled token (if any), and sees if this forces any more tokens on the output (if ff_tokens are
    /// enabled in InferenceCapabilities). It only returns 'STOP' if previous compute_mask() already returned 'STOP'.
    /// </summary>
    public CommitResult CommitToken(uint? sampledToken) => CatchUnwind(() => CommitTokenInner(sampledToken));

    private CommitResult CommitTokenInner(uint? sampledToken)
    {
        if (Parser.Logger.LevelEnabled(2))
        {
            var n = Parser.NumTokens;
            Parser.Logger.WriteInfo($"\ncommit_token({(sampledToken is { } st ? Parser.TokenEnv.TokTrie.TokenDbg(st) : "None")}) at #{n}\n");
        }

        // if last result was to stop or to unconditionally splice, we're done already
        if (_lastRes.IsStop()) return ResCommitResult();

        // dead code?
        if (_lastRes.UnconditionalSplice() != null)
        {
            // if ff_tokens are not supported, there should always be sampling mask and not an unconditional splice
            if (!Parser.InferenceCaps.FfTokens) throw new InvalidOperationException("assertion failed: self.parser.inference_caps.ff_tokens");
            return ResCommitResult();
        }

        if (_lastRes.SampleMask != null)
        {
            var t = sampledToken ?? throw new LLGuidanceException("sampled_token is required when mask was present");
            var bt = Parser.ConsumeToken(t);
            var tokens = new List<uint> { t };
            if (bt > 0)
            {
                tokens.Clear();
                bt--;
            }
            if (Parser.InferenceCaps.FfTokens) tokens.AddRange(Parser.ConsumeFfTokens());

            if (Parser.CheckStop()) _pendingStop = true;

            // save any logs
            SaveProgressAndResult(StepResult.Splice((uint)bt, tokens));
            return ResCommitResult();
        }
        throw new LLGuidanceException("internal error: invalid compute_mask() result");
    }

    /// <summary>Parser outputs to be passed back to the user.</summary>
    public List<ParserOutput> FlushProgress() => _reporter.GetProgress(Parser, _lastRes);

    /// <summary>Logs to be sent to the user.</summary>
    public string FlushLogs() => Parser.Logger.GetAndClearLogs();

    public TokTrie.TokTrie TokTrie => Parser.TokenEnv.TokTrie;
}
