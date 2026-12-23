// Port of llguidance-1.9.1/src/matcher.rs (Matcher: the server-side constraint API).

using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance;

/// <summary>
/// This is meant to be used in server-side scenarios (the Constraint interface is more for usage in Python
/// Guidance). Operations that fail put the matcher into a permanent error state (see <see cref="GetError"/>).
/// </summary>
public sealed class Matcher
{
    private enum State { Normal, Error, Cancelled }

    private State _state;
    private TokenParser? _parser;
    private string _error = "";
    private CancellationHandle? _cancellation;

    private Matcher() { }

    /// <summary>Create a matcher from a parser (Rust <c>Matcher::new(Ok(parser))</c>).</summary>
    public Matcher(TokenParser parser)
    {
        if (parser.InferenceCaps.Backtrack)
        {
            _state = State.Error;
            _error = "backtracking not supported";
            return;
        }
        // rest of caps is ignored
        if (parser.IsFresh) parser.StartWithoutPrompt();
        _cancellation = parser.CancellationHandle;
        _state = State.Normal;
        _parser = parser;
    }

    /// <summary>Create a matcher in the error state (Rust <c>Matcher::new(Err(e))</c>).</summary>
    public static Matcher FromError(string error) => new() { _state = State.Error, _error = error };

    /// <summary>Create a matcher from the result of a parser construction.</summary>
    public static Matcher Create(Func<TokenParser> parser)
    {
        TokenParser p;
        try
        {
            p = parser();
        }
        catch (LLGuidanceException e)
        {
            return FromError(e.Message);
        }
        return new Matcher(p);
    }

    /// <summary>Enable cancellation for this matcher.</summary>
    public Matcher IntoCancellable()
    {
        EnableCancellation();
        return this;
    }

    internal void EnableCancellation()
    {
        if (_cancellation != null) return;
        _cancellation = _state == State.Normal ? _parser!.EnableCancellation() : new CancellationHandle();
    }

    /// <summary>Return a handle when cancellation is enabled.</summary>
    public CancellationHandle? CancellationHandle => _cancellation;

    /// <summary>An existing error keeps its original cause after a later cancellation request.</summary>
    public bool IsCancelled => _state != State.Error && _cancellation is { IsCancelled: true };

    private T WithInner<T>(Func<TokenParser, T> f)
    {
        switch (_state)
        {
            case State.Normal:
            {
                Exception? err = null;
                var r = default(T);
                try
                {
                    _cancellation?.Check();
                    r = f(_parser!);
                }
                catch (Exception e)
                {
                    err = e;
                }
                if (CancellationCheckpoints.Enabled) CancellationCheckpoints.Checkpoint("publication");
                if (_cancellation is { IsCancelled: true } || err is CancelledException)
                {
                    _state = State.Cancelled;
                    throw new CancelledException();
                }
                if (err == null) return r!;
                // Port note: panic_utils::catch_unwind turns Rust panics (here non-LLGuidance exceptions) into errors.
                var emsg = err is LLGuidanceException ? err.Message : $"panic: {err.Message}";
                var msg = _parser!.AugmentErr(emsg);
                _state = State.Error;
                _error = msg;
                throw new LLGuidanceException(msg);
            }
            case State.Error:
                throw new LLGuidanceException(_error);
            default:
                throw new CancelledException();
        }
    }

    // Sampling the signal defines the clone's independence from later requests.
    private Matcher CloneInner(bool deep)
    {
        var cancellation = _cancellation?.Snapshot();
        var m = new Matcher { _cancellation = cancellation };
        switch (_state)
        {
            case State.Error:
                m._state = State.Error;
                m._error = _error;
                break;
            case State.Cancelled:
                m._state = State.Cancelled;
                break;
            default:
                if (cancellation is { IsCancelled: true })
                {
                    m._state = State.Cancelled;
                }
                else
                {
                    var parser = deep ? _parser!.DeepClone() : _parser!.Clone();
                    if (cancellation != null) parser.Parser.SetCancellationHandle(cancellation);
                    m._state = State.Normal;
                    m._parser = parser;
                }
                break;
        }
        return m;
    }

    /// <summary>Clone (the clone shares the lexer caches with this matcher).</summary>
    public Matcher Clone() => CloneInner(false);

    /// <summary>Clone the parser and its lexer caches for independent execution.</summary>
    public Matcher DeepClone() => CloneInner(true);

    /// <summary>
    /// Advance the parser by the tokens. Also checks if the parser should stop after consuming the tokens and puts
    /// the parser in stop state if necessary.
    /// </summary>
    public void ConsumeTokens(ReadOnlySpan<uint> tokens)
    {
        var arr = tokens.ToArray();
        WithInner(p =>
        {
            foreach (var t in arr)
            {
                var bt = p.ConsumeToken(t);
                if (bt != 0) throw new LLGuidanceException("unexpected backtracking");
            }
            _ = p.CheckStop();
            return 0;
        });
    }

    public void ConsumeToken(uint token) => ConsumeTokens([token]);

    public void Rollback(int numTokens) => WithInner(p =>
    {
        p.Rollback(numTokens);
        return 0;
    });

    /// <summary>test_trigger_lexer_error: puts the matcher into an error state with a synthetic panic.</summary>
    public void TestTriggerLexerError() => WithInner(p =>
    {
        p.Parser.TestTriggerLexerError();
        return 0;
    });

    public void Reset() => WithInner(p =>
    {
        p.Reset();
        return 0;
    });

    /// <summary>Compute which tokens can be consumed in the current state.</summary>
    public SimpleVob ComputeMask() => WithInner(p => p.ComputeMask());

    /// <summary>Compute the mask, or a mask with just the EOS token if the parser is stopped.</summary>
    public SimpleVob ComputeMaskOrEos() => WithInner(p =>
        p.StopReason != StopReason.NotStopped ? p.TokenEnv.TokTrie.EosTokenSet() : p.ComputeMask());

    /// <summary>Can the grammar be finished in the current state (would the current token mask allow EOS)?</summary>
    public bool IsAccepting() => WithInner(p => p.IsAccepting());

    public bool IsStopped
    {
        get
        {
            if (IsCancelled) return true;
            return _state == State.Normal ? _parser!.StopReason != StopReason.NotStopped : true;
        }
    }

    public StopReason StopReason
    {
        get
        {
            if (IsCancelled) return StopReason.Cancelled;
            return _state switch
            {
                State.Normal => _parser!.StopReason,
                State.Error => StopReason.InternalError,
                _ => StopReason.Cancelled,
            };
        }
    }

    /// <summary>Return forced tokens, or an empty list for non-canonical tokenizers or failed operations.</summary>
    public List<uint> ComputeFfTokens()
    {
        try
        {
            return WithInner(p => p.ComputeFfTokens());
        }
        catch (LLGuidanceException)
        {
            return [];
        }
    }

    public List<uint> ConsumeFfTokens()
    {
        var toks = ComputeFfTokens();
        if (toks.Count != 0)
        {
            try
            {
                ConsumeTokens(toks.ToArray());
            }
            catch (LLGuidanceException)
            {
                return [];
            }
        }
        return toks;
    }

    /// <summary>Return bytes forced by the current parser state, or an empty list if the operation fails.</summary>
    public byte[] ComputeFfBytes()
    {
        try
        {
            return WithInner(p => p.ForceBytes());
        }
        catch (LLGuidanceException)
        {
            return [];
        }
    }

    /// <summary>
    /// Tries to advance the parser by consuming the given tokens. Returns the number of tokens consumed. Also checks
    /// if the parser should stop after consuming the tokens.
    /// </summary>
    public int TryConsumeTokens(ReadOnlySpan<uint> tokens)
    {
        var arr = tokens.ToArray();
        return WithInner(p =>
        {
            for (var idx = 0; idx < arr.Length; idx++)
            {
                var t = arr[idx];
                if (!p.ValidateToken(t)) return idx;
                var bt = p.ConsumeToken(t);
                _ = p.CheckStop();
                if (bt != 0) throw new LLGuidanceException("unexpected backtracking");
            }
            return arr.Length;
        });
    }

    public int ValidateTokens(ReadOnlySpan<uint> tokens)
    {
        var arr = tokens.ToArray();
        return WithInner(p => p.ValidateTokensRaw(arr));
    }

    public bool IsError => IsCancelled || _state != State.Normal;

    public string? GetError()
    {
        if (IsCancelled) return "operation cancelled";
        return _state switch
        {
            State.Normal => null,
            State.Error => _error,
            _ => "operation cancelled",
        };
    }

    public List<string> GrammarWarnings() => _state == State.Normal ? _parser!.GrammarWarnings() : [];

    public ITokenizerEnv TokEnv() => _state switch
    {
        State.Normal => _parser!.TokenEnv,
        State.Error => throw new LLGuidanceException(_error),
        _ => throw new CancelledException(),
    };

    public ParserStats LastStepStats() => _state switch
    {
        State.Normal => _parser!.LastStepStats,
        State.Error => throw new LLGuidanceException(_error),
        _ => throw new CancelledException(),
    };

    public void InvalidateBiasCache()
    {
        if (_state == State.Normal) _parser!.InvalidateBiasCache();
    }

    public byte[]? GetCapture(string name) => _state == State.Normal ? _parser!.GetCapture(name) : null;

    public IReadOnlyList<(string Name, byte[] Bytes)> Captures => _state == State.Normal ? _parser!.Captures : [];
}
