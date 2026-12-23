// Port of llguidance-1.9.1/src/tokenparser.rs (TokenParser: token-level parser driving one constrained-generation
// session) and the infoln!/warn! logging macros of lib.rs.

using System.Diagnostics;
using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance;

/// <summary>
/// Token-level parser that drives a single constrained-generation session. Created by
/// <see cref="ParserFactory.CreateParser"/> and typically wrapped in a <see cref="Constraint"/> or <see cref="Matcher"/>.
/// </summary>
public sealed class TokenParser
{
    public ITokenizerEnv TokenEnv;
    public Parser Parser;
    public long ComputeMaskStartTime;
    public TimeSpan LastBiasTime;
    public InferenceCapabilities InferenceCaps;
    public Logger Logger;
    public ParserLimits Limits;
    public IBiasComputer BiasComputer;
    public string DbgGrammar = "";
    private ParserStats _lastStepStats = new();
    private ParserStats _maxStepStats = new();
    private uint[] _eosTokens;

    private bool _hadRollback;
    private bool _hadBacktrack;

    private bool? _isAcceptingCache;
    private (List<uint> Tokens, byte[] Prefix)? _ffTokensCache;
    private StopReason _stopReason = StopReason.NotStopped;
    private string? _errorMessage;
    private long _maxTokensTotal;

    // tokens currently in KV cache
    private List<uint> _llmTokens = [];
    private List<byte> _llmBytes = [];

    private byte[] _grmPrefix = [];
    private bool _isFresh = true;

    private TokenParser(ITokenizerEnv tokenEnv, Parser parser, InferenceCapabilities caps, Logger logger, ParserLimits limits,
        IBiasComputer biasComputer, uint[] eosTokens)
    {
        TokenEnv = tokenEnv;
        Parser = parser;
        InferenceCaps = caps;
        Logger = logger;
        Limits = limits;
        BiasComputer = biasComputer;
        _eosTokens = eosTokens;
    }

    /// <summary>Clone (shares the lexer caches with this parser; see <see cref="DeepClone"/>).</summary>
    public TokenParser Clone()
    {
        var c = (TokenParser)MemberwiseClone();
        c.Parser = Parser.Clone();
        c.InferenceCaps = InferenceCaps.Clone();
        c.Logger = Logger.Clone();
        c.Limits = Limits.Clone();
        c._lastStepStats = _lastStepStats.Clone();
        c._maxStepStats = _maxStepStats.Clone();
        c._ffTokensCache = _ffTokensCache is { } f ? ([.. f.Tokens], f.Prefix) : null;
        c._llmTokens = [.. _llmTokens];
        c._llmBytes = [.. _llmBytes];
        return c;
    }

    // use ParserFactory externally
    internal static TokenParser FromInit(ParserFactory factory, GrammarInit grammarInit, Logger logger, InferenceCapabilities inferenceCaps,
        ParserLimits limits)
    {
        try
        {
            return InitInner(factory, grammarInit, logger, inferenceCaps, limits);
        }
        catch (Exception e) when (e is not LLGuidanceException)
        {
            // Port note: panic_utils::catch_unwind; Rust panics are InvalidOperationException etc. here.
            throw new LLGuidanceException($"panic: {e.Message}", e);
        }
    }

    private static TokenParser InitInner(ParserFactory factory, GrammarInit grammarInit, Logger logger, InferenceCapabilities inferenceCaps,
        ParserLimits limits)
    {
        var tokenEnv = factory.TokEnv;
        if (!(tokenEnv.TokenizeIsCanonical || !inferenceCaps.FfTokens)) throw new LLGuidanceException("ff_tokens requires canonical tokenization");
        if (!(!inferenceCaps.Backtrack || inferenceCaps.FfTokens)) throw new LLGuidanceException("backtrack requires ff_tokens");

        var computeMaskStartTime = Stopwatch.GetTimestamp();
        long maxTokens = long.MaxValue;
        if (grammarInit.Serialized is { MaxTokens: { } m }) maxTokens = m;
        var compiledGrammar = FromGuidance.ToCGrammar(grammarInit, tokenEnv, logger, limits.Clone(), factory.ExtraLexemes());
        var parser = new Parser(tokenEnv, compiledGrammar, limits.Clone(), factory.PerfCounters);
        var eosTokens = tokenEnv.TokTrie.EosTokens.ToArray();

        return new TokenParser(tokenEnv, parser, inferenceCaps, logger, limits, factory.Slicer, eosTokens)
        {
            ComputeMaskStartTime = computeMaskStartTime,
            _maxTokensTotal = maxTokens,
            LastBiasTime = TimeSpan.Zero,
        };
    }

    private void InfoLn(Func<string> msg)
    {
        if (Logger.LevelEnabled(2))
        {
            Logger.WriteInfo(msg());
            Logger.WriteInfo("\n");
        }
    }

    private void WarnLn(string msg)
    {
        if (Logger.LevelEnabled(1))
        {
            Logger.WriteWarning("Warning: ");
            Logger.WriteWarning(msg + "\n");
        }
    }

    public List<string> GrammarWarnings() => Parser.GrammarWarnings();

    public byte[]? GetCapture(string name) => Parser.GetCapture(name);

    public IReadOnlyList<(string Name, byte[] Bytes)> Captures => Parser.Captures;

    /// <summary>Clone the parser and its lexer caches for independent execution.</summary>
    public TokenParser DeepClone()
    {
        var copy = Clone();
        copy.Parser = Parser.DeepClone();
        return copy;
    }

    /// <summary>Enable cooperative cancellation and return a handle for requesting it (idempotent).</summary>
    public CancellationHandle EnableCancellation() => Parser.EnableCancellation();

    /// <summary>Return the current cancellation handle, if cancellation has been enabled.</summary>
    public CancellationHandle? CancellationHandle => Parser.CancellationHandle;

    public StopReason StopReason => _stopReason;

    public bool Stopped => _stopReason != StopReason.NotStopped;

    public bool IsFresh => _isFresh;

    public ParserStats ParserStats => Parser.Stats;

    public ParserStats LastStepStats => _lastStepStats;

    public ParserStats MaxStepStats => _maxStepStats;

    public int NumTokens => _llmTokens.Count;

    public byte[] FinalBytes() => _llmBytes.Skip(_grmPrefix.Length).ToArray();

    public bool IsAccepting()
    {
        if (_isAcceptingCache is { } acc) return acc;
        var r = !HasFfBytes() && Parser.IsAccepting();
        _isAcceptingCache = r;
        return r;
    }

    public byte[] BytesSince(int idx)
    {
        idx += _grmPrefix.Length;
        var endp = Math.Min(_llmBytes.Count, Parser.HiddenStart());
        if (idx >= _llmBytes.Count || idx >= endp) return [];
        return _llmBytes.GetRange(idx, endp - idx).ToArray();
    }

    public void StartWithoutPrompt()
    {
        InfoLn(() => $"initial lexer cost: {Parser.LexerStats()} (no prompt)");
        if (!_isFresh) throw new InvalidOperationException("assertion failed: self.is_fresh");
        _isFresh = false;
    }

    private (List<uint>, int) TokenizeAndChop(List<uint> tokens, int numFixed)
    {
        var trie = TokenEnv.TokTrie;
        var arr = tokens.Skip(numFixed).ToArray();
        var (chopTokens, chopBytes) = Parser.WithRecognizer((ref ParserRecognizer r) => trie.ChopTokens(ref r, arr));
        InfoLn(() => $"tokenize -> {trie.TokensDbg(tokens.ToArray())}; chop: {chopTokens} tokens, {chopBytes} bytes");
        // here we remove a suffix from tokens that could be possibly tokenized differently
        tokens.RemoveRange(tokens.Count - chopTokens, chopTokens);
        return (tokens, chopBytes);
    }

    public List<uint> ProcessPrompt(List<uint> prompt)
    {
        InfoLn(() => $"initial lexer cost: {Parser.LexerStats()}");

        if (!TokenEnv.TokenizeIsCanonical) throw new InvalidOperationException("assertion failed: self.token_env.tokenize_is_canonical()");
        if (!_isFresh) throw new InvalidOperationException("assertion failed: self.is_fresh");
        _isFresh = false;
        if (_llmTokens.Count != 0) throw new InvalidOperationException("assertion failed: self.llm_tokens.is_empty()");

        var trie = TokenEnv.TokTrie;
        InfoLn(() => $"prompt: {trie.TokensDbg(prompt.ToArray())}");
        var promptBytes = new List<byte>(trie.DecodeRaw(prompt.ToArray()));
        if (CanForceBytes()) Parser.ForceBytes();
        var grmBytes = Parser.GetBytes().ToArray();
        promptBytes.AddRange(grmBytes);

        var (tokens, numFixed) = TokenEnv.TokenizeBytesMarker(promptBytes.ToArray());
        var (resPrompt, chopBytes) = TokenizeAndChop(tokens, numFixed);

        InfoLn(() => $"prompt+grm: {trie.TokensDbg(resPrompt.ToArray())} {RustFmt.Bool(Parser.Grammar.LexerSpec.NoForcing)}");

        // if we moved a bunch of grammar to the prompt, update llm_tokens to reflect that
        if (chopBytes <= grmBytes.Length)
        {
            _llmBytes = [.. grmBytes.AsSpan(0, grmBytes.Length - chopBytes)];
            _llmTokens = TokenEnv.TokenizeBytesMarker(_llmBytes.ToArray()).Tokens;
            Parser.ApplyForced(_llmBytes.Count);
            var decoded = trie.DecodeRaw(_llmTokens.ToArray());
            if (_llmBytes.Count != 0 && decoded.Length != 0 && decoded.AsSpan(1).SequenceEqual(_llmBytes.ToArray()) && decoded[0] == (byte)' ')
            {
                InfoLn(() => "applying <s>space hack");
                _grmPrefix = decoded[..1];
                _llmBytes = [.. decoded];
            }
            InfoLn(() => $"ini_tokens: {trie.TokensDbg(_llmTokens.ToArray())}");
        }
        else
        {
            // pretend the final bit of prompt was the prefix of the grammar
            _grmPrefix = promptBytes.GetRange(promptBytes.Count - chopBytes, chopBytes - grmBytes.Length).ToArray();
            InfoLn(() => $"force_prefix: {RustFmt.DebugStr(Bytes.Utf8Lossy(_grmPrefix))}");
        }

        InfoLn(() => $"res_prompt: {trie.TokensDbg(resPrompt.ToArray())}");
        return resPrompt;
    }

    public string AugmentErr(string e) =>
        Limits.VerboseErrors ? $"{e}\n<state>\n{DumpState()}\n</state><grammar>\n{DbgGrammar}\n</grammar>" : $"{e}\n<non-verbose/>";

    public string DumpState() =>
        $"Tokens: {TokenEnv.TokTrie.TokensDbg(_llmTokens.ToArray())}\n{_llmTokens.Count} tokens, {_llmBytes.Count} bytes; grm_prefix: {RustFmt.DebugStr(Bytes.Utf8Lossy(_grmPrefix))}\nFlags:{(_hadBacktrack ? " had_backtrack" : "")}{(_hadRollback ? " had_rollback" : "")}\nParser: {Parser.Stats}\nStop: {_stopReason.Display()}\nError: {_errorMessage ?? "None"}";

    private void ClearCaches()
    {
        _isAcceptingCache = null;
        _ffTokensCache = null;
    }

    private LLGuidanceException Stop(string warn, StopReason reason)
    {
        if (warn.Length != 0)
        {
            _errorMessage = warn;
            WarnLn($"{warn}; stopping");
        }
        _stopReason = reason;
        return AnyhowError();
    }

    public string? ErrorMessage => _errorMessage;

    private void CheckCancellation()
    {
        try
        {
            Parser.CheckCancelled();
        }
        catch (CancelledException)
        {
            _stopReason = StopReason.Cancelled;
            throw;
        }
    }

    private void CheckInitialized(string lbl)
    {
        CheckCancellation();
        if (_isFresh) throw new LLGuidanceException($"process_prompt() not called in {lbl}");
        if (Stopped) throw new LLGuidanceException($"parser stopped in {lbl}; {_errorMessage ?? "no error message"}");
    }

    public bool ValidateToken(uint token)
    {
        if (Stopped) return false;
        CheckInitialized("validate_token");
        return ValidateTokensRaw([token]) > 0;
    }

    public void Reset() => Rollback(_llmTokens.Count);

    public void Rollback(int nTokens)
    {
        if (nTokens == 0) return;
        if (nTokens > _llmTokens.Count) throw new LLGuidanceException($"rollback: {nTokens} > {_llmTokens.Count}");

        // if we're stopped in "normal" way (e.g. end of grammar reached), pretend we're not stopped
        if (_stopReason.IsOk()) _stopReason = StopReason.NotStopped;

        // this will fail in case we're in error state or not initialized
        CheckInitialized("rollback");

        _hadRollback = true;

        var newLen = _llmTokens.Count - nTokens;
        var bytesToDrop = 0;
        for (var i = newLen; i < _llmTokens.Count; i++)
        {
            var tok = _llmTokens[i];
            // EOS doesn't count; we hope it's last though...
            if (!_eosTokens.Contains(tok)) bytesToDrop += TokenEnv.TokTrie.TokenLen(tok);
        }
        if (bytesToDrop > _llmBytes.Count) throw new LLGuidanceException($"rollback bytes: {bytesToDrop} > {_llmBytes.Count}");

        Parser.Rollback(bytesToDrop);

        _maxTokensTotal = _maxTokensTotal > long.MaxValue - nTokens ? long.MaxValue : _maxTokensTotal + nTokens;
        _llmTokens.RemoveRange(newLen, _llmTokens.Count - newLen);
        _llmBytes.RemoveRange(_llmBytes.Count - bytesToDrop, bytesToDrop);
        ClearCaches();
    }

    /// <summary>
    /// Returns how many of the passed tokens can be accepted by the parser. It does not tokenize forced bytes, so will
    /// accept non-canonical tokenizations. If called with more than one token, it may ignore max_tokens constraints.
    /// </summary>
    public int ValidateTokensRaw(ReadOnlySpan<uint> tokens)
    {
        if (Stopped) return 0;
        CheckInitialized("validate_tokens_raw");
        if (tokens.IsEmpty) return 0;

        var nVocab = TokenEnv.TokTrie.VocabSize;
        foreach (var t in tokens)
        {
            if (t >= (uint)nVocab) throw Stop($"token id {t} out of range", StopReason.InternalError);
        }

        var nValid = Parser.ValidateTokens(tokens);
        CheckCancellation();
        return nValid;
    }

    private LLGuidanceException AnyhowError() => new(_errorMessage ?? _stopReason.Display());

    /// <summary>compute_mask() is called by Constraint.ComputeMask() / Matcher.ComputeMask().</summary>
    public SimpleVob ComputeMask()
    {
        ComputeMaskStartTime = Stopwatch.GetTimestamp();
        try
        {
            var r = ComputeMaskInner();
            Parser.PerfCounters.ComputeMask.RecordSince(ComputeMaskStartTime);
            CheckCancellation();
            return r;
        }
        catch (LLGuidanceException)
        {
            Parser.PerfCounters.ComputeMask.RecordSince(ComputeMaskStartTime);
            CheckCancellation();
            throw;
        }
    }

    private SimpleVob ComputeMaskInner()
    {
        CheckInitialized("compute_mask");

        byte[] prefix;
        if (CanForceBytes())
        {
            var cached = _ffTokensCache;
            _ffTokensCache = null;
            var (ffTokens, tokenPrefix) = cached ?? FfTokens();
            if (ffTokens.Count != 0)
            {
                var t = ffTokens[0];
                InfoLn(() => $"forcing ff_token by mask: {t}");
                var mask = TokenEnv.TokTrie.SingletonTokenSet(t);
                _lastStepStats = new ParserStats();
                return mask;
            }
            // no tokens, so we got all our bytes back
            prefix = tokenPrefix;
        }
        else
        {
            var trg = new List<byte>();
            ComputeFfBytesTo(trg);
            prefix = [.. trg];
        }

        Parser.CheckCancelled();
        var allowedTokens = ComputeBias(prefix);

        if (Parser.GetError() is { } s) throw StopForParserError("", s);

        if (IsAccepting())
        {
            foreach (var eos in _eosTokens)
            {
                if (eos != TokTrie.TokTrie.INVALID_TOKEN) allowedTokens.AllowToken(eos);
            }
        }

        LogFinal(prefix, allowedTokens);

        if (allowedTokens.IsZero())
        {
            InfoLn(() => "no tokens allowed, stopping");
            throw Stop("", StopReason.NoExtensionBias);
        }
        return allowedTokens;
    }

    private LLGuidanceException StopForParserError(string pref, ParserError err)
    {
        if (err.Kind == ParserErrorKind.Cancelled)
        {
            _stopReason = StopReason.Cancelled;
            return new CancelledException();
        }
        return Stop($"{pref}{err.Message()}", err.StopReason());
    }

    private int ApplyToken(uint tokId)
    {
        ClearCaches();
        var trie = TokenEnv.TokTrie;

        if (tokId >= (uint)trie.VocabSize) throw Stop($"token id {tokId} out of range", StopReason.InternalError);

        _llmTokens.Add(tokId);

        var tokBytesFull = trie.DecodeRaw([tokId]);

        // first, check we're still in grm_prefix
        var prefixLen = Math.Max(0, _grmPrefix.Length - _llmBytes.Count);

        InfoLn(() => $"consume_token: {tokId} {trie.TokenDbg(tokId)} prefix={prefixLen}");

        ReadOnlySpan<byte> tokBytes;
        if (prefixLen > 0)
        {
            var toApply = tokBytesFull.AsSpan(0, Math.Min(tokBytesFull.Length, prefixLen));
            _llmBytes.AddRange(toApply);

            if (!_grmPrefix.AsSpan(0, _llmBytes.Count).SequenceEqual(_llmBytes.ToArray()))
            {
                throw Stop(
                    $"prefix mismatch: applying {RustFmt.DebugStr(Bytes.Utf8Lossy(toApply))}; {RustFmt.DebugStr(Bytes.Utf8Lossy(_grmPrefix))} vs {RustFmt.DebugStr(Bytes.Utf8Lossy(_llmBytes.ToArray()))}",
                    StopReason.InternalError);
            }

            if (prefixLen < tokBytesFull.Length) tokBytes = tokBytesFull.AsSpan(prefixLen);
            else return 0; // still completely in prefix, nothing more to apply
        }
        else
        {
            tokBytes = tokBytesFull;
        }

        if (Parser.GetError() is { } err) throw StopForParserError("", err);

        // now apply normally
        int backtrackBytes0;
        try
        {
            backtrackBytes0 = Parser.ApplyToken(tokBytes, tokId);
        }
        catch (LLGuidanceException e)
        {
            CheckCancellation();
            throw Stop($"Parser Error: {e.Message}", StopReason.ParserTooComplex); // TODO - there are other reasons
        }

        _llmBytes.AddRange(tokBytes);

        if (backtrackBytes0 != 0)
        {
            _hadBacktrack = true;
            long backtrackBytes = backtrackBytes0;
            var backtrackTokens = 0;
            while (backtrackBytes > 0)
            {
                var tokOff = _llmTokens.Count - backtrackTokens;
                if (tokOff == 0) break; // we can't backtrack any further
                var tok = _llmTokens[tokOff - 1];
                backtrackBytes -= trie.TokenLen(tok);
                backtrackTokens++;
            }
            if (!(backtrackTokens > 0)) throw new InvalidOperationException("assertion failed: backtrack_tokens > 0");
            var additionalBacktrackBytes = checked((int)-backtrackBytes);
            var fullBacktrackBytes = backtrackBytes0 + additionalBacktrackBytes;

            var bytePtr = _llmBytes.Count - fullBacktrackBytes;
            InfoLn(() =>
                $"backtrack: {backtrackTokens} tokens / {backtrackBytes0}+{additionalBacktrackBytes} bytes (deletes: {RustFmt.DebugStr(Bytes.Utf8Lossy(_llmBytes.GetRange(bytePtr, _llmBytes.Count - bytePtr).ToArray()))})");
            _llmBytes.RemoveRange(bytePtr, _llmBytes.Count - bytePtr);

            var tokenPtr = _llmTokens.Count - backtrackTokens;
            if (!InferenceCaps.Backtrack)
            {
                WarnLn($"can't backtrack over {trie.TokensDbg(_llmTokens.Skip(tokenPtr).ToArray())}; this may confuse the model");
                // pretend there's no backtrack
                backtrackTokens = 0;
            }
            else
            {
                // make sure the parser know we actually don't have the non-backtracked bytes of backtracked token
                Parser.AdditionalBacktrack(additionalBacktrackBytes);
            }
            _llmTokens.RemoveRange(tokenPtr, _llmTokens.Count - tokenPtr);
            return backtrackTokens;
        }
        return 0;
    }

    private ReadOnlySpan<byte> PendingGrmPrefix() => _grmPrefix.AsSpan(Math.Min(_grmPrefix.Length, _llmBytes.Count));

    private bool HasFfBytes() => !PendingGrmPrefix().IsEmpty || !Parser.CurrentlyForcedBytes().IsEmpty;

    private bool CanForceBytes() => !Parser.Grammar.LexerSpec.NoForcing && TokenEnv.TokenizeIsCanonical;

    public byte[] ForceBytes()
    {
        Parser.ForceBytes();
        var trg = new List<byte>();
        ComputeFfBytesInner(trg);
        return [.. trg];
    }

    private void ComputeFfBytesTo(List<byte> trg)
    {
        // PERF: in some cases, this may be long
        if (CanForceBytes()) Parser.ForceBytes();
        ComputeFfBytesInner(trg);
    }

    private void ComputeFfBytesInner(List<byte> trg)
    {
        // handle grm_prefix we might have injected
        if (_llmBytes.Count < _grmPrefix.Length)
        {
            var inject = _grmPrefix.AsSpan(_llmBytes.Count);
            trg.AddRange(inject);
        }
        trg.AddRange(Parser.CurrentlyForcedBytes());
    }

    /// <summary>
    /// Converts forced bytes into tokens. Also returns any bytes that need to be prefix of the next sampled token
    /// (token healing).
    /// </summary>
    private (List<uint>, byte[]) FfTokens()
    {
        var forcedBytes = new List<byte>();
        List<uint> existingTokens;
        if (_llmTokens.Count == 0)
        {
            existingTokens = [];
        }
        else
        {
            existingTokens = [_llmTokens[^1]];
            forcedBytes.AddRange(TokenEnv.TokTrie.DecodeRaw(existingTokens.ToArray()));
        }
        var numExistingBytes = forcedBytes.Count;

        ComputeFfBytesTo(forcedBytes);
        if (Parser.CancellationHandle is { IsCancelled: true }) return ([], []);

        byte[] tokenPrefix = [];

        var doForce = forcedBytes.Count > numExistingBytes && TokenEnv.TokenizeIsCanonical;
        if (doForce)
        {
            var t0 = Stopwatch.GetTimestamp();
            var fb = forcedBytes.ToArray();
            var (tokens, numFixed) = TokenEnv.TokenizeBytesMarker(fb);
            if (Parser.CancellationHandle is { IsCancelled: true }) return ([], []);
            if (!StartsWith(tokens, existingTokens))
            {
                // whoops, re-tokenize without the prefix
                (tokens, numFixed) = TokenEnv.TokenizeBytesMarker(fb.AsSpan(numExistingBytes));
                existingTokens.Clear();
            }
            else
            {
                numFixed = Math.Max(existingTokens.Count, numFixed);
            }

            var (grmTokens, chopBytes) = TokenizeAndChop(tokens, numFixed);
            if (!StartsWith(grmTokens, existingTokens)) throw new InvalidOperationException("assertion failed: grm_tokens.starts_with(&existing_tokens)");
            grmTokens.RemoveRange(0, existingTokens.Count);

            tokenPrefix = fb.AsSpan(fb.Length - chopBytes).ToArray();

            Parser.PerfCounters.TokenizeFf.RecordSince(t0);

            if (grmTokens.Count != 0)
            {
                InfoLn(() => $"fixed_tokens: {TokenEnv.TokTrie.TokensDbg(grmTokens.ToArray())}; prefix len {tokenPrefix.Length}");
                return (grmTokens, tokenPrefix);
            }
            InfoLn(() => $"no fixed tokens; prefix len {tokenPrefix.Length}");
        }
        else if (forcedBytes.Count > numExistingBytes)
        {
            InfoLn(() => $"not-forcing {forcedBytes.Count} bytes");
            tokenPrefix = forcedBytes.Skip(numExistingBytes).ToArray();
        }

        return ([], tokenPrefix);
    }

    private static bool StartsWith(List<uint> a, List<uint> prefix)
    {
        if (prefix.Count > a.Count) return false;
        for (var i = 0; i < prefix.Count; i++)
        {
            if (a[i] != prefix[i]) return false;
        }
        return true;
    }

    private SimpleVob ComputeBias(ReadOnlySpan<byte> tokenPrefix)
    {
        var preStats = Parser.Stats.Clone();
        var set = Parser.ComputeBias(BiasComputer, tokenPrefix);
        var pStats = Parser.Stats.Delta(preStats);
        LastBiasTime = TimeSpan.FromMicroseconds(pStats.ComputeTimeUs);
        _lastStepStats = pStats.Clone();
        _maxStepStats = _maxStepStats.Max(pStats);
        return set;
    }

    private void LogFinal(byte[] tokenPrefix, SimpleVob allowedTokens)
    {
        InfoLn(() =>
            $"step-stats: {Stopwatch.GetElapsedTime(ComputeMaskStartTime).Ticks / 10}us; {_lastStepStats.LexerCost} lex fuel; {_lastStepStats.AllItems} items; {Parser.LexerStats()}");
        InfoLn(() =>
            $"bias: (pref: {RustFmt.DebugStr(Bytes.Utf8Lossy(tokenPrefix))}; accpt: {RustFmt.Bool(_isAcceptingCache!.Value)}; temp: {RustFmt.FixedF32(Parser.Temperature() ?? 0.0f, 3)}) {TokenEnv.TokTrie.TokenSetDbg(allowedTokens)}");
    }

    public float? Temperature() => Parser.Temperature();

    /// <summary>Extend the current state of the parser with given token. Returns number of tokens to backtrack if any.</summary>
    public int ConsumeToken(uint token)
    {
        CheckInitialized("consume_token");

        if (_maxTokensTotal == 0) throw Stop("max_tokens_total reached", StopReason.MaxTokensTotal);
        _maxTokensTotal--;

        if (_eosTokens.Contains(token))
        {
            if (Parser.ScanEos())
            {
                // it got scanned correctly, so we remove it; this only happens for gen() terminated by EOS
                InfoLn(() => "consume_token: scanned eos_token");
                // don't backtrack it for now, fails tests
                return 0;
            }
            var accepting = IsAccepting();
            InfoLn(() => $"consume_token: eos_token not eaten by parser; accept={RustFmt.Bool(accepting)}");
            if (accepting)
            {
                _llmTokens.Add(token);
                return 0;
            }
        }

        try
        {
            return ApplyToken(token);
        }
        catch (LLGuidanceException)
        {
            throw AnyhowError();
        }
    }

    /// <summary>
    /// Check whether the current parser state forces the sequence to stop. If so, puts the parser in stop state and
    /// returns true. This generally should be called after consume_token().
    /// </summary>
    public bool CheckStop()
    {
        CheckCancellation();
        var emptyTokenPrefix = !HasFfBytes();
        var pendingEos = _llmTokens.Count > 0 && _eosTokens.Contains(_llmTokens[^1]);
        var isAccepting = IsAccepting();
        CheckCancellation();
        var canAdvance = Parser.CanAdvance();
        var parserDone = isAccepting && (!canAdvance || pendingEos);
        if (isAccepting && !emptyTokenPrefix) throw new InvalidOperationException("assertion failed: !is_accepting || empty_token_prefix");

        if (parserDone)
        {
            InfoLn(() => $"only eos token allowed, stopping; accepting: {RustFmt.Bool(isAccepting)}");
            var reason = pendingEos ? StopReason.EndOfSentence : StopReason.NoExtension;
            Stop("", reason);
            return true;
        }
        return false;
    }

    /// <summary>Check if there are any tokens to fast-forward, forced by the current parser state.</summary>
    public List<uint> ComputeFfTokens()
    {
        var r = FfTokens();
        if (CanForceBytes()) _ffTokensCache = ([.. r.Item1], r.Item2);
        return r.Item1;
    }

    /// <summary>Compute and then consume fast-forward tokens.</summary>
    public List<uint> ConsumeFfTokens()
    {
        var ffTokens = ComputeFfTokens();
        foreach (var t in ffTokens)
        {
            var numBacktrack = ConsumeToken(t);
            if (numBacktrack > 0) throw Stop($"backtrack required after ff_token: {t}", StopReason.InternalError);
        }
        return ffTokens;
    }

    public void InvalidateBiasCache() => Parser.InvalidateBiasCache();

    internal IReadOnlyList<uint> LlmTokens => _llmTokens;
}
