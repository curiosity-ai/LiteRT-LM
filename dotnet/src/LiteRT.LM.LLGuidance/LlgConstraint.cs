// C#-idiomatic equivalent of the parts of llguidance-1.9.1/src/ffi.rs (the C API in llguidance.h) that LiteRT-LM
// uses: llg_new_tokenizer_v2 (LlgTokenizer.Create), llg_constraint_init_set_defaults (new LlgConstraintInit),
// llg_new_constraint{,_regex,_json,_lark,_any}, llg_get_error, llg_get_temperature, llg_is_stopped,
// llg_compute_mask, llg_commit_token, llg_clone_constraint and llg_flush_logs.
//
// Port note: instead of C function pointers, NUL-terminated strings and out-pointers, the tokenize callback is a
// delegate, grammars are strings, masks are SimpleVob (u32 words, bit i = token i, like LlgMaskResult.sample_mask)
// and results are returned as objects. The error semantics are upstream's: an error is sticky, and setting it drops
// the underlying constraint (llg_is_stopped is then true, compute/commit report the error again).

using System.Text;
using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance;

/// <summary>
/// Tokenization callback (LlgTokenizeFn): token ids of the given bytes. With
/// <see cref="LlgTokenizerInit.TokenizeAssumesString"/> it is only called with valid UTF-8. Must be thread-safe.
/// </summary>
public delegate IReadOnlyList<uint> LlgTokenizeFn(ReadOnlySpan<byte> bytes);

/// <summary>Tokenizer initialization parameters (LlgTokenizerInitV2).</summary>
public sealed class LlgTokenizerInit
{
    /// <summary>The number of tokens in the vocabulary (used with <see cref="TokenizerJson"/> to pad the vocabulary).</summary>
    public uint VocabSize { get; init; }

    /// <summary>The token ID for the end of sentence token. For chat mode, set it to end-of-turn token.</summary>
    public uint TokEos { get; init; }

    /// <summary>Bytes of every token (special tokens start with 0xFF). Used when <see cref="TokenizerJson"/> is null.</summary>
    public IReadOnlyList<byte[]>? TokenBytes { get; init; }

    /// <summary>Instead of <see cref="TokenBytes"/>, the contents of a HF tokenizer.json file.</summary>
    public string? TokenizerJson { get; init; }

    /// <summary>Set to true to only call <see cref="TokenizeFn"/> with valid UTF-8 (invalid tails are tokenized greedily).</summary>
    public bool TokenizeAssumesString { get; init; }

    /// <summary>Tokenization function; see <see cref="LlgTokenizeFn"/>.</summary>
    public LlgTokenizeFn? TokenizeFn { get; init; }

    /// <summary>Set to true (and leave <see cref="TokenizeFn"/> null) to use the approximate greedy tokenizer.</summary>
    public bool UseApproximateGreedyTokenizeFn { get; init; }

    /// <summary>Slices for the mask computation (null: SlicedBiasComputer.GeneralSlices(); empty: no slicing).</summary>
    public IReadOnlyList<string>? Slices { get; init; }

    /// <summary>Additional EOS tokens (tok_eos_extra).</summary>
    public IReadOnlyList<uint>? TokEosExtra { get; init; }
}

/// <summary>The tokenizer env of a C tokenizer (ffi.rs CTokenizerInner).</summary>
internal sealed class CTokenizerInner(TokTrie.TokTrie trie, LlgTokenizeFn? tokenizeFn, bool tokenizeAssumesString) : ITokenizerEnv
{
    public TokTrie.TokTrie TokTrie { get; } = trie;

    private List<uint> RawTokenize(ReadOnlySpan<byte> s) => tokenizeFn is { } f ? [.. f(s)] : TokTrie.GreedyTokenize(s);

    public List<uint> TokenizeBytes(ReadOnlySpan<byte> s) =>
        tokenizeAssumesString ? TokTrie.TokenizeWithGreedyFallback(s, str => RawTokenize(Encoding.UTF8.GetBytes(str))) : RawTokenize(s);

    public List<uint> TokenizeBytesSpecial(ReadOnlySpan<byte> s) => TokenizeBytes(s);

    public uint EosToken => TokTrie.EosToken;

    public bool TokenizeIsCanonical => tokenizeFn != null;
}

/// <summary>Tokenizer handle (ffi.rs LlgTokenizer): a <see cref="ParserFactory"/> over the token environment.</summary>
public sealed class LlgTokenizer
{
    public ParserFactory Factory { get; }

    private LlgTokenizer(ParserFactory factory) => Factory = factory;

    public ITokenizerEnv TokEnv => Factory.TokEnv;

    public TokTrie.TokTrie TokTrie => Factory.TokEnv.TokTrie;

    /// <summary>llg_new_tokenizer_v2; throws <see cref="LLGuidanceException"/> on invalid input.</summary>
    public static LlgTokenizer Create(LlgTokenizerInit init)
    {
        if (init.TokenizeFn == null && !init.UseApproximateGreedyTokenizeFn)
            throw new LLGuidanceException("Either tokenize_fn or use_approximate_greedy_tokenize_fn must be set");
        List<byte[]> tokens;
        if (init.TokenizerJson == null)
        {
            if (init.TokenBytes == null) throw new LLGuidanceException("token_lens and token_bytes must be set");
            tokens = [.. init.TokenBytes];
        }
        else
        {
            System.Text.Json.Nodes.JsonNode? tj;
            try
            {
                tj = Json.JsonUtil.Parse(init.TokenizerJson);
            }
            catch (LLGuidanceException e)
            {
                throw new LLGuidanceException($"Invalid JSON in tokenizer_json: {e.Message}");
            }
            tokens = LLGuidance.TokenizerJson.TokenBytesFromTokenizerJson(tj!);
            while (tokens.Count < init.VocabSize) tokens.Add([]);
        }

        var vocabSize = (uint)tokens.Count;
        if (init.TokEos != LLGuidance.TokTrie.TokTrie.INVALID_TOKEN && init.TokEos >= vocabSize)
            throw new LLGuidanceException($"EOS token ID {init.TokEos} is out of range (vocab_size={vocabSize})");

        var trie = LLGuidance.TokTrie.TokTrie.From(new TokRxInfo(vocabSize, init.TokEos), tokens);
        if (init.TokEosExtra is { Count: > 0 } extra)
        {
            var eosTokens = new List<uint> { init.TokEos };
            eosTokens.AddRange(extra);
            foreach (var id in eosTokens)
            {
                if (id >= trie.VocabSize) throw new LLGuidanceException($"EOS token ID {id} is out of range (vocab_size={trie.VocabSize})");
            }
            trie = trie.WithEosTokens(eosTokens.ToArray());
        }

        var tokEnv = new CTokenizerInner(trie, init.TokenizeFn, init.TokenizeAssumesString && init.TokenizeFn != null);
        var slices = init.Slices ?? SlicedBiasComputer.GeneralSlices();
        return new LlgTokenizer(new ParserFactory(tokEnv, new InferenceCapabilities(), slices));
    }

    /// <summary>A tokenizer over an existing tokenizer env (Rust code builds LlgTokenizer from a ParserFactory too).</summary>
    public static LlgTokenizer FromFactory(ParserFactory factory) => new(factory);

    /// <summary>llg_tokenize_bytes.</summary>
    public List<uint> TokenizeBytes(ReadOnlySpan<byte> bytes) => TokEnv.TokenizeBytes(bytes);
}

/// <summary>Constraint initialization (LlgConstraintInit); the constructor is llg_constraint_init_set_defaults.</summary>
public sealed class LlgConstraintInit(LlgTokenizer tokenizer)
{
    /// <summary>The tokenizer to use, created with <see cref="LlgTokenizer.Create"/>.</summary>
    public LlgTokenizer Tokenizer { get; set; } = tokenizer;

    /// <summary>The log level for the buffer that is kept inside of the constraint (0 - no logging, 1 - warnings, 2 - info).</summary>
    public uint LogBufferLevel { get; set; }

    /// <summary>The log level for writing to stderr.</summary>
    public uint LogStderrLevel { get; set; } = 1;

    /// <summary>Does the engine support fast-forward tokens? (Appending more than one token to output at once.)</summary>
    public bool FfTokensOk { get; set; }

    /// <summary>Does the engine support backtracking? (Removing tokens from the output.)</summary>
    public bool BacktrackOk { get; set; }

    /// <summary>The resource limits for the parser.</summary>
    public ParserLimits Limits { get; set; } = new();

    public Logger Logger() => new(LogBufferLevel, LogStderrLevel);

    public InferenceCapabilities InferenceCapabilities() => new()
    {
        FfTokens = FfTokensOk,
        Backtrack = BacktrackOk,
        ConditionalFfTokens = false,
        Fork = false,
    };

    public TokenParser BuildParser(TopLevelGrammar grammar) =>
        Tokenizer.Factory.CreateParserFromInitExt(GrammarInit.FromSerialized(grammar), Logger(), InferenceCapabilities(), Limits.Clone());

    public Constraint BuildConstraint(TopLevelGrammar grammar) => new(BuildParser(grammar));
}

/// <summary>Result of <see cref="LlgConstraint.ComputeMask"/> (LlgMaskResult).</summary>
public readonly struct LlgMaskResult(SimpleVob? sampleMask, float temperature, bool isStop)
{
    /// <summary>
    /// The allowed tokens (bit i of word i/32 is token i), or null when there is no constraint on the next token:
    /// either the constraint stopped (<see cref="IsStop"/>, then only EOS should be allowed) or anything goes.
    /// </summary>
    public SimpleVob? SampleMask { get; } = sampleMask;

    /// <summary>Temperature to use for sampling.</summary>
    public float Temperature { get; } = temperature;

    /// <summary>Should the sequence stop?</summary>
    public bool IsStop { get; } = isStop;
}

/// <summary>Result of <see cref="LlgConstraint.CommitToken"/> (LlgCommitResult).</summary>
public readonly struct LlgCommitResult(IReadOnlyList<uint> tokens, bool isStop)
{
    /// <summary>The tokens to append to the output (fast-forward tokens, if enabled).</summary>
    public IReadOnlyList<uint> Tokens { get; } = tokens;

    /// <summary>Should the sequence stop?</summary>
    public bool IsStop { get; } = isStop;
}

/// <summary>A constraint handle (ffi.rs LlgConstraint).</summary>
public sealed class LlgConstraint
{
    private string? _localError;
    private string _lastLogs = "";
    private CommitResult _lastCommitResult = new();

    /// <summary>The underlying constraint; null once an error was set.</summary>
    public Constraint? Inner { get; private set; }

    private LlgConstraint()
    {
    }

    private void SetError(string e)
    {
        Inner = null;
        _localError = e;
    }

    private static LlgConstraint FromResult(Func<Constraint> f)
    {
        var res = new LlgConstraint();
        try
        {
            res.Inner = f();
        }
        catch (LLGuidanceException e)
        {
            res.SetError(e.Message);
        }
        catch (Exception e) when (e is InvalidOperationException or ArgumentException or IndexOutOfRangeException or NullReferenceException)
        {
            // Port note: ffi_guard_constraint (panic_utils::catch_unwind).
            res.SetError($"panic: {e.Message}");
        }
        return res;
    }

    private static LlgConstraint NewTagged(LlgConstraintInit init, string constraintType, string data) =>
        FromResult(() => init.BuildConstraint(TopLevelGrammar.FromTaggedStr(constraintType, data)));

    /// <summary>llg_new_constraint: a constraint from a JSON-serialized TopLevelGrammar (or a lark grammar).</summary>
    public static LlgConstraint New(LlgConstraintInit init, string llguidance) => NewTagged(init, "llguidance", llguidance);

    /// <summary>llg_new_constraint_regex.</summary>
    public static LlgConstraint NewRegex(LlgConstraintInit init, string regex) => NewTagged(init, "regex", regex);

    /// <summary>llg_new_constraint_json: a constraint from a JSON schema.</summary>
    public static LlgConstraint NewJson(LlgConstraintInit init, string jsonSchema) => NewTagged(init, "json_schema", jsonSchema);

    /// <summary>llg_new_constraint_lark.</summary>
    public static LlgConstraint NewLark(LlgConstraintInit init, string lark) => NewTagged(init, "lark", lark);

    /// <summary>llg_new_constraint_any: constraintType is one of "regex", "json_schema" (or "json"), "lark", "llguidance" (or "guidance").</summary>
    public static LlgConstraint NewAny(LlgConstraintInit init, string constraintType, string data) => NewTagged(init, constraintType, data);

    /// <summary>llg_get_error: the error message if the constraint is in error state, null otherwise.</summary>
    public string? Error => _localError;

    /// <summary>llg_get_temperature.</summary>
    public float Temperature => Inner?.Temperature ?? 0.0f;

    /// <summary>llg_is_stopped: has the constraint stopped (true also in the error state)?</summary>
    public bool IsStopped => Inner is not { } c || c.StepResultValue.IsStop();

    /// <summary>
    /// llg_compute_mask: compute the mask for the next token sampling. Returns false (and sets <see cref="Error"/>,
    /// dropping the constraint) on error. The mask in <paramref name="result"/> stays valid until the next call.
    /// </summary>
    public bool ComputeMask(out LlgMaskResult result)
    {
        result = default;
        if (Inner is { } constraint)
        {
            try
            {
                var r = constraint.ComputeMask();
                result = new LlgMaskResult(r.SampleMask, constraint.Temperature, r.IsStop());
            }
            catch (LLGuidanceException e)
            {
                SetError(e.Message);
            }
        }
        return _localError == null;
    }

    /// <summary>
    /// llg_commit_token: commit the token sampled with the mask returned from the previous <see cref="ComputeMask"/>.
    /// A token id &gt;= the vocabulary size means "no token" (e.g. sampling stopped). Returns false on error.
    /// </summary>
    public bool CommitToken(uint token, out LlgCommitResult result)
    {
        result = default;
        if (Inner is { } constraint)
        {
            uint? tok = token < constraint.TokTrie.VocabSize ? token : null;
            try
            {
                _lastCommitResult = constraint.CommitToken(tok);
                result = new LlgCommitResult(_lastCommitResult.FfTokens, _lastCommitResult.Stop);
            }
            catch (LLGuidanceException e)
            {
                SetError(e.Message);
            }
        }
        return _localError == null;
    }

    /// <summary>llg_clone_constraint: a copy sharing the immutable grammar and lexer tables.</summary>
    public LlgConstraint Clone() => new()
    {
        _localError = _localError,
        _lastLogs = _lastLogs,
        Inner = Inner?.Clone(),
        _lastCommitResult = _lastCommitResult.Clone(),
    };

    /// <summary>llg_flush_logs: the logs accumulated since the last call (needs LogBufferLevel &gt; 0).</summary>
    public string FlushLogs()
    {
        _lastLogs = Inner?.FlushLogs() ?? "";
        return _lastLogs;
    }
}
