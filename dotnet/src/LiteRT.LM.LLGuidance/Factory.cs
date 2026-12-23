// Port of llguidance-1.9.1/src/factory.rs (ParserFactory).

using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance;

/// <summary>
/// Compiles grammars and holds shared tokenizer state. A single ParserFactory is typically created once per
/// model/tokenizer and reused across requests.
/// </summary>
public sealed class ParserFactory
{
    private readonly ITokenizerEnv _tokEnv;
    private readonly SlicedBiasComputer _slicer;
    private readonly InferenceCapabilities _inferenceCaps;
    private uint _stderrLogLevel;
    private uint _bufferLogLevel;
    private readonly ParserLimits _limits;
    private readonly ParserPerfCounters _perfCounters;

    private ParserFactory(ITokenizerEnv tokEnv, SlicedBiasComputer slicer, InferenceCapabilities caps, uint stderr, uint buffer,
        ParserLimits limits, ParserPerfCounters perfCounters)
    {
        _tokEnv = tokEnv;
        _slicer = slicer;
        _inferenceCaps = caps;
        _stderrLogLevel = stderr;
        _bufferLogLevel = buffer;
        _limits = limits;
        _perfCounters = perfCounters;
    }

    public ParserFactory(ITokenizerEnv tokEnv, InferenceCapabilities inferenceCaps, IReadOnlyList<string> regexes)
        : this(tokEnv, new SlicedBiasComputer(tokEnv, regexes), inferenceCaps, 1, 0, new ParserLimits(), new ParserPerfCounters())
    {
    }

    public ParserPerfCounters PerfCounters => _perfCounters;

    public static ParserFactory NewSimple(ITokenizerEnv tokEnv) =>
        new(tokEnv, new InferenceCapabilities(), SlicedBiasComputer.GeneralSlices());

    public ParserFactory WithSlices(IReadOnlyList<string> slices) =>
        new(_tokEnv, new SlicedBiasComputer(_tokEnv, slices), _inferenceCaps.Clone(), _stderrLogLevel, _bufferLogLevel, _limits.Clone(),
            _perfCounters);

    /// <summary>Mutable limits (Rust limits_mut()).</summary>
    public ParserLimits Limits => _limits;

    public ITokenizerEnv TokEnv => _tokEnv;

    public ParserFactory Quiet()
    {
        _stderrLogLevel = 0;
        _bufferLogLevel = 0;
        return this;
    }

    public uint BufferLogLevel => _bufferLogLevel;
    public uint StderrLogLevel => _stderrLogLevel;

    public ParserFactory SetBufferLogLevel(uint level)
    {
        _bufferLogLevel = level;
        return this;
    }

    public ParserFactory SetStderrLogLevel(uint level)
    {
        _stderrLogLevel = level;
        return this;
    }

    public List<string> ExtraLexemes() => _slicer.ExtraLexemes();

    public SlicedBiasComputer Slicer => _slicer;

    public TokenParser CreateParser(TopLevelGrammar grammar) => CreateParserFromInitDefault(GrammarInit.FromSerialized(grammar));

    public TokenParser CreateParserFromInitDefault(GrammarInit init) => CreateParserFromInit(init, _bufferLogLevel, _stderrLogLevel);

    public TokenParser CreateParserFromInitExt(GrammarInit grammarInit, Logger logger, InferenceCapabilities inferenceCaps, ParserLimits limits) =>
        TokenParser.FromInit(this, grammarInit, logger, inferenceCaps, limits);

    public TokenParser CreateParserFromInit(GrammarInit init, uint bufferLogLevel, uint stderrLogLevel) =>
        CreateParserFromInitExt(init, new Logger(bufferLogLevel, stderrLogLevel), _inferenceCaps.Clone(), _limits.Clone());
}
