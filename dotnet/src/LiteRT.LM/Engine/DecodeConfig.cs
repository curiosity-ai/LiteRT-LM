// Port of DecodeConfig (runtime/engine/io_types.h): per-decode settings.
using LiteRT.LM.Components.ConstrainedDecoding;

namespace LiteRT.LM.Engine;

public sealed class DecodeConfig
{
    /// <summary>The output token limit; null keeps the session config's.</summary>
    public int? MaxOutputTokens { get; set; }
    public RepetitionPenaltyConfig? RepetitionPenaltyConfig { get; set; }
    public NoRepeatNgramConfig? NoRepeatNgramConfig { get; set; }
    public SuppressTokensConfig? SuppressTokensConfig { get; set; }
    /// <summary>The thinking token budget: null or 0 disables the thinking budget constraint, -1 is unlimited.</summary>
    public int? ThinkingTokenBudget { get; set; }
    public IReadOnlyList<int> ThinkingStartTokenIds { get; set; } = [];
    public IReadOnlyList<int> ThinkingEndTokenIds { get; set; } = [];
    public IReadOnlyList<int> ThinkingEmptyBodyEndTokenIds { get; set; } = [];
    /// <summary>The caller's draft tokens, verified by the first decode step (SetDraftTokenIds): the step emits the
    /// accepted prefix and the token after it, like the decode steps it replaces would have.</summary>
    public IReadOnlyList<int> DraftTokenIds { get; set; } = [];
    /// <summary>The optional constraint used to guide the generation (SetConstraint), e.g. an LLGuidance grammar. With
    /// thinking enabled it applies after the thinking phase.</summary>
    public IConstraint? Constraint { get; set; }

    /// <summary>A shallow copy.</summary>
    internal DecodeConfig Clone() => (DecodeConfig)MemberwiseClone();
}
