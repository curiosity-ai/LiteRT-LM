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
}
