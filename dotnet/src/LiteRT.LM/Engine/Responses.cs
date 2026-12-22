// Port of Responses / TaskState (runtime/engine/io_types.h).
namespace LiteRT.LM.Engine;

/// <summary>Upstream <c>TaskState</c>.</summary>
public enum TaskState { Unknown, Created, Queued, Processing, Done, MaxNumTokensReached, Failed, DependentTaskFailed, Cancelled }

/// <summary>Port of <c>Responses</c>: per-candidate texts, scores, token ids (and token scores for scoring).</summary>
public sealed class Responses(TaskState state)
{
    public TaskState TaskState { get; set; } = state;
    public List<string> Texts { get; init; } = [];
    public List<float> Scores { get; init; } = [];
    public List<int> TokenLengths { get; init; } = [];
    public List<int[]> TokenIds { get; init; } = [];
    public List<float[]> TokenScores { get; init; } = [];
}
