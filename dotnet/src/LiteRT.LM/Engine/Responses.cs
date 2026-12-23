// Port of Responses / TaskState / IsTaskEndState (runtime/engine/io_types.{h,cc}).
using LiteRT.LM.Executor;

namespace LiteRT.LM.Engine;

/// <summary>Upstream <c>TaskState</c>.</summary>
public enum TaskState
{
    /// <summary>The task is in an unknown state.</summary>
    Unknown,
    /// <summary>The task is created and waiting for other dependent tasks.</summary>
    Created,
    /// <summary>The task is queued to be processed.</summary>
    Queued,
    /// <summary>The task is being processed.</summary>
    Processing,
    /// <summary>The task is done.</summary>
    Done,
    /// <summary>The task is done because the max number of tokens is reached.</summary>
    MaxNumTokensReached,
    /// <summary>The task is failed.</summary>
    Failed,
    /// <summary>The task was cancelled because a dependent task failed.</summary>
    DependentTaskFailed,
    /// <summary>The task is cancelled.</summary>
    Cancelled,
    /// <summary>The task was cancelled because a dependent task was cancelled.</summary>
    DependentTaskCancelled,
    /// <summary>The last callback is queued to be called (internal state, never passed to a callback).</summary>
    LastCallbackQueued,
}

/// <summary>Port of the free functions of io_types.h on <see cref="TaskState"/>.</summary>
public static class TaskStates
{
    /// <summary>Port of <c>IsTaskEndState</c>.</summary>
    public static bool IsTaskEndState(TaskState taskState) =>
        taskState is TaskState.Done or TaskState.MaxNumTokensReached or TaskState.Failed or TaskState.DependentTaskFailed
            or TaskState.Cancelled or TaskState.DependentTaskCancelled;
}

/// <summary>Port of <c>Responses</c>: per-candidate texts, scores, token ids (and token scores for scoring).</summary>
public sealed class Responses(TaskState state)
{
    public TaskState TaskState { get; set; } = state;
    public List<string> Texts { get; init; } = [];
    public List<float> Scores { get; init; } = [];
    public List<int> TokenLengths { get; init; } = [];
    public List<int[]> TokenIds { get; init; } = [];
    public List<float[]> TokenScores { get; init; } = [];
    /// <summary>The executor statistics of the turn (GetExecutorStats / SetExecutorStats): set on the terminal response
    /// of a decode whose executor reports cumulative statistics; null otherwise.</summary>
    public ExecutorStats? ExecutorStats { get; set; }
}
