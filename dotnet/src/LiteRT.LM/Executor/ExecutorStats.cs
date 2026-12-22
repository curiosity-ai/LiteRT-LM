// Port of the step timings of runtime/executor/executor_stats.{h,cc}.
namespace LiteRT.LM.Executor;

/// <summary>Port of <c>ExecutorStats</c> (plain decode steps and logits steps; MTP metrics are not ported).</summary>
public sealed class ExecutorStats
{
    public long PlainSteps { get; private set; }
    public TimeSpan PlainStepTime { get; private set; }
    public long LogitsSteps { get; private set; }
    public TimeSpan LogitsStepTime { get; private set; }

    public void AccumulatePlainStep(TimeSpan t)
    {
        PlainSteps++;
        PlainStepTime += t;
    }

    public void AccumulateLogitsStep(TimeSpan t)
    {
        LogitsSteps++;
        LogitsStepTime += t;
    }
}
