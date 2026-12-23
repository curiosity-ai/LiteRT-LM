// Port of llguidance-1.9.1/src/cancellation.rs (CancellationHandle, Cancelled, the test-only checkpoint hooks).
//
// Port note: the crate compiles `checkpoint` (progress hooks the cancellation tests interrupt work at) into its test
// builds only; the port keeps them behind a flag that is on while a test has hooks installed
// (CancellationCheckpoints.Install), one static read at each checkpoint.

namespace LiteRT.LM.LLGuidance;

/// <summary>
/// A permanent cancellation request for one parser or matcher. Cloned handles (same instance here) control the same
/// cancellation state; <see cref="Snapshot"/> makes an independent copy.
/// </summary>
public sealed class CancellationHandle
{
    private volatile bool _cancelled;

    public void Cancel() => _cancelled = true;

    public bool IsCancelled => _cancelled;

    internal void Check()
    {
        if (_cancelled) throw new CancelledException();
    }

    internal CancellationHandle Snapshot() => new() { _cancelled = _cancelled };
}

/// <summary>The test-only progress hooks of cancellation.rs (`checkpoint`, IN_START_TRANSITION).</summary>
internal static class CancellationCheckpoints
{
    private static int _activeHooks;

    /// <summary>Whether a test has hooks installed; the checkpoints are skipped otherwise.</summary>
    internal static bool Enabled => Volatile.Read(ref _activeHooks) != 0;

    /// <summary>Installs <paramref name="hook"/> on the calling thread until the returned scope is disposed.</summary>
    internal static IDisposable Install(Action<string> hook)
    {
        Hook = hook;
        Interlocked.Increment(ref _activeHooks);
        return new Scope();
    }

    private sealed class Scope : IDisposable
    {
        public void Dispose()
        {
            Hook = null;
            Interlocked.Decrement(ref _activeHooks);
        }
    }

    /// <summary>The calling thread's progress hook (PROGRESS).</summary>
    [ThreadStatic] internal static Action<string>? Hook;

    /// <summary>Whether the lexer works on a start transition: its "lexer" checkpoints count as "start_transition".</summary>
    [ThreadStatic] internal static bool InStartTransition;

    internal static void Checkpoint(string point)
    {
        if (point == "lexer" && InStartTransition) point = "start_transition";
        Hook?.Invoke(point);
    }
}

/// <summary>A parser or matcher observed a permanent cancellation request (Rust <c>Cancelled</c>).</summary>
public sealed class CancelledException : LLGuidanceException
{
    public CancelledException() : base("operation cancelled") { }
}
