// Port of llguidance-1.9.1/src/cancellation.rs (CancellationHandle, Cancelled).
//
// Port note: the Rust test-only `checkpoint` hooks (used to interrupt work at precise points in the crate's own
// cancellation tests) are not ported.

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

/// <summary>A parser or matcher observed a permanent cancellation request (Rust <c>Cancelled</c>).</summary>
public sealed class CancelledException : LLGuidanceException
{
    public CancelledException() : base("operation cancelled") { }
}
