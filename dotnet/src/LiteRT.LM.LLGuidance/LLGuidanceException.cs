// Port note: llguidance, derivre and toktrie report errors with anyhow::Error (and assert!/panic! for invariant
// violations). The C# port throws LLGuidanceException where the Rust code returns an anyhow error, and keeps the
// upstream message text so error-message tests can be ported. Invariant violations (Rust panics) throw
// InvalidOperationException / ArgumentException.

namespace LiteRT.LM.LLGuidance;

/// <summary>An llguidance / derivre / toktrie error (Rust: <c>anyhow::Error</c>).</summary>
public class LLGuidanceException : Exception
{
    public LLGuidanceException(string message) : base(message) { }

    public LLGuidanceException(string message, Exception inner) : base(message, inner) { }
}
