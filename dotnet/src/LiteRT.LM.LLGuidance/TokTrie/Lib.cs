// Port of toktrie-1.9.1/src/lib.rs (InferenceCapabilities, StepArg, Splice, Branch, StepResult).

namespace LiteRT.LM.LLGuidance.TokTrie;

/// <summary>Defines what is allowed in a <see cref="Branch{S}"/>.</summary>
public sealed class InferenceCapabilities
{
    /// <summary>Unconditional splice is allowed.</summary>
    public bool FfTokens { get; set; }

    /// <summary>Conditional (and unconditional) splices are allowed.</summary>
    public bool ConditionalFfTokens { get; set; }

    /// <summary>Backtracking is allowed.</summary>
    public bool Backtrack { get; set; }

    /// <summary>More than one branch is allowed.</summary>
    public bool Fork { get; set; }

    public InferenceCapabilities Clone() => (InferenceCapabilities)MemberwiseClone();
}

public sealed class StepArg
{
    /// <summary>Sampling result for the previous iteration (backtrack, then append tokens).</summary>
    public uint Backtrack { get; set; }

    public List<uint> Tokens { get; set; } = [];

    /// <summary>The token that was sampled (after applying the mask), before any splicing.</summary>
    public uint? Sampled { get; set; }

    public static StepArg Empty() => new();

    public void SaveTokens(List<uint> accTokens)
    {
        var bt = (int)Backtrack;
        if (bt > accTokens.Count) throw new InvalidOperationException("attempting to backtrack past beginning");
        accTokens.RemoveRange(accTokens.Count - bt, bt);
        accTokens.AddRange(Tokens);
    }

    public static StepArg FromSplice(Splice s, uint? sampled) =>
        new() { Backtrack = s.Backtrack, Tokens = [.. s.FfTokens], Sampled = sampled };

    public static StepArg FromSampledToken(uint tok) => new() { Backtrack = 0, Tokens = [tok], Sampled = tok };
}

/// <summary>Describes what to do after sampling.</summary>
public sealed class Splice
{
    /// <summary>If one of these tokens is sampled, this sequence is appended; empty = unconditionally.</summary>
    public List<uint> WhenSampled { get; set; } = [];

    /// <summary>Backtrack this much before appending this sequence (this includes the sampled token if any).</summary>
    public uint Backtrack { get; set; }

    /// <summary>Append these tokens after backtracking.</summary>
    public List<uint> FfTokens { get; set; } = [];

    public static Splice Noop() => new();

    public static Splice FromTokens(List<uint> ffTokens) => new() { FfTokens = ffTokens };

    public Splice Clone() => new() { WhenSampled = [.. WhenSampled], Backtrack = Backtrack, FfTokens = [.. FfTokens] };
}

public sealed class Branch<S> where S : class
{
    /// <summary>If null, no sampling is performed; otherwise only tokens from the set are allowed.</summary>
    public S? SampleMask { get; set; }

    /// <summary>Override temperature for sampling. It may or may not be sticky.</summary>
    public float? Temperature { get; set; }

    /// <summary>What to do after sampling; without sampling there should be exactly one unconditional splice.</summary>
    public List<Splice> Splices { get; set; } = [];

    public Branch<T> MapMask<T>(Func<S, T> f) where T : class =>
        new()
        {
            SampleMask = SampleMask is null ? null : f(SampleMask),
            Temperature = Temperature,
            Splices = [.. Splices.Select(s => s.Clone())],
        };

    public Splice? FindSplice(uint sampled) =>
        Splices.FirstOrDefault(s => s.WhenSampled.Count == 0 || s.WhenSampled.Contains(sampled));

    public Splice Spliced(uint sampled) =>
        FindSplice(sampled)?.Clone() ?? new Splice { Backtrack = 0, FfTokens = [sampled] };

    public Splice? UnconditionalSplice() =>
        Splices.Count == 1 && Splices[0].WhenSampled.Count == 0 ? Splices[0] : null;

    public bool HasBacktrack()
    {
        var maxBt = SampleMask is null ? 0u : 1u;
        return Splices.Any(s => s.Backtrack > maxBt);
    }

    public bool HasFfTokens() => Splices.Count != 0;

    public static Branch<S> Stop() => new();

    public bool IsStop() => SampleMask is null && Splices.Count == 0;

    public static Branch<S> Splice(uint backtrack, List<uint> ffTokens) =>
        new() { Splices = [new Splice { Backtrack = backtrack, FfTokens = ffTokens }] };

    public static Branch<S> Noop() => Splice(0, []);

    public static Branch<S> Sample(S set, float? temperature) => new() { SampleMask = set, Temperature = temperature };
}

/// <summary>Rust: <c>pub type StepResult = Branch&lt;SimpleVob&gt;</c>.</summary>
public static class StepResult
{
    public static Branch<SimpleVob> Stop() => Branch<SimpleVob>.Stop();
    public static Branch<SimpleVob> Noop() => Branch<SimpleVob>.Noop();
    public static Branch<SimpleVob> Sample(SimpleVob set, float? temperature) => Branch<SimpleVob>.Sample(set, temperature);
    public static Branch<SimpleVob> Splice(uint backtrack, List<uint> ffTokens) => Branch<SimpleVob>.Splice(backtrack, ffTokens);
}
