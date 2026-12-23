// Ports of runtime/components/constrained_decoding/: tool_utils_test.cc, constraint_provider_factory_test.cc,
// external_constraint_provider_test.cc and constraint_test.cc.
using System.Text.Json.Nodes;
using LiteRT.LM.Components.ConstrainedDecoding;
using Xunit;

namespace LiteRT.LM.Tests.ConstrainedDecoding;

public sealed class ToolUtilsTests
{
    [Fact]
    public void GetToolsArrayDirectArray()
    {
        var directArray = new JsonArray(JsonNode.Parse("""{"name": "test_tool"}"""));
        var result = Assert.IsType<JsonArray>(ToolUtils.GetToolsArray(directArray));
        Assert.Single(result);
        Assert.Equal("test_tool", (string)result[0]!["name"]!);
    }

    [Fact]
    public void GetToolsArrayWrappedObjects()
    {
        foreach (string key in new[] { "oneOf", "one_of", "anyOf", "any_of", "tools" })
        {
            var wrapped = new JsonObject { [key] = new JsonArray(JsonNode.Parse("""{"name": "test_tool"}""")) };
            var unwrapped = Assert.IsType<JsonArray>(ToolUtils.GetToolsArray(wrapped));
            Assert.Single(unwrapped);
            Assert.Equal("test_tool", (string)unwrapped[0]!["name"]!);
        }
    }

    [Fact]
    public void GetToolsArrayUnrecognizedObjectReturnsSelf()
    {
        var obj = JsonNode.Parse("""{"unknown": 123}""");
        var result = Assert.IsType<JsonObject>(ToolUtils.GetToolsArray(obj));
        Assert.Equal(123, (int)result["unknown"]!);
    }
}

public sealed class ConstraintProviderFactoryTests
{
    private static FakeTokenizer Tokenizer() => new(["<pad>", "<eos>", "a", "b"], _ => []);

    [Fact]
    public void CreateExternalConstraintProvider() =>
        Assert.NotNull(ConstraintProviderFactory.CreateConstraintProvider(new ExternalConstraintConfig(), Tokenizer(), []));

    [Fact]
    public void CreateLlgConstraintProvider() =>
        Assert.NotNull(ConstraintProviderFactory.CreateConstraintProvider(new LlGuidanceConfig { EosIds = [1] }, Tokenizer(), []));

    [Fact]
    public void CreateLlgConstraintProviderInferEosId() =>
        // eos_ids is empty, but stop_token_ids has a valid token.
        Assert.NotNull(ConstraintProviderFactory.CreateConstraintProvider(new LlGuidanceConfig(), Tokenizer(), [[2]]));

    [Fact]
    public void CreateLlgConstraintProviderMissingEosId()
    {
        var e = Assert.Throws<LiteRtLmException>(() => ConstraintProviderFactory.CreateConstraintProvider(new LlGuidanceConfig(), Tokenizer(), []));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }
}

public sealed class ExternalConstraintProviderTests
{
    [Fact]
    public void Create() => Assert.NotNull(new ExternalConstraintProvider());

    [Fact]
    public void CreateConstraintSuccess()
    {
        var provider = new ExternalConstraintProvider();
        var fake = new FakeConstraint([1, 2, 3], 10);
        Assert.Same(fake, provider.CreateConstraint(new ExternalConstraintArg(fake)));
    }

    [Fact]
    public void CreateConstraintFailsWithWrongArg()
    {
        var e = Assert.Throws<LiteRtLmException>(() =>
            new ExternalConstraintProvider().CreateConstraint(new LlGuidanceConstraintArg(LlgConstraintType.Regex, "")));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("ExternalConstraintProvider only supports ExternalConstraintArg.", e.Message);
    }
}

public sealed class ConstraintTests
{
    /// <summary>A legacy constraint that only overrides ComputeBitmap.</summary>
    private sealed class LegacyBitmapConstraint(int vocabSize, int[] allowedTokens) : IConstraint
    {
        public object Start() => new object();
        public bool IsEnded(object state) => false;
        public int VocabularySize => vocabSize;
        public object ComputeNext(object state, int token) => new object();
        public IBitmap? ComputeBitmap(object state) => new SingleAllowedTokenBitmap(allowedTokens.Length == 0 ? 0 : allowedTokens[0]);
    }

    /// <summary>A modern constraint that only overrides ComputeMask.</summary>
    private sealed class ModernMaskConstraint(int vocabSize, int allowedToken) : IConstraint
    {
        public object Start() => new object();
        public bool IsEnded(object state) => false;
        public int VocabularySize => vocabSize;
        public object ComputeNext(object state, int token) => new object();
        public LogitMask? ComputeMask(object state) => BitmapLogitMask.CreateSingleAllowedToken(vocabSize, allowedToken);
    }

    /// <summary>A constraint that returns an error in ComputeBitmap.</summary>
    private sealed class ErrorBitmapConstraint : IConstraint
    {
        public object Start() => new object();
        public bool IsEnded(object state) => false;
        public int VocabularySize => 10;
        public object ComputeNext(object state, int token) => new object();
        public IBitmap? ComputeBitmap(object state) => throw LiteRtLmException.Internal("Bitmap computation failed");
    }

    [Fact]
    public void ComputeMaskDefaultDelegatesToComputeBitmap()
    {
        IConstraint constraint = new LegacyBitmapConstraint(8, [3]);
        var mask = Assert.IsType<BitmapLogitMask>(constraint.ComputeMask(constraint.Start()));
        Assert.Equal(8, mask.VocabSize);
        Assert.False(mask.IsAllowed(0));
        Assert.False(mask.IsAllowed(1));
        Assert.False(mask.IsAllowed(2));
        Assert.True(mask.IsAllowed(3));
        Assert.False(mask.IsAllowed(4));
    }

    [Fact]
    public void ComputeMaskPropagatesComputeBitmapError()
    {
        IConstraint constraint = new ErrorBitmapConstraint();
        var e = Assert.Throws<LiteRtLmException>(() => constraint.ComputeMask(constraint.Start()));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Equal("Bitmap computation failed", e.Message);
    }

    [Fact]
    public void ComputeBitmapReturnsUnimplementedByDefault()
    {
        IConstraint constraint = new ModernMaskConstraint(8, 5);
        var state = constraint.Start();
        var e = Assert.Throws<LiteRtLmException>(() => constraint.ComputeBitmap(state));
        Assert.Equal(StatusCode.Unimplemented, e.Code);
        // ComputeMask works directly.
        var mask = Assert.IsType<BitmapLogitMask>(constraint.ComputeMask(state));
        Assert.True(mask.IsAllowed(5));
        Assert.False(mask.IsAllowed(0));
    }
}

/// <summary>Randomized check of the optimized BitmapLogitMask.Apply against upstream's per-bit ApplyBitmapImpl.</summary>
public sealed class BitmapLogitMaskApplyTests
{
    [Fact]
    public void OptimizedApplyMatchesPerBitReference()
    {
        var rng = new Random(5);
        for (int iter = 0; iter < 300; iter++)
        {
            int vocab = rng.Next(0, 700);
            int numWords = Math.Max(0, (vocab + 63) / 64 - (rng.Next(4) == 0 ? 1 : 0));
            var words = new ulong[numWords];
            for (int i = 0; i < numWords; i++)
                words[i] = rng.Next(4) switch { 0 => 0UL, 1 => ~0UL, _ => (ulong)rng.NextInt64() ^ ((ulong)rng.NextInt64() << 1) };
            int len = Math.Max(0, vocab + rng.Next(-10, 80));
            var logits = Enumerable.Range(0, len).Select(i => (float)i).ToArray();
            var expected = (float[])logits.Clone();
            for (int i = 0; i < len; i++)
            {
                bool allowed = i < vocab && i / 64 < numWords && (words[i / 64] & (1UL << (i % 64))) != 0;
                if (!allowed) expected[i] = float.NegativeInfinity;
            }
            new BitmapLogitMask(vocab, words).Apply(logits);
            Assert.Equal(expected, logits);
        }
    }
}
