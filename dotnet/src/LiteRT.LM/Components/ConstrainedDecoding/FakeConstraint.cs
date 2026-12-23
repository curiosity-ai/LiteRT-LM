// Port of runtime/components/constrained_decoding/fake_constraint.{h,cc}: a constraint that forces a fixed sequence of
// token ids (for tests).
namespace LiteRT.LM.Components.ConstrainedDecoding;

/// <summary>FakeConstraint: the model is constrained to produce <paramref name="tokenIds"/> (the caller ensures they
/// are in the vocabulary and that the last one is a stop token).</summary>
public sealed class FakeConstraint(IReadOnlyList<int> tokenIds, int vocabularySize) : IConstraint
{
    private readonly int[] _tokenIds = [.. tokenIds];

    /// <summary>FakeState: an index into the token ids.</summary>
    public sealed record FakeState(int Index);

    public object Start() => new FakeState(0);

    public bool IsEnded(object state) => ((FakeState)state).Index == _tokenIds.Length;

    public int VocabularySize => vocabularySize;

    public object ComputeNext(object state, int token)
    {
        var fakeState = (FakeState)state;
        if (fakeState.Index >= _tokenIds.Length) throw LiteRtLmException.InvalidArgument("Invalid state");
        return new FakeState(fakeState.Index + 1);
    }

    public LogitMask? ComputeMask(object state)
    {
        var fakeState = (FakeState)state;
        if (fakeState.Index >= _tokenIds.Length) return BitmapLogitMask.CreateAllDisallowed(vocabularySize);
        return BitmapLogitMask.CreateSingleAllowedToken(vocabularySize, _tokenIds[fakeState.Index]);
    }

    public IBitmap? ComputeBitmap(object state) => new SingleAllowedTokenBitmap(_tokenIds[((FakeState)state).Index]);
}
