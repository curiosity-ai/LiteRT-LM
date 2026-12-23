// Port of the InputData variant of support/util/io_types.{h,cc} (re-exported by runtime/engine/io_types.h): InputText,
// InputImageEnd, InputAudioEnd and CreateInputDataCopy. InputImage and InputAudio, the other alternatives, live with the
// preprocessors (Components/Preprocessor).
//
// Port note: std::variant<InputText, InputImage, InputImageEnd, InputAudio, InputAudioEnd> becomes the abstract class
// InputData that the five alternatives derive from. A string converts implicitly to an InputText.
namespace LiteRT.LM.Engine;

/// <summary>One piece of a prompt: text, an image, the end of an image, audio, or the end of an audio.</summary>
public abstract class InputData
{
    /// <summary>A raw text input.</summary>
    public static implicit operator InputData(string text) => new InputText(text);

    /// <summary>CreateInputDataCopy: a copy whose tensors are shared (upstream duplicates the buffer handles).</summary>
    public abstract InputData CreateCopy();
}

/// <summary>InputText: a raw text string, or its token ids (the preprocessed text tensor).</summary>
public sealed class InputText : InputData, IEquatable<InputText>
{
    private readonly string? _rawText;
    private readonly int[]? _tokenIds;

    public InputText(string rawText) => _rawText = rawText;

    /// <summary>The preprocessed text: token ids.</summary>
    public InputText(int[] tokenIds) => _tokenIds = tokenIds;

    /// <summary>IsTensorBuffer: whether the text is preprocessed into token ids.</summary>
    public bool IsTensorBuffer => _tokenIds is not null;

    /// <summary>GetRawTextString.</summary>
    public string GetRawTextString() =>
        _rawText ?? throw LiteRtLmException.FailedPrecondition("The text is preprocessed into a tensor buffer, not a raw string.");

    /// <summary>GetPreprocessedTextTensor: the token ids.</summary>
    public int[] GetPreprocessedTextTensor() =>
        _tokenIds ?? throw LiteRtLmException.FailedPrecondition("The text is a raw string, not a preprocessed tensor buffer.");

    public override InputData CreateCopy() => _tokenIds is not null ? new InputText((int[])_tokenIds.Clone()) : new InputText(_rawText!);

    public bool Equals(InputText? other) =>
        other is not null && _rawText == other._rawText &&
        (_tokenIds is null ? other._tokenIds is null : other._tokenIds is not null && _tokenIds.AsSpan().SequenceEqual(other._tokenIds));

    public override bool Equals(object? obj) => obj is InputText t && Equals(t);

    public override int GetHashCode() => _rawText?.GetHashCode(StringComparison.Ordinal) ?? (_tokenIds?.Length ?? 0);

    public override string ToString() => _rawText ?? $"[{string.Join(", ", _tokenIds!)}]";
}

/// <summary>InputImageEnd: marks the end of an image (the vision end token).</summary>
public sealed class InputImageEnd : InputData
{
    public override InputData CreateCopy() => new InputImageEnd();
    public override bool Equals(object? obj) => obj is InputImageEnd;
    public override int GetHashCode() => 1;
}

/// <summary>InputAudioEnd: marks the end of an audio (the audio end token).</summary>
public sealed class InputAudioEnd : InputData
{
    public override InputData CreateCopy() => new InputAudioEnd();
    public override bool Equals(object? obj) => obj is InputAudioEnd;
    public override int GetHashCode() => 2;
}
