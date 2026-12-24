// Port of runtime/components/embedding_lookup/embedding_lookup_multi_modal.{h,cc},
// embedding_lookup_end_of_multi_modal.{h,cc} and embedding_lookup_manager.{h,cc}.
//
// Port note: the models are compiled for the CPU (the port has no NPU). The multimodal lookup keeps its own copy of the
// encoder output instead of a locked duplicate of the buffer.
using System.Runtime.InteropServices;

namespace LiteRT.LM.Components.EmbeddingLookup;

/// <summary>The special token ids of vision and audio soft tokens (ExecutorVisionData / ExecutorAudioData::kSpecialToken)
/// and of the end of an image / audio (kEndToken).</summary>
public static class MultiModalSpecialTokens
{
    public const int Vision = -1;
    public const int Audio = -2;
    public const int VisionEnd = -3;
    public const int AudioEnd = -4;
}

/// <summary>EmbeddingLookupMultiModal: hands out a vision or audio encoder's embeddings, in order, to the positions of
/// its special token.</summary>
public sealed class EmbeddingLookupMultiModal
{
    private readonly float[] _embedding;
    private int _position;

    public int SpecialToken { get; }

    private EmbeddingLookupMultiModal(float[] embedding, int specialToken)
    {
        _embedding = embedding;
        SpecialToken = specialToken;
    }

    /// <summary>Create(embedding_buffer, special_token).</summary>
    public static EmbeddingLookupMultiModal Create(TensorBuffer? embeddings, int specialToken)
    {
        if (embeddings is null)
            throw LiteRtLmException.InvalidArgument("Cannot initialize embedding lookup with an embedding buffer that is null.");
        return new EmbeddingLookupMultiModal(embeddings.AsSpan<float>()[..(int)embeddings.TensorType.Layout.NumElements].ToArray(), specialToken);
    }

    public bool HasRemainingEmbeddings => _position < _embedding.Length;

    private ReadOnlySpan<float> Remaining => _embedding.AsSpan(_position);

    public void LookupDecode(int token, Span<float> output) =>
        throw LiteRtLmException.Unimplemented("Multimodal embedding lookup is not supported for single token decode case.");

    public void LookupDecode(int token, TensorBuffer? output) =>
        throw LiteRtLmException.Unimplemented("Multimodal embedding lookup is not supported for single token decode case.");

    /// <summary>LookupPrefill(token, vector): the next embedding when <paramref name="token"/> is the special token.</summary>
    public void LookupPrefill(int token, Span<float> output)
    {
        if (token != SpecialToken) return;
        if (Remaining.Length < output.Length)
            throw LiteRtLmException.InvalidArgument("The embedding buffer is not large enough to contain the number of requested tokens.");
        Remaining[..output.Length].CopyTo(output);
        _position += output.Length;
    }

    /// <summary>LookupPrefill(tokens, tensor, byte_offset): the next embeddings at the special token's positions.</summary>
    public void LookupPrefill(ReadOnlySpan<int> tokens, TensorBuffer? output, long byteOffset)
    {
        if (output is null) throw LiteRtLmException.InvalidArgument("Output tensor is null.");
        var type = output.TensorType;
        if (type.ElementType != ElementType.Float32)
            throw LiteRtLmException.Unimplemented("The output tensor type for multimodal embedding lookup must be float32.");
        var dims = type.Layout.Dimensions;
        if (dims.Length < 3)
            throw LiteRtLmException.Unimplemented("The output tensor provided to the Embedding LookupPrefill function must have at least 3 dimensions.");
        if (dims[0] != 1)
            throw LiteRtLmException.Unimplemented(
                "The output tensor to fill with the multimodal embeddings must be have the 0th dimension as 1. Other sizes are not supported yet.");
        if (dims[1] < tokens.Length)
            throw LiteRtLmException.InvalidArgument("The output tensor to fill from the multimodal embeddings must have a 1st dimension that is at " +
                $"least the same size as the number of tokens. Requested tensor 1st dim: {dims[1]} but the number of tokens is {tokens.Length}");
        int floatsPerToken = 1;
        for (int i = 2; i < dims.Length; i++) floatsPerToken *= dims[i];
        var floats = output.AsSpan<float>();
        long bytesPerToken = floatsPerToken * sizeof(float);
        if (byteOffset + bytesPerToken * tokens.Length > output.PackedSize)
            throw LiteRtLmException.InvalidArgument("The byte offset and the total number of bytes to be written must not exceed the size of the output " +
                $"tensor. Byte offset: {byteOffset}. Bytes per token: {bytesPerToken}. Number of tokens: {tokens.Length}. Output tensor bytes: {output.PackedSize}");
        int p = (int)(byteOffset / sizeof(float));
        foreach (int token in tokens)
        {
            if (token == SpecialToken)
            {
                if (Remaining.Length < floatsPerToken)
                    throw LiteRtLmException.InvalidArgument("The embedding buffer is not large enough to contain the number of requested tokens.");
                Remaining[..floatsPerToken].CopyTo(floats.Slice(p, floatsPerToken));
                _position += floatsPerToken;
            }
            p += floatsPerToken;
        }
    }
}

/// <summary>
/// Port of <c>EndOfMultiModalEmbedding::ExternalWeightConfig</c> (also the external weight arguments of
/// <c>EmbeddingLookupText::Create</c> / <c>EmbeddingLookupManager::Create</c>): the file and sections of a model's
/// external weights (Options::SetExternalWeightScopedFile), and its in-memory weights (SetWeightInMemoryMap).
/// </summary>
/// <remarks>Port note: the lookup that receives the configuration owns <see cref="ExternalWeightFile"/> (upstream
/// moves it in) and closes it once the model is compiled (the compiled model's mappings outlive the handle).</remarks>
public sealed record ExternalWeightConfig
{
    public Util.ScopedFile? ExternalWeightFile { get; init; }
    public IReadOnlyDictionary<string, ScopedWeightSection> ExternalWeightSections { get; init; } = new Dictionary<string, ScopedWeightSection>();
    public IReadOnlyDictionary<string, ReadOnlyMemory<byte>>? WeightInMemoryMap { get; init; }

    /// <summary>The options' external weights, as Initialize sets them (the scoped file only with sections).</summary>
    internal void ApplyTo(Options options)
    {
        if (ExternalWeightFile is not null && ExternalWeightSections.Count > 0)
        {
            try
            {
                options.SetExternalWeightScopedFile(ExternalWeightFile.Handle, ExternalWeightSections);
            }
            catch (LiteRtException e)
            {
                throw LiteRtLmException.Internal(e.Message);
            }
        }
        if (WeightInMemoryMap is not null) options.SetWeightInMemoryMap(WeightInMemoryMap);
    }

    /// <summary>Compiles <paramref name="model"/> with these external weights, then closes the file.</summary>
    internal CompiledModel Compile(LiteRT.Environment env, Model model, Options options)
    {
        try
        {
            ApplyTo(options);
            return CompiledModel.Create(env, model, options);
        }
        finally
        {
            ExternalWeightFile?.Dispose();
        }
    }
}

/// <summary>EndOfMultiModalEmbedding: the fixed embedding (an input-less model's output) of an end-of-image / audio
/// special token.</summary>
public sealed class EndOfMultiModalEmbedding
{
    private readonly float[] _embedding;
    private readonly int[] _outputDims;

    public int SpecialToken { get; }

    private EndOfMultiModalEmbedding(float[] embedding, int[] outputDims, int specialToken)
    {
        _embedding = embedding;
        _outputDims = outputDims;
        SpecialToken = specialToken;
    }

    /// <summary>Create(env, model, special_token): runs the model once and keeps its output.</summary>
    public static EndOfMultiModalEmbedding Create(LiteRT.Environment env, Model model, int specialToken, Options? options = null) =>
        Create(env, model, specialToken, new ExternalWeightConfig(), options);

    /// <summary>Create(env, model, special_token, external_weight_file, external_weight_sections, weight_in_memory_map).</summary>
    public static EndOfMultiModalEmbedding Create(LiteRT.Environment env, Model model, int specialToken, ExternalWeightConfig externalWeights,
        Options? options = null)
    {
        options ??= new Options();
        options.HardwareAccelerators = HardwareAccelerator.Cpu;
        using var compiled = externalWeights.Compile(env, model, options);
        if (model.NumSignatures != 1)
            throw LiteRtLmException.InvalidArgument($"The Embedding model must have exactly one signature but got {model.NumSignatures}");
        var inputs = compiled.CreateInputBuffers(0);
        if (inputs.Length != 0) throw LiteRtLmException.InvalidArgument($"The Embedding model must have 0 input tensors but got {inputs.Length}");
        var outputs = compiled.CreateOutputBuffers(0);
        var type = outputs[0].TensorType;
        if (outputs.Length != 1) throw LiteRtLmException.InvalidArgument($"The Embedding model must have exactly one output tensor but got {outputs.Length}");
        if (type.ElementType != ElementType.Float32)
            throw LiteRtLmException.InvalidArgument("The output tensor from the Embedding model must be of type float32.");
        var dims = type.Layout.Dimensions;
        int floats = 1;
        for (int i = 2; i < dims.Length; i++) floats *= dims[i];
        if (outputs[0].PackedSize != floats * sizeof(float))
            throw LiteRtLmException.Internal("The output tensor from the Embedding model must be the correct size for the end of multi-modal embedding. " +
                $"Output tensor size: {outputs[0].PackedSize}. End of multi-modal embedding size: {floats}");
        compiled.Run(0, inputs, outputs);
        return new EndOfMultiModalEmbedding(outputs[0].AsSpan<float>()[..floats].ToArray(), [.. dims], specialToken);
    }

    public ReadOnlySpan<float> Embedding => _embedding;

    public void LookupDecode(int token, Span<float> output) =>
        throw LiteRtLmException.Unimplemented("LookupDecode is not implemented for EndOfMultiModalEmbedding.");

    public void LookupDecode(int token, TensorBuffer? output) =>
        throw LiteRtLmException.Unimplemented("LookupDecode is not implemented for EndOfMultiModalEmbedding.");

    public void LookupPrefill(int token, Span<float> output)
    {
        if (token != SpecialToken) return;
        if (output.Length != _embedding.Length)
            throw LiteRtLmException.InvalidArgument("The output vector is not the correct size for the end of multi-modal embedding. Output vector " +
                $"size: {output.Length}. End of multi-modal embedding size: {_embedding.Length}");
        _embedding.CopyTo(output);
    }

    public void LookupPrefill(ReadOnlySpan<int> tokens, TensorBuffer? output, long byteOffset)
    {
        if (output is null) throw LiteRtLmException.InvalidArgument("Output tensor is null.");
        var dims = output.TensorType.Layout.Dimensions;
        if (dims.Length != _outputDims.Length)
            throw LiteRtLmException.InvalidArgument("The output tensor from the EndOfMultiModalEmbedding model must be have the same number of " +
                $"dimensions as the requested tensor. Requested tensor dims: {dims.Length}. Output tensor dims: {dims.Length}");
        if (dims.Length < 3)
            throw LiteRtLmException.Unimplemented(
                "The output tensor provided to the EndOfMultiModalEmbedding Lookup function must have  at least 3 dimensions.");
        if (_outputDims.Length < 3)
            throw LiteRtLmException.Unimplemented("The output tensor from the EndOfMultiModalEmbedding model must have at least 3 dimensions.");
        if (dims[0] != 1)
            throw LiteRtLmException.Unimplemented(
                "The output tensor to fill from the EndOfMultiModalEmbedding model must be have the 0th dimension as 1. Other sizes are not supported yet.");
        if (dims[1] < tokens.Length)
            throw LiteRtLmException.InvalidArgument("The output tensor to fill from the EndOfMultiModalEmbedding model must have a 1st dimension that " +
                $"is at least the same size as the number of tokens. Requested tensor 1st dim: {dims[1]} but the number of tokens is {tokens.Length}");
        for (int i = 2; i < dims.Length; i++)
            if (dims[i] != _outputDims[i])
                throw LiteRtLmException.InvalidArgument("The output tensor from the EndOfMultiModalEmbedding model must be have the same dimensions as " +
                    $"the requested tensor for dims > 1. Requested tensor dim for {i}: {dims[i]}. Output tensor dims: {dims[i]}");
        long bytesPerToken = _embedding.Length * sizeof(float);
        if (byteOffset + bytesPerToken * tokens.Length > output.PackedSize)
            throw LiteRtLmException.InvalidArgument("The byte offset and the total number of bytes to be written must not exceed the size of the output " +
                $"tensor. Byte offset: {byteOffset}. Bytes per token: {bytesPerToken}. Number of tokens: {tokens.Length}. Output tensor bytes: {output.PackedSize}");
        var floats = output.AsSpan<float>();
        int p = (int)(byteOffset / sizeof(float));
        foreach (int token in tokens)
        {
            if (token == SpecialToken) _embedding.CopyTo(floats.Slice(p, _embedding.Length));
            p += _embedding.Length;
        }
    }
}

/// <summary>EmbeddingLookupManager: text embeddings, plus the vision / audio embeddings of the current prefill and the
/// end-of-multimodal embeddings.</summary>
public sealed class EmbeddingLookupManager : IDisposable
{
    private readonly EmbeddingLookupText _text;
    private readonly bool _fullySupportsMultiModal;
    private readonly List<EmbeddingLookupMultiModal> _multiModal = [];
    private readonly List<EndOfMultiModalEmbedding> _endOfMultiModal = [];

    private EmbeddingLookupManager(EmbeddingLookupText text, bool fullySupportsMultiModal)
    {
        _text = text;
        _fullySupportsMultiModal = fullySupportsMultiModal;
    }

    public EmbeddingLookupText TextEmbeddingLookup => _text;

    /// <summary>Create(env, text_embedding_model, end_of_multi_modal_embedding_models, fully_supports_multi_modal, signature_key).</summary>
    public static EmbeddingLookupManager Create(LiteRT.Environment env, Model textEmbeddingModel, IReadOnlyDictionary<int, Model>? endOfMultiModalModels = null,
        bool fullySupportsMultiModal = true, string? signatureKey = null) =>
        Create(env, textEmbeddingModel, endOfMultiModalModels, fullySupportsMultiModal, signatureKey, null, null);

    /// <summary>Create(env, text_embedding_model, end_of_multi_modal_embedding_models, fully_supports_multi_modal,
    /// signature_key, external_weight_file, external_weight_sections, weight_in_memory_map,
    /// end_of_multi_modal_external_weights): <paramref name="externalWeights"/> are the text embedder's and
    /// <paramref name="endOfMultiModalExternalWeights"/> those of each end-of-multimodal model, by special token.</summary>
    public static EmbeddingLookupManager Create(LiteRT.Environment env, Model textEmbeddingModel, IReadOnlyDictionary<int, Model>? endOfMultiModalModels,
        bool fullySupportsMultiModal, string? signatureKey, ExternalWeightConfig? externalWeights,
        IReadOnlyDictionary<int, ExternalWeightConfig>? endOfMultiModalExternalWeights)
    {
        if (!fullySupportsMultiModal && endOfMultiModalModels is { Count: > 0 })
        {
            externalWeights?.ExternalWeightFile?.Dispose();
            throw LiteRtLmException.InvalidArgument("When fully_supports_multi_modal is false, end_of_multi_modal_embedding_models must be empty.");
        }
        return Create(env, EmbeddingLookupText.Create(env, textEmbeddingModel, signatureKey, externalWeights ?? new ExternalWeightConfig()),
            endOfMultiModalModels, fullySupportsMultiModal, endOfMultiModalExternalWeights);
    }

    /// <summary>Create(env, text_embedding_lookup, end_of_multi_modal_embedding_models, fully_supports_multi_modal).</summary>
    public static EmbeddingLookupManager Create(LiteRT.Environment env, EmbeddingLookupText text, IReadOnlyDictionary<int, Model>? endOfMultiModalModels = null,
        bool fullySupportsMultiModal = true, IReadOnlyDictionary<int, ExternalWeightConfig>? endOfMultiModalExternalWeights = null)
    {
        if (!fullySupportsMultiModal && endOfMultiModalModels is { Count: > 0 })
            throw LiteRtLmException.InvalidArgument("When fully_supports_multi_modal is false, end_of_multi_modal_embedding_models must be empty.");
        var manager = new EmbeddingLookupManager(text, fullySupportsMultiModal);
        try
        {
            foreach (var (token, model) in endOfMultiModalModels ?? new Dictionary<int, Model>())
            {
                var weights = endOfMultiModalExternalWeights is not null && endOfMultiModalExternalWeights.TryGetValue(token, out var w)
                    ? w
                    : new ExternalWeightConfig();
                manager._endOfMultiModal.Add(EndOfMultiModalEmbedding.Create(env, model, token, weights));
            }
        }
        catch
        {
            manager.Dispose();
            throw;
        }
        return manager;
    }

    /// <summary>UpdateMultiModalEmbeddings: the vision and (projected) audio embeddings of the next prefill.</summary>
    public void UpdateMultiModalEmbeddings(TensorBuffer? visionEmbeddings, TensorBuffer? projectedAudioEmbeddings)
    {
        foreach (var (embeddings, token) in new[] { (visionEmbeddings, MultiModalSpecialTokens.Vision), (projectedAudioEmbeddings, MultiModalSpecialTokens.Audio) })
        {
            if (embeddings is null) continue;
            if (!_fullySupportsMultiModal)
                throw LiteRtLmException.InvalidArgument("When fully_supports_multi_modal_ is false, multimodal embeddings must not be provided. Their " +
                    "entries will be default to the 0th embedding value of the text embedding table.");
            _multiModal.Add(EmbeddingLookupMultiModal.Create(embeddings, token));
        }
    }

    public void CleanupMultiModalEmbeddings() => _multiModal.Clear();

    /// <summary>LookupDecode(token, vector).</summary>
    public float[] LookupDecode(int token) => LookupDecode([token]);

    /// <summary>LookupDecode(tokens, vector).</summary>
    public float[] LookupDecode(ReadOnlySpan<int> tokens)
    {
        if (tokens.IsEmpty) throw LiteRtLmException.InvalidArgument("Token window must not be empty.");
        var output = new float[_text.FloatsPerToken];
        if (tokens[^1] < 0) throw LiteRtLmException.InvalidArgument("Multimodal embeddings are not supported during decode.");
        _text.LookupDecode(tokens, output);
        return output;
    }

    /// <summary>LookupDecode(token, tensor).</summary>
    public void LookupDecode(int token, TensorBuffer? output)
    {
        if (token < 0) throw LiteRtLmException.InvalidArgument("Multimodal embeddings are not supported during decode.");
        _text.LookupDecode(token, output);
    }

    /// <summary>LookupPrefill(token, vector).</summary>
    public float[] LookupPrefill(int token) => LookupPrefill([token]);

    /// <summary>LookupPrefill(tokens, vector): the embedding of the last token.</summary>
    public float[] LookupPrefill(ReadOnlySpan<int> tokens)
    {
        if (tokens.IsEmpty) throw LiteRtLmException.InvalidArgument("Token window must not be empty.");
        var output = new float[_text.FloatsPerToken];
        int token = tokens[^1];
        if (token >= 0) _text.LookupPrefill(tokens, output);
        else if (_fullySupportsMultiModal)
        {
            foreach (var m in _multiModal) m.LookupPrefill(token, output);
            foreach (var e in _endOfMultiModal) e.LookupPrefill(token, output);
        }
        else if (_text.TokenWindowSize > 1) _text.LookupPrefill(tokens, output);
        else _text.DefaultEmbeddingVector.CopyTo(output);
        return output;
    }

    /// <summary>LookupPrefill(tokens, tensor, token_offset, preceding_tokens).</summary>
    public void LookupPrefill(ReadOnlySpan<int> tokens, TensorBuffer? output, int tokenOffset, ReadOnlySpan<int> preceding = default)
    {
        int floatsPerToken = _text.FloatsPerToken;
        long byteOffset = (long)tokenOffset * sizeof(float) * floatsPerToken;
        _text.LookupPrefill(tokens, output, byteOffset, preceding);
        if (_fullySupportsMultiModal)
        {
            foreach (var m in _multiModal) m.LookupPrefill(tokens, output, byteOffset);
            foreach (var e in _endOfMultiModal) e.LookupPrefill(tokens, output, byteOffset);
        }
        else if (_text.TokenWindowSize == 1)
        {
            // Negative tokens get the default embedding, as far as the tensor holds. (The text lookup above rejected a
            // null output.)
            var floats = output!.AsSpan<float>();
            int last = (int)(output.PackedSize / sizeof(float)) - floatsPerToken;
            int p = -1;
            for (int i = 0; i < tokens.Length; i++)
            {
                if (tokens[i] < 0)
                {
                    if (p < 0) p = (int)(byteOffset / sizeof(float)) + i * floatsPerToken;
                    _text.DefaultEmbeddingVector.CopyTo(floats.Slice(p, floatsPerToken));
                }
                if (p >= 0)
                {
                    p += floatsPerToken;
                    if (p > last) break;
                }
            }
        }
        _multiModal.RemoveAll(m => !m.HasRemainingEmbeddings);
    }

    public void Dispose() => _text.Dispose();
}
