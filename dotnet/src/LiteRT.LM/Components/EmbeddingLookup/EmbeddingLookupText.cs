// Port of runtime/components/embedding_lookup/embedding_lookup_text.{h,cc} (and the interface of embedding_lookup.h).
//
// Port note: the model is compiled for the CPU (the port has no NPU); external weights (ExternalWeightConfig) are passed
// through the LiteRT Options when given.
namespace LiteRT.LM.Components.EmbeddingLookup;

/// <summary>EmbeddingLookupText: token embeddings from an embedder model (one token, or a window of preceding tokens and
/// the token for n-gram embedders).</summary>
public sealed class EmbeddingLookupText : IDisposable
{
    /// <summary>The token id that left-pads a missing window prefix.</summary>
    private const int WindowPadTokenId = -1;

    private readonly CompiledModel _compiled;
    private readonly string _signatureKey;
    private readonly TensorBuffer[] _inputs;
    private readonly TensorBuffer[] _outputs;
    private readonly float[] _defaultEmbedding;

    /// <summary>The embedder's output type ([1, 1, ...] per token).</summary>
    public RankedTensorType OutputBufferType { get; }
    public int FloatsPerToken { get; }
    public int TokenWindowSize { get; }
    /// <summary>The embedding of token 0, used for negative tokens and padding.</summary>
    public ReadOnlySpan<float> DefaultEmbeddingVector => _defaultEmbedding;

    private EmbeddingLookupText(CompiledModel compiled, string signatureKey, TensorBuffer[] inputs, TensorBuffer[] outputs, RankedTensorType outputType,
        int floatsPerToken, int windowSize)
    {
        _compiled = compiled;
        _signatureKey = signatureKey;
        _inputs = inputs;
        _outputs = outputs;
        OutputBufferType = outputType;
        FloatsPerToken = floatsPerToken;
        TokenWindowSize = windowSize;
        _defaultEmbedding = new float[floatsPerToken];
    }

    /// <summary>Create(env, model, signature_key): compiles the embedder for the CPU.</summary>
    public static EmbeddingLookupText Create(LiteRT.Environment env, Model model, string? signatureKey = null, Options? options = null) =>
        Create(env, model, signatureKey, new ExternalWeightConfig(), options);

    /// <summary>Create(env, model, signature_key, external_weight_file, external_weight_sections, weight_in_memory_map):
    /// compiles the embedder for the CPU with its external weights.</summary>
    public static EmbeddingLookupText Create(LiteRT.Environment env, Model model, string? signatureKey, ExternalWeightConfig externalWeights,
        Options? options = null)
    {
        options ??= new Options();
        options.HardwareAccelerators = HardwareAccelerator.Cpu;
        return Create(externalWeights.Compile(env, model, options), model, signatureKey);
    }

    /// <summary>Create(env, compiled_model, signature_key): an already compiled embedder (the signatures are the compiled
    /// model's).</summary>
    public static EmbeddingLookupText Create(LiteRT.Environment env, CompiledModel compiled, string? signatureKey = null) =>
        Create(compiled, compiled.Model, signatureKey);

    /// <summary>Create(env, compiled_model, signature_key) / Initialize.</summary>
    public static EmbeddingLookupText Create(CompiledModel compiled, Model model, string? signatureKey = null)
    {
        try
        {
            var signatures = model.Signatures;
            if (signatureKey is not null)
            {
                if (!signatures.Any(s => s.Key == signatureKey))
                    throw LiteRtLmException.InvalidArgument($"The provided signature key '{signatureKey}' was not found in the model's signatures.");
            }
            else signatureKey = signatures[0].Key;
            var inputs = compiled.CreateInputBuffers(signatureKey);
            if (inputs.Length != 1)
                throw LiteRtLmException.InvalidArgument($"The Embedding model must have exactly one input tensor but got {inputs.Length}");
            long inputSize = inputs[0].PackedSize;
            if (inputSize == 0 || inputSize % sizeof(int) != 0)
                throw LiteRtLmException.InvalidArgument($"Input tensor bytes must be a positive multiple of 4 but got {inputSize}");
            int window = (int)(inputSize / sizeof(int));
            if (window > 1)
            {
                var inputType = inputs[0].TensorType;
                if (inputType.ElementType != ElementType.Int32)
                    throw LiteRtLmException.InvalidArgument("The input tensor to a windowed Embedding model must be of type int32.");
                var dims = inputType.Layout.Dimensions;
                for (int i = 0; i + 1 < dims.Length; i++)
                    if (dims[i] != 1)
                        throw LiteRtLmException.InvalidArgument(
                            $"All but the last dimension of the input tensor to a windowed Embedding model must be 1, but dimension {i} is {dims[i]}.");
            }
            var outputs = compiled.CreateOutputBuffers(signatureKey);
            if (outputs.Length == 0) throw LiteRtLmException.InvalidArgument("The Embedding model must have exactly one output tensor but got 0");
            var outputType = outputs[0].TensorType;
            if (outputType.ElementType != ElementType.Float32)
                throw LiteRtLmException.InvalidArgument("The output tensor from the Embedding model must be of type float32.");
            int floats = 1;
            var outDims = outputType.Layout.Dimensions;
            for (int i = 2; i < outDims.Length; i++) floats *= outDims[i];
            var lookup = new EmbeddingLookupText(compiled, signatureKey, inputs, outputs, outputType, floats, window);
            // The default embedding is the embedding of token 0.
            lookup.LookupInternal(0, System.Runtime.InteropServices.MemoryMarshal.AsBytes(lookup._defaultEmbedding.AsSpan()), []);
            return lookup;
        }
        catch
        {
            compiled.Dispose();
            throw;
        }
    }

    private static void FillPrecedingWindowPrefix(ReadOnlySpan<int> preceding, Span<int> prefix)
    {
        prefix.Fill(WindowPadTokenId);
        int copy = Math.Min(preceding.Length, prefix.Length);
        preceding[(preceding.Length - copy)..].CopyTo(prefix[(prefix.Length - copy)..]);
    }

    private void LookupWindow(ReadOnlySpan<int> window, Span<byte> buffer)
    {
        if (window.Length != TokenWindowSize)
            throw LiteRtLmException.InvalidArgument($"Token window size mismatch: expected {TokenWindowSize}, got {window.Length}");
        window.CopyTo(_inputs[0].AsSpan<int>());
        _compiled.Run(_signatureKey, _inputs, _outputs);
        var output = _outputs[0].AsBytes();
        if (buffer.Length != output.Length)
            throw LiteRtLmException.InvalidArgument("The output tensor from the Embedding model must be have the same number of bytes as the requested " +
                $"tensor. Requested tensor bytes: {buffer.Length}. Output tensor bytes: {output.Length}");
        output.CopyTo(buffer);
    }

    private void LookupInternal(int token, Span<byte> buffer, ReadOnlySpan<int> preceding)
    {
        if (TokenWindowSize == 1)
        {
            if (token < 0)
            {
                System.Runtime.InteropServices.MemoryMarshal.AsBytes(_defaultEmbedding.AsSpan())[..buffer.Length].CopyTo(buffer);
                return;
            }
            LookupWindow([token], buffer);
            return;
        }
        // Windowed (n-gram) embedders get [preceding..., token], negative ids included.
        Span<int> window = stackalloc int[TokenWindowSize];
        FillPrecedingWindowPrefix(preceding, window[..^1]);
        window[^1] = token;
        LookupWindow(window, buffer);
    }

    /// <summary>LookupPrefill(tokens, vector): the embedding of the last token, with the others as its window prefix.</summary>
    public void LookupPrefill(ReadOnlySpan<int> tokens, Span<float> output)
    {
        if (tokens.IsEmpty) throw LiteRtLmException.InvalidArgument("Token window must not be empty.");
        if (output.Length != FloatsPerToken)
            throw LiteRtLmException.InvalidArgument($"The text embedding lookup output vector must be of size {FloatsPerToken} but got {output.Length}");
        LookupInternal(tokens[^1], System.Runtime.InteropServices.MemoryMarshal.AsBytes(output), tokens[..^1]);
    }

    /// <summary>LookupPrefill(token, vector).</summary>
    public void LookupPrefill(int token, Span<float> output) => LookupPrefill([token], output);

    /// <summary>LookupDecode(tokens, vector): the same as prefill for text embeddings.</summary>
    public void LookupDecode(ReadOnlySpan<int> tokens, Span<float> output) => LookupPrefill(tokens, output);

    /// <summary>LookupDecode(token, vector).</summary>
    public void LookupDecode(int token, Span<float> output) => LookupPrefill([token], output);

    /// <summary>LookupDecode(token, tensor): the embedding of one token into a tensor shaped like the embedder's output.</summary>
    public void LookupDecode(int token, TensorBuffer? output)
    {
        if (output is null) throw LiteRtLmException.InvalidArgument("Decode output tensor buffer is null.");
        var dims = output.TensorType.Layout.Dimensions;
        var expected = OutputBufferType.Layout.Dimensions;
        if (dims.Length != expected.Length)
            throw LiteRtLmException.InvalidArgument("The output tensor from the Embedding model must be have the same number of dimensions as the " +
                $"requested tensor. Requested tensor dims: {dims.Length}. Output tensor dims: {expected.Length}");
        for (int i = 0; i < dims.Length; i++)
            if (dims[i] != expected[i])
                throw LiteRtLmException.InvalidArgument("The output tensor from the Embedding model must be have the same dimensions as the requested " +
                    $"tensor. Requested tensor dim for {i}: {dims[i]}. Output tensor dims: {expected[i]}");
        LookupInternal(token, output.AsBytes(), []);
    }

    /// <summary>LookupPrefill(tokens, tensor, byte_offset, preceding_tokens): the tokens' embeddings from
    /// <paramref name="byteOffset"/> on, and the default embedding for the rest of the tensor's tokens.</summary>
    public void LookupPrefill(ReadOnlySpan<int> tokens, TensorBuffer? output, long byteOffset, ReadOnlySpan<int> preceding = default)
    {
        if (output is null) throw LiteRtLmException.InvalidArgument("Prefill output tensor buffer is null.");
        var dims = output.TensorType.Layout.Dimensions;
        var expected = OutputBufferType.Layout.Dimensions;
        if (dims.Length != expected.Length)
            throw LiteRtLmException.InvalidArgument("The output tensor from the Embedding model must be have the same number of dimensions as the " +
                $"requested tensor. Requested tensor dims: {dims.Length}. Output tensor dims: {expected.Length}");
        if (dims.Length < 3)
            throw LiteRtLmException.Unimplemented("The output tensor provided to the Embedding Lookup function must have  at least 3 dimensions.");
        if (expected.Length < 3) throw LiteRtLmException.Unimplemented("The output tensor from the Embedding model must have at least 3 dimensions.");
        if (dims[0] != 1)
            throw LiteRtLmException.Unimplemented(
                "The output tensor to fill from the Embedding model must be have the 0th dimension as 1. Other sizes are not supported yet.");
        if (dims[1] < tokens.Length)
            throw LiteRtLmException.InvalidArgument("The output tensor to fill from the Embedding model must have a 1st dimension that is at least the " +
                $"same size as the number of tokens. Requested tensor 1st dim: {dims[1]} but the number of tokens is {tokens.Length}");
        for (int i = 2; i < dims.Length; i++)
            if (dims[i] != expected[i])
                throw LiteRtLmException.InvalidArgument("The output tensor from the Embedding model must be have the same dimensions as the requested " +
                    $"tensor for dims > 1. Requested tensor dim for {i}: {dims[i]}. Output tensor dims: {expected[i]}");
        var bytes = output.AsBytes();
        int bytesPerToken = FloatsPerToken * sizeof(float);
        if (byteOffset + (long)bytesPerToken * tokens.Length > bytes.Length)
            throw LiteRtLmException.InvalidArgument("The byte offset and the total number of bytes to be written must not exceed the size of the output " +
                $"tensor. Byte offset: {byteOffset}. Bytes per token: {bytesPerToken}. Number of tokens: {tokens.Length}. Output tensor bytes: {bytes.Length}");
        int p = (int)byteOffset;
        if (TokenWindowSize > 1)
        {
            Span<int> window = stackalloc int[TokenWindowSize];
            FillPrecedingWindowPrefix(preceding, window[..^1]);
            foreach (int token in tokens)
            {
                window[^1] = token;
                LookupWindow(window, bytes.Slice(p, bytesPerToken));
                window[1..].CopyTo(window);
                p += bytesPerToken;
            }
        }
        else
            foreach (int token in tokens)
            {
                LookupInternal(token, bytes.Slice(p, bytesPerToken), []);
                p += bytesPerToken;
            }
        // The rest of the tensor's tokens get the default embedding.
        var fill = System.Runtime.InteropServices.MemoryMarshal.AsBytes(_defaultEmbedding.AsSpan());
        for (long i = byteOffset / bytesPerToken + tokens.Length; i < dims[1]; i++)
        {
            fill.CopyTo(bytes.Slice(p, bytesPerToken));
            p += bytesPerToken;
        }
    }

    public void Dispose() => _compiled.Dispose();
}
