// Port of runtime/core/session_utils_test.cc: MaybeGetBosString, StringToProcessedInputText, ApplyPromptTemplates,
// PreprocessContents and CalculateInputDataTokens (SessionUtils). The test's MockEngine is the internal
// CalculateInputDataTokens overload over the engine's getters, with call counters for its EXPECT_CALLs.
using System.Runtime.InteropServices;
using LiteRT;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor.Audio;
using LiteRT.LM.Executor.Vision;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public class SessionUtilsTests
{
    private static readonly Lazy<SessionAdvancedTests.ExtendedTokenizer> SharedTokenizer = new(() =>
    {
        var tokenizer = SessionAdvancedTests.ExtendedTokenizer.CreateFromFile(Path.Combine(TasksTests.TestdataDir, "sentencepiece.model"));
        tokenizer.SetExtendedToken(256000, " Букмекерлер");
        return tokenizer;
    });

    private readonly Tokenizer.Tokenizer _tokenizer = SharedTokenizer.Value;

    /// <summary>Port of the test's <c>MockEngine</c>: the getters CalculateInputDataTokens uses, with what they return
    /// (a null tokenizer or property fails the test like an unexpected call) and how often they were called.</summary>
    private sealed class MockEngine
    {
        public Tokenizer.Tokenizer? Tokenizer;
        public Func<VisionExecutorProperties>? VisionExecutorProperties;
        public Func<AudioExecutorProperties>? AudioExecutorProperties;
        public int GetVisionExecutorPropertiesCalls, GetAudioExecutorPropertiesCalls;

        public int CalculateInputDataTokens(IReadOnlyList<InputData> contents) => SessionUtils.CalculateInputDataTokens(contents,
            () => Tokenizer ?? throw new Xunit.Sdk.XunitException("Unexpected call to GetTokenizer()."),
            () =>
            {
                GetVisionExecutorPropertiesCalls++;
                return (VisionExecutorProperties ?? throw new Xunit.Sdk.XunitException("Unexpected call to GetVisionExecutorProperties()."))();
            },
            () =>
            {
                GetAudioExecutorPropertiesCalls++;
                return (AudioExecutorProperties ?? throw new Xunit.Sdk.XunitException("Unexpected call to GetAudioExecutorProperties()."))();
            });
    }

    private static TensorBuffer CopyToTensorBuffer<T>(T[] data, int[] dims) where T : unmanaged
    {
        var type = typeof(T) == typeof(float) ? ElementType.Float32 : ElementType.Int32;
        var b = TensorBuffer.CreateManaged(new RankedTensorType(type, new Layout(dims)), data.Length * Marshal.SizeOf<T>());
        data.AsSpan().CopyTo(b.AsSpan<T>());
        return b;
    }

    private static SessionConfig ConfigWithStartToken()
    {
        var sessionConfig = SessionConfig.CreateDefault();
        // Corresponds to "</s>".
        sessionConfig.StartTokenId = 2;
        return sessionConfig;
    }

    private static SessionConfig ConfigWithTemplates()
    {
        var sessionConfig = ConfigWithStartToken();
        sessionConfig.PromptTemplates = new PromptTemplates
        {
            User = new PromptAffixes { Prefix = "<test>User\n", Suffix = "<end>\n" },
            Model = new PromptAffixes { Prefix = "<test>Model\n" },
        };
        return sessionConfig;
    }

    private static string RawText(InputData data) => Assert.IsType<InputText>(data).GetRawTextString();

    private static int[] TokenIds(InputData data)
    {
        var text = Assert.IsType<InputText>(data);
        Assert.True(text.IsTensorBuffer);
        return text.GetPreprocessedTextTensor();
    }

    private static List<InputData> Inputs(params InputData[] inputs) => [.. inputs];

    [Fact]
    public void MaybeGetBosString()
    {
        Assert.Equal("</s>", SessionUtils.MaybeGetBosString(ConfigWithStartToken(), _tokenizer));
    }

    [Fact]
    public void StringToProcessedInputText()
    {
        var inputText = SessionUtils.StringToProcessedInputText("</s>Hello World!", ConfigWithStartToken(), _tokenizer, benchmarkInfo: null);
        Assert.Equal([2, 90, 547, 58, 735, 210, 466, 2294], TokenIds(inputText));
    }

    [Fact]
    public void ApplyPromptTemplatesFails()
    {
        var e = Assert.Throws<LiteRtLmException>(() => SessionUtils.ApplyPromptTemplates(Inputs(new InputText("</s>Hello World!")),
            SessionUtils.ContentType.First, ConfigWithStartToken(), _tokenizer, isFirstTurn: true));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("Input contains bos control token. Control token should not be included in the input.", e.Message);
    }

    [Fact]
    public void ApplyPromptTemplatesCanHandleEmptyContent()
    {
        var sessionConfig = ConfigWithStartToken();
        var templatedSingle = SessionUtils.ApplyPromptTemplates([], SessionUtils.ContentType.First, sessionConfig, _tokenizer, isFirstTurn: true);
        Assert.Equal("</s>", RawText(Assert.Single(templatedSingle)));
        foreach (var contentType in new[] { SessionUtils.ContentType.First, SessionUtils.ContentType.Last, SessionUtils.ContentType.Middle })
            Assert.Empty(SessionUtils.ApplyPromptTemplates([], contentType, sessionConfig, _tokenizer, isFirstTurn: false));
    }

    [Fact]
    public void ApplyPromptTemplatesWithSingleTextChunk()
    {
        var sessionConfig = ConfigWithTemplates();
        var templated = SessionUtils.ApplyPromptTemplates(Inputs(new InputText("Hello ")), SessionUtils.ContentType.First, sessionConfig, _tokenizer,
            isFirstTurn: true);
        Assert.Equal(2, templated.Count);
        Assert.Equal("</s>", RawText(templated[0]));
        Assert.Equal("<test>User\nHello ", RawText(templated[1]));

        templated = SessionUtils.ApplyPromptTemplates(Inputs(new InputText("world!")), SessionUtils.ContentType.Middle, sessionConfig, _tokenizer,
            isFirstTurn: false);
        Assert.Equal("world!", RawText(Assert.Single(templated)));

        templated = SessionUtils.ApplyPromptTemplates(Inputs(new InputText("")), SessionUtils.ContentType.Last, sessionConfig, _tokenizer,
            isFirstTurn: false);
        Assert.Equal("<end>\n<test>Model\n", RawText(Assert.Single(templated)));
    }

    [Fact]
    public void ApplyPromptTemplatesDisabled()
    {
        var sessionConfig = ConfigWithTemplates();
        sessionConfig.ApplyPromptTemplateInSession = false;
        // Single text chunk (is_first_chunk = true, is_last_chunk = true).
        var templated = SessionUtils.ApplyPromptTemplates(Inputs(new InputText("Hello World!")), SessionUtils.ContentType.NA, sessionConfig, _tokenizer,
            isFirstTurn: true);
        Assert.Equal(2, templated.Count);
        Assert.Equal("</s>", RawText(templated[0]));
        Assert.Equal("Hello World!", RawText(templated[1]));
    }

    [Fact]
    public void ApplyPromptTemplatesWithTwoTextChunks()
    {
        var templated = SessionUtils.ApplyPromptTemplates(Inputs(new InputText("First"), new InputText("Second")), SessionUtils.ContentType.First,
            ConfigWithTemplates(), _tokenizer, isFirstTurn: true);
        Assert.Equal(3, templated.Count);
        Assert.Equal("</s>", RawText(templated[0]));
        Assert.Equal("<test>User\nFirst", RawText(templated[1]));
        Assert.Equal("Second", RawText(templated[2]));
    }

    [Fact]
    public void ApplyPromptTemplatesDisabledWithTwoTextChunks()
    {
        var sessionConfig = ConfigWithTemplates();
        sessionConfig.ApplyPromptTemplateInSession = false;
        // Two text chunks (first: is_first = true, is_last = false; second: is_first = false, is_last = true).
        var templated = SessionUtils.ApplyPromptTemplates(Inputs(new InputText("First"), new InputText("Second")), SessionUtils.ContentType.NA,
            sessionConfig, _tokenizer, isFirstTurn: true);
        Assert.Equal(3, templated.Count);
        Assert.Equal("</s>", RawText(templated[0]));
        Assert.Equal("First", RawText(templated[1]));
        Assert.Equal("Second", RawText(templated[2]));
    }

    [Fact]
    public void ApplyPromptTemplatesWithThreeTextChunks()
    {
        // Three text chunks (middle chunk: is_first = false, is_last = false).
        var templated = SessionUtils.ApplyPromptTemplates(Inputs(new InputText("First"), new InputText("Middle"), new InputText("Last")),
            SessionUtils.ContentType.First, ConfigWithTemplates(), _tokenizer, isFirstTurn: true);
        Assert.Equal(4, templated.Count);
        Assert.Equal("</s>", RawText(templated[0]));
        Assert.Equal("<test>User\nFirst", RawText(templated[1]));
        Assert.Equal("Middle", RawText(templated[2]));
        Assert.Equal("Last", RawText(templated[3]));
    }

    [Fact]
    public void ApplyPromptTemplatesWithMixedChunksTextAndImage()
    {
        // Mixed chunks - text and image. Non-text inputs are passed through.
        var templated = SessionUtils.ApplyPromptTemplates(
            Inputs(new InputText("Text1"), new InputImage("123"u8.ToArray()), new InputText("Text2")), SessionUtils.ContentType.First,
            ConfigWithTemplates(), _tokenizer, isFirstTurn: true);
        Assert.Equal(4, templated.Count);
        Assert.Equal("</s>", RawText(templated[0]));
        Assert.Equal("<test>User\nText1", RawText(templated[1]));
        Assert.IsType<InputImage>(templated[2]);
        Assert.Equal("Text2", RawText(templated[3]));
    }

    [Fact]
    public void ApplyPromptTemplatesWithSubsequentTurn()
    {
        var sessionConfig = ConfigWithTemplates();
        var templatedFirstTurn = SessionUtils.ApplyPromptTemplates(Inputs(new InputText("Another turn")), SessionUtils.ContentType.First,
            sessionConfig, _tokenizer, isFirstTurn: true);
        Assert.Equal(2, templatedFirstTurn.Count);
        Assert.Equal("</s>", RawText(templatedFirstTurn[0]));
        Assert.Equal("<test>User\nAnother turn", RawText(templatedFirstTurn[1]));

        var templatedAgain = SessionUtils.ApplyPromptTemplates(Inputs(new InputText("Another turn")), SessionUtils.ContentType.First, sessionConfig,
            _tokenizer, isFirstTurn: false);
        Assert.Equal("<test>User\nAnother turn", RawText(Assert.Single(templatedAgain)));
    }

    [Fact]
    public void ApplyPromptTemplatesWithSingleImageInput()
    {
        // Single image input. The image is both the first and the last chunk: the templates are added as text chunks
        // around it.
        var templated = SessionUtils.ApplyPromptTemplates(Inputs(new InputImage("456"u8.ToArray())), SessionUtils.ContentType.First,
            ConfigWithTemplates(), _tokenizer, isFirstTurn: true);
        Assert.Equal(3, templated.Count);
        Assert.Equal("</s>", RawText(templated[0]));
        Assert.Equal("<test>User\n", RawText(templated[1]));
        Assert.IsType<InputImage>(templated[2]);
    }

    [Fact]
    public void ApplyPromptTemplatesChecksTheContentType()
    {
        // Port addition: upstream's RET_CHECKs on the content type.
        var sessionConfig = ConfigWithTemplates();
        var e = Assert.Throws<LiteRtLmException>(() =>
            SessionUtils.ApplyPromptTemplates(Inputs(new InputText("Hi")), SessionUtils.ContentType.NA, sessionConfig, _tokenizer, isFirstTurn: false));
        Assert.Equal(StatusCode.Internal, e.Code);
        // The first turn starts with the first chunk.
        e = Assert.Throws<LiteRtLmException>(() =>
            SessionUtils.ApplyPromptTemplates(Inputs(new InputText("Hi")), SessionUtils.ContentType.Middle, sessionConfig, _tokenizer, isFirstTurn: true));
        Assert.Equal(StatusCode.Internal, e.Code);
        // Without templates in the session, the content type must be NA.
        sessionConfig.ApplyPromptTemplateInSession = false;
        e = Assert.Throws<LiteRtLmException>(() =>
            SessionUtils.ApplyPromptTemplates(Inputs(new InputText("Hi")), SessionUtils.ContentType.First, sessionConfig, _tokenizer, isFirstTurn: true));
        Assert.Equal(StatusCode.Internal, e.Code);
    }

    [Fact]
    public void PreprocessContents()
    {
        var preprocessedContents = SessionUtils.PreprocessContents(Inputs(new InputText("</s>Hello World!")), ConfigWithStartToken(), _tokenizer,
            benchmarkInfo: null);
        Assert.Equal([2, 90, 547, 58, 735, 210, 466, 2294], TokenIds(Assert.Single(preprocessedContents)));
    }

    [Fact]
    public void PreprocessContentsMultimodal()
    {
        var tensorMap = new Dictionary<string, TensorBuffer> { ["key1"] = CopyToTensorBuffer([0.7f, 0.8f], [1, 2]) };
        var contents = Inputs(
            new InputText("</s>Hello World!"),
            new InputImage(CopyToTensorBuffer([0.1f, 0.2f, 0.3f], [1, 1, 1, 3])),
            new InputImageEnd(),
            new InputImage(tensorMap),
            new InputImageEnd(),
            new InputAudio(CopyToTensorBuffer([0.4f, 0.5f, 0.6f], [1, 3, 1])),
            new InputAudioEnd());
        var preprocessedContents = SessionUtils.PreprocessContents(contents, ConfigWithStartToken(), _tokenizer, benchmarkInfo: null);
        Assert.Equal(7, preprocessedContents.Count);
        Assert.Equal([2, 90, 547, 58, 735, 210, 466, 2294], TokenIds(preprocessedContents[0]));

        var imageData = Assert.IsType<InputImage>(preprocessedContents[1]);
        Assert.True(imageData.IsTensorBuffer);
        Assert.Equal([0.1f, 0.2f, 0.3f], imageData.Tensor!.AsSpan<float>().ToArray());

        Assert.IsType<InputImageEnd>(preprocessedContents[2]);

        var imageMapData = Assert.IsType<InputImage>(preprocessedContents[3]);
        Assert.True(imageMapData.IsTensorBufferMap);
        Assert.True(imageMapData.TensorMap!.ContainsKey("key1"));
        Assert.Equal([0.7f, 0.8f], imageMapData.TensorMap["key1"].AsSpan<float>().ToArray());

        Assert.IsType<InputImageEnd>(preprocessedContents[4]);

        var audioData = Assert.IsType<InputAudio>(preprocessedContents[5]);
        Assert.True(audioData.IsTensorBuffer);
        Assert.Equal([0.4f, 0.5f, 0.6f], audioData.GetPreprocessedAudioTensor().AsSpan<float>().ToArray());

        Assert.IsType<InputAudioEnd>(preprocessedContents[6]);
    }

    [Fact]
    public void PreprocessContentsWithEmptyInputText()
    {
        Assert.Empty(SessionUtils.PreprocessContents(Inputs(new InputText("")), SessionConfig.CreateDefault(), _tokenizer, benchmarkInfo: null));
    }

    [Fact]
    public void PreprocessContentsMultimodalWithBenchmark()
    {
        var contents = Inputs(
            new InputText("</s>Hello"),
            new InputImage(CopyToTensorBuffer([0.1f, 0.2f, 0.3f], [1, 1, 1, 3])),
            new InputImageEnd(),
            new InputText("World!"));
        var benchmarkInfo = new BenchmarkInfo(new BenchmarkParams { NumPrefillTokens = 10 });
        var preprocessedContents = SessionUtils.PreprocessContents(contents, ConfigWithStartToken(), _tokenizer, benchmarkInfo);
        Assert.Equal(4, preprocessedContents.Count);
        // The first InputText chunk ("</s>Hello") is not resized to num_prefill_tokens.
        Assert.Equal([2, 90, 547, 58], TokenIds(preprocessedContents[0]));
        // The last InputText chunk ("World!") is resized to num_prefill_tokens (10).
        Assert.Equal(10, TokenIds(preprocessedContents[3]).Length);
    }

    [Fact]
    public void CalculateInputDataTokensWithRawTextString()
    {
        var mockEngine = new MockEngine { Tokenizer = _tokenizer };
        int tokens = mockEngine.CalculateInputDataTokens(Inputs(new InputText("Hello World!")));
        Assert.Equal(_tokenizer.TextToTokenIds("Hello World!").Length, tokens);
    }

    [Fact]
    public void CalculateInputDataTokensWithPreprocessedTextTensor()
    {
        var mockEngine = new MockEngine();
        Assert.Equal(4, mockEngine.CalculateInputDataTokens(Inputs(new InputText([10, 20, 30, 40]))));
    }

    [Fact]
    public void CalculateInputDataTokensWithVisionNonViT()
    {
        var mockEngine = new MockEngine { VisionExecutorProperties = () => new VisionExecutorProperties(NumTokensPerImage: 256, PatchNumShrinkFactor: null) };
        int tokens = mockEngine.CalculateInputDataTokens(Inputs(new InputImage(CopyToTensorBuffer([0.1f, 0.2f], [1, 2])), new InputImageEnd()));
        // 256 tokens per image + 1 for InputImageEnd = 257.
        Assert.Equal(257, tokens);
        Assert.Equal(1, mockEngine.GetVisionExecutorPropertiesCalls);
    }

    [Fact]
    public void CalculateInputDataTokensWithVisionViT()
    {
        var mockEngine = new MockEngine { VisionExecutorProperties = () => new VisionExecutorProperties(NumTokensPerImage: 256, PatchNumShrinkFactor: 9) };
        // 2520 patches / shrink 9 = 280 tokens.
        var tensorMap = new Dictionary<string, TensorBuffer> { ["positions_xy"] = CopyToTensorBuffer(new int[2520 * 2], [1, 2520, 2]) };
        int tokens = mockEngine.CalculateInputDataTokens(Inputs(new InputImage(tensorMap), new InputImageEnd()));
        // 280 tokens for the image patches + 1 for InputImageEnd = 281.
        Assert.Equal(281, tokens);
        Assert.Equal(1, mockEngine.GetVisionExecutorPropertiesCalls);
    }

    [Fact]
    public void CalculateInputDataTokensWithStaticAudio()
    {
        var mockEngine = new MockEngine
        {
            AudioExecutorProperties = () => new AudioExecutorProperties(IsStreamingModel: false, StreamingChunkSize: 0, StreamingChunkOverlapSize: 0,
                AudioShrinkFactor: 16),
        };
        // seq_len = 512, shrink = 16 => (512 + 16 - 1) / 16 = 32 tokens.
        int tokens = mockEngine.CalculateInputDataTokens(Inputs(new InputAudio(CopyToTensorBuffer(new float[512], [1, 512, 1])), new InputAudioEnd()));
        // 32 audio tokens + 1 for InputAudioEnd = 33.
        Assert.Equal(33, tokens);
        Assert.Equal(1, mockEngine.GetAudioExecutorPropertiesCalls);
    }

    /// <summary>The streaming audio cases: the tokens of <paramref name="sequenceLength"/> frames without and with an
    /// InputAudioEnd after them.</summary>
    private static void AssertStreamingAudioTokens(AudioExecutorProperties audioProps, int sequenceLength, int expectedTokens, int expectedFlushedTokens)
    {
        var mockEngine = new MockEngine { AudioExecutorProperties = () => audioProps };
        var contents = Inputs(new InputAudio(CopyToTensorBuffer(new float[sequenceLength], [1, sequenceLength, 1])));
        Assert.Equal(expectedTokens, mockEngine.CalculateInputDataTokens(contents));
        contents.Add(new InputAudioEnd());
        Assert.Equal(expectedFlushedTokens, mockEngine.CalculateInputDataTokens(contents));
    }

    [Fact]
    public void CalculateInputDataTokensWithStreamingAudioTinyGemma()
    {
        // tiny_gemma_audio_19m_40m_streaming_cpu: overlap = 3, chunk = 51, shrink = 16; stride = 48, chunk_output_tokens = 3.
        var audioProps = new AudioExecutorProperties(IsStreamingModel: true, StreamingChunkSize: 51, StreamingChunkOverlapSize: 3, AudioShrinkFactor: 16);
        // Case 1: seq_len = 30 (< window_size = 51): no full chunk => 0 tokens; flushed: ceil(30 / 16) = 2 + 1 End = 3.
        AssertStreamingAudioTokens(audioProps, 30, 0, 3);
        // Case 2: seq_len = 51 (1 full chunk): 3 tokens; flushed: 3 + 1 End = 4.
        AssertStreamingAudioTokens(audioProps, 51, 3, 4);
        // Case 3: seq_len = 99 (2 full chunks: 51 + 48): 6 tokens; flushed: 6 + 1 End = 7.
        AssertStreamingAudioTokens(audioProps, 99, 6, 7);
        // Case 4: seq_len = 100 (2 full chunks + 1 trailing frame, last_chunk_len = 4): 6 tokens; flushed:
        // 2 * 3 + ceil(4 / 16) = 7 + 1 End = 8.
        AssertStreamingAudioTokens(audioProps, 100, 6, 8);
    }

    [Fact]
    public void CalculateInputDataTokensWithStreamingAudioGemma4()
    {
        // Gemma4 streaming audio: overlap = 3, chunk = 51, shrink = 4; stride = 48, chunk_output_tokens = 12.
        var audioProps = new AudioExecutorProperties(IsStreamingModel: true, StreamingChunkSize: 51, StreamingChunkOverlapSize: 3, AudioShrinkFactor: 4);
        // Case 1: seq_len = 30: 0 tokens; flushed: ceil(30 / 4) = 8 + 1 End = 9.
        AssertStreamingAudioTokens(audioProps, 30, 0, 9);
        // Case 2: seq_len = 51: 12 tokens; flushed: 12 + 1 End = 13.
        AssertStreamingAudioTokens(audioProps, 51, 12, 13);
        // Case 3: seq_len = 99: 24 tokens; flushed: 24 + 1 End = 25.
        AssertStreamingAudioTokens(audioProps, 99, 24, 25);
        // Case 4: seq_len = 100: 24 tokens; flushed: 2 * 12 + ceil(4 / 4) = 25 + 1 End = 26.
        AssertStreamingAudioTokens(audioProps, 100, 24, 26);
    }

    [Fact]
    public void CalculateInputDataTokensErrorHandling()
    {
        // Text only never calls GetVisionExecutorProperties or GetAudioExecutorProperties.
        var mockEngine = new MockEngine { Tokenizer = _tokenizer };
        mockEngine.CalculateInputDataTokens(Inputs(new InputText("Hello")));
        Assert.Equal(0, mockEngine.GetVisionExecutorPropertiesCalls);
        Assert.Equal(0, mockEngine.GetAudioExecutorPropertiesCalls);

        // An image when GetVisionExecutorProperties fails.
        var errorEngine = new MockEngine
        {
            VisionExecutorProperties = () => throw LiteRtLmException.Internal("Vision not supported"),
            AudioExecutorProperties = () => throw LiteRtLmException.Internal("Audio not supported"),
        };
        var e = Assert.Throws<LiteRtLmException>(() => errorEngine.CalculateInputDataTokens(Inputs(new InputImage(CopyToTensorBuffer([0.1f], [1, 1])))));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Equal("Vision not supported", e.Message);
        Assert.Equal(1, errorEngine.GetVisionExecutorPropertiesCalls);

        // Audio when GetAudioExecutorProperties fails.
        e = Assert.Throws<LiteRtLmException>(() => errorEngine.CalculateInputDataTokens(Inputs(new InputAudio(CopyToTensorBuffer([0.1f], [1, 1, 1])))));
        Assert.Equal(StatusCode.Internal, e.Code);
        Assert.Equal("Audio not supported", e.Message);
        Assert.Equal(1, errorEngine.GetAudioExecutorPropertiesCalls);
    }
}
