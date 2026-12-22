// Port of support/preprocessor/by_pass_audio_preprocessor_test.cc and support/preprocessor/audio_preprocessor_test.cc.
//
// Port note: audio_preprocessor_test.cc uses a gMock MockAudioPreprocessor; the port uses a hand-written fake that
// records its argument and returns the configured result.
using LiteRT.LM.Components.Preprocessor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class ByPassAudioPreprocessorTests
{
    private static TensorBuffer CopyToTensorBuffer(float[] data, int[] dims)
    {
        var tensor = TensorBuffer.CreateManaged(new RankedTensorType(ElementType.Float32, new Layout(dims)));
        tensor.Write<float>(data);
        return tensor;
    }

    [Fact]
    public void PreprocessWithTensorBuffer()
    {
        var preprocessor = new ByPassAudioPreprocessor();
        float[] inputData = Enumerable.Repeat(0.5f, 1 * 10 * 128).ToArray();
        var testInputAudio = new InputAudio(CopyToTensorBuffer(inputData, [1, 10, 128]));

        InputAudio result = preprocessor.Preprocess(testInputAudio);
        TensorBuffer resultTensorBuffer = result.GetPreprocessedAudioTensor();
        // Verify the dimensions and content of the returned TensorBuffer match the input.
        Assert.Equal([1, 10, 128], resultTensorBuffer.TensorType.Layout.Dimensions);
        Assert.Equal(inputData, resultTensorBuffer.ToArray<float>());
        // Verify that the returned TensorBuffer is pointing to the same data as the input.
        Assert.Same(testInputAudio.GetPreprocessedAudioTensor(), resultTensorBuffer);
    }

    [Fact]
    public void PreprocessWithRawBytesFailed()
    {
        var preprocessor = new ByPassAudioPreprocessor();
        var testInputAudio = new InputAudio("\x01\x02\x03\x04");
        var e = Assert.ThrowsAny<LiteRtLmException>(() => preprocessor.Preprocess(testInputAudio));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Contains("Input audio is not preprocessed.", e.Message);
    }

    /// <summary>MockAudioPreprocessor.</summary>
    private sealed class FakeAudioPreprocessor(InputAudio result) : AudioPreprocessor
    {
        public InputAudio? LastInput { get; private set; }
        public int PreprocessCalls { get; private set; }

        public override InputAudio Preprocess(InputAudio inputAudio)
        {
            LastInput = inputAudio;
            PreprocessCalls++;
            return result;
        }

        public override void Reset()
        {
        }
    }

    [Fact]
    public void AudioPreprocessorTest_Preprocess()
    {
        // A dummy input; the content doesn't matter for the mock.
        var testInputAudio = new InputAudio(CopyToTensorBuffer(new float[1 * 10 * 128], [1, 10, 128]));
        // A {1, 100, 128} tensor (100 time frames, 128 mel bins) returned inside the InputAudio.
        float[] dummyData = Enumerable.Repeat(0.1f, 1 * 100 * 128).ToArray();
        var expectedOutputAudio = new InputAudio(CopyToTensorBuffer(dummyData, [1, 100, 128]));
        var mockPreprocessor = new FakeAudioPreprocessor(expectedOutputAudio);

        InputAudio result = mockPreprocessor.Preprocess(testInputAudio);
        Assert.Equal(1, mockPreprocessor.PreprocessCalls);
        Assert.Same(testInputAudio, mockPreprocessor.LastInput); // Matches testing::Ref(test_input_audio).
        TensorBuffer resultTensorBuffer = result.GetPreprocessedAudioTensor();
        Assert.Equal([1, 100, 128], resultTensorBuffer.TensorType.Layout.Dimensions);
        Assert.Equal(dummyData, resultTensorBuffer.ToArray<float>());
    }

    [Fact]
    public void AudioPreprocessorTest_PreprocessDryRunFallsBackToPreprocess()
    {
        // GetPreprocessedAudioDimensions() is not implemented by the fake, so PreprocessDryRun() calls Preprocess().
        var expected = new InputAudio(CopyToTensorBuffer(new float[4], [1, 2, 2]));
        var fake = new FakeAudioPreprocessor(expected);
        Assert.Same(expected, fake.PreprocessDryRun(new InputAudio([0.5f])));
        Assert.Equal(1, fake.PreprocessCalls);
    }
}
