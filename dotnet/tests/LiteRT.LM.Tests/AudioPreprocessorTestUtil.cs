// Shared helpers of the ported audio preprocessor tests (support/preprocessor/audio_preprocessor_{miniaudio,pffft}_test.cc):
// test data paths, GetDataAsVector, and FrontendModelWrapper, which runs the TFLite frontend models (the ground truth of
// upstream's preprocessing tests) with the C# LiteRT CompiledModel on CPU.
using LiteRT.LM.Components.Preprocessor;

namespace LiteRT.LM.Tests;

internal static class AudioTestData
{
    public static string Preprocessor(string name) => Path.Combine(TestData.Root, "support", "preprocessor", "testdata", name);

    public static string FrontendModelPath => Preprocessor("frontend.tflite");
    public static string SlV1FrontendModelPath => Preprocessor("frontend_sl_v1.tflite");

    /// <summary>GetDecodedAudioData: decoded_audio_samples.bin (raw float32 samples).</summary>
    public static float[] GetDecodedAudioData()
    {
        byte[] bytes = File.ReadAllBytes(Preprocessor("decoded_audio_samples.bin"));
        var data = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, data, 0, data.Length * sizeof(float));
        return data;
    }

    /// <summary>GetRawAudioData: audio_sample.wav.</summary>
    public static byte[] GetRawAudioData() => File.ReadAllBytes(Preprocessor("audio_sample.wav"));

    public static float[] GetDataAsVector(TensorBuffer tensor) => tensor.ToArray<float>();

    public static int[] Dims(InputAudio audio) => audio.GetPreprocessedAudioTensor().TensorType.Layout.Dimensions;
}

/// <summary>FrontendModelWrapper: runs the weightless USM / SL v1 frontend models (inputs: mask, audio; outputs: mask,
/// mel spectrogram).</summary>
/// <remarks>Port note: upstream indexes the buffers positionally (input 0 = mask, output 0 = mask) in the order its
/// CompiledModel lists them; the C# CompiledModel lists the signature's tensors in flatbuffer order (audio first), so the
/// wrapper addresses them by their signature names instead.</remarks>
internal sealed class FrontendModelWrapper : IDisposable
{
    public const int UsmInputTensorLength = 523426;
    public const int SlV1InputTensorLength = 131200;

    private readonly int _inputTensorLength;
    private readonly LiteRT.Environment _env;
    private readonly Model _model;
    private readonly CompiledModel _compiledModel;
    private readonly TensorBuffer[] _inputBuffers;
    private readonly TensorBuffer[] _outputBuffers;
    private readonly TensorBuffer[] _inputOrder;
    private readonly TensorBuffer[] _outputOrder;

    private FrontendModelWrapper(string modelPath, int inputTensorLength)
    {
        _inputTensorLength = inputTensorLength;
        _env = LiteRT.Environment.Create();
        _model = Model.CreateFromFile(modelPath);
        var options = Options.Create();
        options.HardwareAccelerators = HardwareAccelerator.Cpu;
        _compiledModel = CompiledModel.Create(_env, _model, options);
        if (_model.Signatures.Count != 1) throw LiteRtLmException.InvalidArgument("Model must have exactly one signature.");
        var signature = _model.GetSignature(0);
        _inputBuffers = [.. new[] { "audio_mask", "audio" }.Select(n => _compiledModel.CreateInputBuffer(signature.Key, n))];
        _outputBuffers = [.. new[] { "audio_mel_mask", "audio_mel" }.Select(n => _compiledModel.CreateOutputBuffer(signature.Key, n))];
        _inputOrder = [.. signature.InputNames.Select(n => n == "audio_mask" ? _inputBuffers[0] : _inputBuffers[1])];
        _outputOrder = [.. signature.OutputNames.Select(n => n == "audio_mel_mask" ? _outputBuffers[0] : _outputBuffers[1])];
        if (_outputBuffers.Length == 0) throw LiteRtLmException.InvalidArgument("Model must have at least one output.");
    }

    public static FrontendModelWrapper Create(string modelPath, int inputTensorLength) => new(modelPath, inputTensorLength);

    public void Run(float[] audioData, out float[] outputSpectrogram, out byte[] outputMask)
    {
        _inputBuffers[0].AsBytes().Clear();
        _inputBuffers[1].AsBytes().Clear();
        var mask = new bool[_inputTensorLength];
        for (int i = 0; i < _inputTensorLength; ++i) mask[i] = i < audioData.Length;
        _inputBuffers[0].Write<bool>(mask);
        _inputBuffers[1].Write<float>(audioData);
        _compiledModel.Run(_inputOrder, _outputOrder);
        outputMask = _outputBuffers[0].ToArray<byte>();
        outputSpectrogram = _outputBuffers[1].ToArray<float>();
    }

    /// <summary>Runs the model and returns the mel spectrogram truncated to the masked frames, minus dropLastFrames.</summary>
    public float[] RunAndTruncate(float[] audioData, int numMelBins, int dropLastFrames = 0)
    {
        Run(audioData, out float[] spectrogram, out byte[] mask);
        int trueCount = mask.Count(m => m == 1) - dropLastFrames;
        return spectrogram[..(trueCount * numMelBins)];
    }

    public void Dispose()
    {
        foreach (var b in _inputBuffers) b.Dispose();
        foreach (var b in _outputBuffers) b.Dispose();
        _compiledModel.Dispose();
        _model.Dispose();
        _env.Dispose();
    }
}
