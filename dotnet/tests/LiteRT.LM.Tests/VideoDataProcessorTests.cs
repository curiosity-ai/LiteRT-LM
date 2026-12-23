// Ported from runtime/conversation/model_data_processor/qwen4_data_processor_test.cc (the video and temporal-frame
// tests) and multimodal_processor_helper_test.cc (LoadVideoFrames, PreprocessVideoFrames, CreateTemporalPairImage,
// AddRepeatedTemporalFrame).
//
// Port note: System.Text.Json has no binary values, so the binary `pixels` cases (json::binary) are left out; a base64
// string is the only form of raw pixels (VideoFrame / LoadVideoFrames in MultimodalProcessorHelper.cs).
using System.Text.Json.Nodes;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class VideoDataProcessorTests
{
    private static string ImageTestdata(string name) => Path.Combine(TestData.Root, "support", "preprocessor", "testdata", name);

    private const string VideoPrompt = "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>What happens?<|im_end|>\n<|im_start|>assistant\n";

    private static Qwen4DataProcessorConfig CreateVideoQwen4Config() => new() { MaxNumPatches = 256, TemporalPatchSize = 2 };

    private static JsonArray CreateVideoMessages(JsonObject videoItem) =>
        new(new JsonObject
        {
            ["role"] = "user",
            ["content"] = new JsonArray(videoItem, new JsonObject { ["type"] = "text", ["text"] = "What happens?" }),
        });

    /// <summary>A base64 RGB888 frame of width x height filled with value.</summary>
    private static string CreateRawFrameBase64(int width, int height, byte value) =>
        Convert.ToBase64String(Enumerable.Repeat(value, width * height * 3).ToArray());

    private static JsonObject RawFrameItem(string pixels, int width, int height) => new() { ["pixels"] = pixels, ["width"] = width, ["height"] = height };

    private static JsonObject PathFrame(string path, double? timestamp = null)
    {
        var o = new JsonObject { ["path"] = path };
        if (timestamp is double t) o["timestamp"] = t;
        return o;
    }

    private static int[] GetImageTensorDimensions(InputImage image, string name) =>
        image.TensorMap!.TryGetValue(name, out var t) ? t.TensorType.Layout.Dimensions.ToArray() : [];

    private static string GetText(InputData input) => Assert.IsType<InputText>(input).GetRawTextString();

    private static JsonObject Video(params JsonObject[] frames) => new() { ["type"] = "video", ["frames"] = new JsonArray([.. frames]) };

    // ---- qwen4_data_processor_test.cc ----

    [Fact]
    public void VideoExpandsToTimestampedFramePairs()
    {
        string imagePath = ImageTestdata("apple.bmp");
        var processor = Qwen4DataProcessor.Create(CreateVideoQwen4Config());
        // Three frames are padded to four and grouped into two pairs at mean timestamps 0.25 -> "0.2" and 1.0.
        var messages = CreateVideoMessages(Video(PathFrame(imagePath, 0.0), PathFrame(imagePath, 0.5), PathFrame(imagePath, 1.0)));
        var inputs = processor.ToInputDataVector(VideoPrompt, messages, new DataProcessorArguments());
        Assert.Equal(8, inputs.Count);
        Assert.Equal("<|im_start|>user\n", GetText(inputs[0]));
        Assert.Equal("<0.2 seconds><|vision_start|>", GetText(inputs[1]));
        Assert.Equal("<|vision_end|>", GetText(inputs[3]));
        Assert.Equal("<1.0 seconds><|vision_start|>", GetText(inputs[4]));
        Assert.Equal("<|vision_end|>", GetText(inputs[6]));
        Assert.Equal("What happens?<|im_end|>\n<|im_start|>assistant\n", GetText(inputs[7]));
        foreach (int index in (int[])[2, 5])
        {
            var pair = Assert.IsType<InputImage>(inputs[index]);
            var imagesDims = GetImageTensorDimensions(pair, "images");
            Assert.Equal(3, imagesDims.Length);
            Assert.Equal(32 * 32 * 3, imagesDims[2]);
            Assert.Equal(imagesDims, GetImageTensorDimensions(pair, "images_t1"));
            Assert.Equal([1, imagesDims[1], 2], GetImageTensorDimensions(pair, "positions_xy"));
        }
    }

    [Fact]
    public void VideoDryRunEmitsPatchPositionsPerPair()
    {
        string imagePath = ImageTestdata("apple.bmp");
        var processor = Qwen4DataProcessor.Create(CreateVideoQwen4Config());
        var realInputs = processor.ToInputDataVector(VideoPrompt,
            CreateVideoMessages(Video(PathFrame(imagePath), PathFrame(imagePath), PathFrame(imagePath))), new DataProcessorArguments());
        var realPositions = GetImageTensorDimensions((InputImage)realInputs[2], "positions_xy");

        // Encoded and raw frames: a dry run must not need the images tensors.
        string raw = CreateRawFrameBase64(64, 32, 1);
        foreach (var frame in new[] { PathFrame(imagePath), RawFrameItem(raw, 64, 32) })
        {
            var messages = CreateVideoMessages(Video((JsonObject)frame.DeepClone(), (JsonObject)frame.DeepClone(), (JsonObject)frame.DeepClone()));
            var inputs = processor.ToInputDataVector(VideoPrompt, messages, new DataProcessorArguments { DryRun = true });
            Assert.Equal(8, inputs.Count);
            foreach (int index in (int[])[2, 5])
                Assert.Equal(3, GetImageTensorDimensions(Assert.IsType<InputImage>(inputs[index]), "positions_xy").Length);
            if (frame.ContainsKey("path")) Assert.Equal(realPositions, GetImageTensorDimensions((InputImage)inputs[2], "positions_xy"));
        }
    }

    [Fact]
    public void VideoScalesPerFrameResolutionToVideoBudget()
    {
        var config = CreateVideoQwen4Config();
        config.MaxNumPatches = 256;
        config.VideoMaxNumPatches = 256;
        var processor = Qwen4DataProcessor.Create(config);
        // 16 frames -> 8 pairs; a 256-patch video budget gives each pair at most 32 patches (8 merged tokens).
        string raw = CreateRawFrameBase64(256, 256, 1);
        var frames = Enumerable.Range(0, 16).Select(_ => RawFrameItem(raw, 256, 256)).ToArray();
        var messages = CreateVideoMessages(Video(frames));
        var inputs = processor.ToInputDataVector(VideoPrompt, messages, new DataProcessorArguments());
        int totalTokens = 0, pairCount = 0;
        foreach (var input in inputs)
        {
            if (input is not InputImage image) continue;
            var dims = GetImageTensorDimensions(image, "positions_xy");
            Assert.Equal(3, dims.Length);
            Assert.True(dims[1] <= 8);
            totalTokens += dims[1];
            pairCount++;
        }
        Assert.Equal(8, pairCount);
        Assert.True(totalTokens <= 64);

        // visual_token_budget also caps the whole video.
        var budgeted = processor.ToInputDataVector(VideoPrompt, messages, new DataProcessorArguments { VisualTokenBudget = 32 });
        int budgetedTokens = 0;
        foreach (var input in budgeted)
        {
            if (input is not InputImage image) continue;
            var dims = GetImageTensorDimensions(image, "positions_xy");
            Assert.Equal(3, dims.Length);
            Assert.True(dims[1] <= 4);
            budgetedTokens += dims[1];
        }
        Assert.True(budgetedTokens <= 32);
    }

    [Fact]
    public void VideoFramesWithoutTimestampsUseFps()
    {
        var processor = Qwen4DataProcessor.Create(CreateVideoQwen4Config());
        string frame = CreateRawFrameBase64(64, 32, 100);
        var video = Video(RawFrameItem(frame, 64, 32), RawFrameItem(frame, 64, 32), RawFrameItem(frame, 64, 32), RawFrameItem(frame, 64, 32));
        video["fps"] = 4.0;
        var inputs = processor.ToInputDataVector(VideoPrompt, CreateVideoMessages(video), new DataProcessorArguments());
        // Frames at 0, 0.25, 0.5, 0.75 s -> pairs at 0.125 -> "0.1" and 0.625 -> "0.6" (round half to even).
        Assert.Equal(8, inputs.Count);
        Assert.Equal("<0.1 seconds><|vision_start|>", GetText(inputs[1]));
        Assert.Equal("<0.6 seconds><|vision_start|>", GetText(inputs[4]));
        var pair = (InputImage)inputs[2];
        var positionsDims = GetImageTensorDimensions(pair, "positions_xy");
        Assert.Equal(3, positionsDims.Length);
        Assert.True(positionsDims[1] > 0);
        Assert.Equal(GetImageTensorDimensions(pair, "images"), GetImageTensorDimensions(pair, "images_t1"));
    }

    [Fact]
    public void VideoRejectsFramesOfDifferentSizes()
    {
        var processor = Qwen4DataProcessor.Create(CreateVideoQwen4Config());
        var messages = CreateVideoMessages(Video(RawFrameItem(CreateRawFrameBase64(64, 32, 1), 64, 32), RawFrameItem(CreateRawFrameBase64(64, 64, 1), 64, 64)));
        Assert.Equal(StatusCode.InvalidArgument,
            Assert.ThrowsAny<LiteRtLmException>(() => processor.ToInputDataVector(VideoPrompt, messages, new DataProcessorArguments())).Code);
    }

    [Fact]
    public void VideoRejectsMalformedItems()
    {
        var processor = Qwen4DataProcessor.Create(CreateVideoQwen4Config());
        foreach (string json in new[]
                 {
                     """{"type": "video"}""",
                     """{"type": "video", "frames": []}""",
                     """{"type": "video", "fps": 0, "frames": [{"pixels": "AAAA", "width": 1, "height": 1}]}""",
                     """{"type": "video", "frames": [{"pixels": "AAAA"}]}""",
                 })
        {
            var messages = CreateVideoMessages((JsonObject)JsonNode.Parse(json)!);
            Assert.Equal(StatusCode.InvalidArgument,
                Assert.ThrowsAny<LiteRtLmException>(() => processor.ToInputDataVector(VideoPrompt, messages, new DataProcessorArguments())).Code);
        }
    }

    [Fact]
    public void VideoRequiresTemporalEncoderInputs()
    {
        var processor = Qwen4DataProcessor.Create();
        var messages = CreateVideoMessages(Video(RawFrameItem(CreateRawFrameBase64(32, 32, 1), 32, 32)));
        Assert.Equal(StatusCode.FailedPrecondition,
            Assert.ThrowsAny<LiteRtLmException>(() => processor.ToInputDataVector(VideoPrompt, messages, new DataProcessorArguments())).Code);
    }

    [Fact]
    public void VideoCountMustMatchPlaceholders()
    {
        var processor = Qwen4DataProcessor.Create(CreateVideoQwen4Config());
        var messages = CreateVideoMessages(Video(RawFrameItem(CreateRawFrameBase64(32, 32, 1), 32, 32)));
        var e = Assert.ThrowsAny<LiteRtLmException>(() =>
            processor.ToInputDataVector("<|im_start|>user\nWhat happens?<|im_end|>\n", messages, new DataProcessorArguments()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
        Assert.Equal("Provided more videos than expected in the prompt.", e.Message);
    }

    [Fact]
    public void StillImageRepeatsFrameForTemporalEncoder()
    {
        var messages = new JsonArray(new JsonObject
        {
            ["role"] = "user",
            ["content"] = new JsonArray(new JsonObject { ["type"] = "image", ["path"] = ImageTestdata("apple.bmp") },
                new JsonObject { ["type"] = "text", ["text"] = "What is it?" }),
        });
        const string prompt = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>What is it?<|im_end|>\n";

        // Single-frame encoder: no images_t1.
        var singleFrameInputs = Qwen4DataProcessor.Create().ToInputDataVector(prompt, messages, new DataProcessorArguments());
        Assert.Equal(3, singleFrameInputs.Count);
        Assert.Empty(GetImageTensorDimensions((InputImage)singleFrameInputs[1], "images_t1"));

        // Two-frame encoder: images_t1 repeats images.
        var temporalInputs = Qwen4DataProcessor.Create(CreateVideoQwen4Config()).ToInputDataVector(prompt, messages, new DataProcessorArguments());
        Assert.Equal(3, temporalInputs.Count);
        var map = ((InputImage)temporalInputs[1]).TensorMap!;
        Assert.True(map.ContainsKey("images_t1"));
        Assert.Equal(map["images"].AsSpan<float>().ToArray(), map["images_t1"].AsSpan<float>().ToArray());
    }

    [Fact]
    public void FormatFixed1RoundsTheExactValueHalfToEven()
    {
        Assert.Equal("0.1", Qwen4DataProcessor.FormatFixed1(0.125));
        Assert.Equal("0.6", Qwen4DataProcessor.FormatFixed1(0.625));
        Assert.Equal("0.2", Qwen4DataProcessor.FormatFixed1(0.25));
        Assert.Equal("0.3", Qwen4DataProcessor.FormatFixed1(0.35)); // 0.35 is 0.34999... in binary
        Assert.Equal("1.0", Qwen4DataProcessor.FormatFixed1(1.0));
        Assert.Equal("12.3", Qwen4DataProcessor.FormatFixed1(12.25 + 0.05));
        Assert.Equal("0.0", Qwen4DataProcessor.FormatFixed1(0.0));
    }

    // ---- multimodal_processor_helper_test.cc ----

    private static JsonObject RawFrame(int width, int height) =>
        RawFrameItem(Convert.ToBase64String(Enumerable.Repeat((byte)7, width * height * 3).ToArray()), width, height);

    private static ImagePreprocessParameter PatchifyParams() => new()
    {
        Patchify = new ImagePreprocessParameter.PatchifyConfig(16, 16, 64, 2, EmitPositions: true, MergePatches: true),
    };

    [Fact]
    public void LoadVideoFramesTimestamps()
    {
        string imagePath = ImageTestdata("apple.bmp");
        var video = new JsonObject
        {
            ["type"] = "video", ["fps"] = 4.0,
            ["frames"] = new JsonArray(PathFrame(imagePath), RawFrame(32, 16), PathFrame(imagePath, 3.5)),
        };
        var frames = MultimodalProcessorHelper.LoadVideoFrames(video, 2.0);
        Assert.Equal(3, frames.Count);
        Assert.False(frames[0].IsRaw);
        Assert.Same(video["frames"]![0], frames[0].Item);
        Assert.True(frames[1].IsRaw);
        Assert.Equal(32, frames[1].Width);
        Assert.Equal(16, frames[1].Height);
        Assert.Equal(0.0, frames[0].Timestamp);
        Assert.Equal(0.25, frames[1].Timestamp);
        Assert.Equal(3.5, frames[2].Timestamp);
    }

    [Fact]
    public void LoadVideoFramesRejectsMalformedItems()
    {
        foreach (string json in new[]
                 {
                     """{"type": "video"}""",
                     """{"type": "video", "frames": []}""",
                     """{"type": "video", "fps": 0, "frames": [{"pixels": "AAAAAAAAAAAAAAAA", "width": 2, "height": 2}]}""",
                     """{"type": "video", "frames": [{"pixels": "AAAA"}]}""",
                     """{"type": "video", "frames": [{"x": 1}]}""",
                     """{"type": "video", "frames": [{"pixels": "AAAA", "width": -2, "height": 2}]}""",
                     """{"type": "video", "frames": [{"pixels": "AAAA", "width": 100000, "height": 100000}]}""",
                     """{"type": "video", "frames": [{"pixels": 3, "width": 1, "height": 1}]}""",
                 })
        {
            var e = Assert.ThrowsAny<LiteRtLmException>(() => MultimodalProcessorHelper.LoadVideoFrames((JsonObject)JsonNode.Parse(json)!, 2.0));
            Assert.True(e.Code == StatusCode.InvalidArgument, json);
        }
    }

    [Fact]
    public void PreprocessVideoFramesChecksSizes()
    {
        var pre = new StbImagePreprocessor();
        var frames = MultimodalProcessorHelper.LoadVideoFrames(new JsonObject { ["frames"] = new JsonArray(RawFrame(64, 32), RawFrame(64, 32)) }, 2.0);
        Assert.Equal(2, MultimodalProcessorHelper.PreprocessVideoFrames(pre, frames, PatchifyParams()).Count);
        var mixed = MultimodalProcessorHelper.LoadVideoFrames(new JsonObject { ["frames"] = new JsonArray(RawFrame(64, 32), RawFrame(64, 64)) }, 2.0);
        Assert.Equal(StatusCode.InvalidArgument,
            Assert.ThrowsAny<LiteRtLmException>(() => MultimodalProcessorHelper.PreprocessVideoFrames(pre, mixed, PatchifyParams())).Code);
    }

    [Fact]
    public void PreprocessVideoFramesRejectsBadPixels()
    {
        var pre = new StbImagePreprocessor();
        var dryRunParams = PatchifyParams();
        dryRunParams.DryRun = true;
        foreach (var frame in new[] { RawFrameItem("not base64!", 2, 2), RawFrameItem("AAAA", 2, 2) })
        {
            var frames = MultimodalProcessorHelper.LoadVideoFrames(new JsonObject { ["frames"] = new JsonArray(frame) }, 2.0);
            Assert.Equal(StatusCode.InvalidArgument,
                Assert.ThrowsAny<LiteRtLmException>(() => MultimodalProcessorHelper.PreprocessVideoFrames(pre, frames, PatchifyParams())).Code);
            Assert.Equal(StatusCode.InvalidArgument,
                Assert.ThrowsAny<LiteRtLmException>(() => MultimodalProcessorHelper.PreprocessVideoFrames(pre, frames, dryRunParams)).Code);
        }
    }

    [Fact]
    public void TemporalPairAndRepeatedFrame()
    {
        var pre = new StbImagePreprocessor();
        var frames = MultimodalProcessorHelper.LoadVideoFrames(new JsonObject { ["frames"] = new JsonArray(RawFrame(64, 32), RawFrame(64, 32)) }, 2.0);
        var images = MultimodalProcessorHelper.PreprocessVideoFrames(pre, frames, PatchifyParams());
        var pair = MultimodalProcessorHelper.CreateTemporalPairImage(images[0], images[1]);
        Assert.True(pair.TensorMap!.ContainsKey("images"));
        Assert.True(pair.TensorMap.ContainsKey("images_t1"));
        Assert.True(pair.TensorMap.ContainsKey("positions_xy"));
        var inputData = new List<InputData> { new InputText("text"), images[0] };
        MultimodalProcessorHelper.AddRepeatedTemporalFrame(inputData);
        Assert.True(((InputImage)inputData[1]).TensorMap!.ContainsKey("images_t1"));
    }
}
