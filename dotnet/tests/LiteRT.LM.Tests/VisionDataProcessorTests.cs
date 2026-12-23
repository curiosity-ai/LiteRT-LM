// Ported from runtime/components/preprocessor/pil_resize_test.cc, minicpmv_image_preprocess_test.cc,
// runtime/conversation/model_data_processor/minicpmv_data_processor_test.cc and model_data_processor_factory_test.cc
// (CreateFastVlmDataProcessor), plus FastVLM image prompt tests of the port.
//
// Port notes: the C++ tests pass the BMP bytes in a std::string `bytes` item; here it is a JSON string of Latin-1 chars
// (see VisionDataProcessors.cs). DataProcessorArguments is one class in the port, so the "wrong arguments
// alternative" checks of the factory test have no counterpart.
using System.Text;
using System.Text.Json.Nodes;
using LiteRT.LM.Components.Preprocessor;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class VisionDataProcessorTests
{
    // ---- pil_resize_test.cc ----

    // All golden buffers were produced by Pillow: img.resize((w, h), PIL.Image.BICUBIC).tobytes(). The source is an 8x6
    // RGB image with a different linear gradient per channel.
    private const int SrcWidth = 8;
    private const int SrcHeight = 6;

    private static readonly byte[] Source =
    [
        0, 0, 0, 31, 13, 97, 62, 26, 194, 93, 39, 35,
        124, 52, 132, 155, 65, 229, 186, 78, 70, 217, 91, 167,
        7, 53, 3, 38, 66, 100, 69, 79, 197, 100, 92, 38,
        131, 105, 135, 162, 118, 232, 193, 131, 73, 224, 144, 170,
        14, 106, 6, 45, 119, 103, 76, 132, 200, 107, 145, 41,
        138, 158, 138, 169, 171, 235, 200, 184, 76, 231, 197, 173,
        21, 159, 9, 52, 172, 106, 83, 185, 203, 114, 198, 44,
        145, 211, 141, 176, 224, 238, 207, 237, 79, 238, 250, 176,
        28, 212, 12, 59, 225, 109, 90, 238, 206, 121, 251, 47,
        152, 8, 144, 183, 21, 241, 214, 34, 82, 245, 47, 179,
        35, 9, 15, 66, 22, 112, 97, 35, 209, 128, 48, 50,
        159, 61, 147, 190, 74, 244, 221, 87, 85, 252, 100, 182,
    ];

    private static readonly byte[] Downscaled3x2 =
    [
        36, 79, 86, 116, 112, 131, 197, 146, 148,
        55, 151, 95, 135, 134, 140, 216, 118, 157,
    ];

    private static readonly byte[] Upscaled10x9 =
    [
        0, 0, 0, 20, 5, 63, 47, 17, 162, 71, 27, 157,
        96, 37, 34, 121, 48, 121, 146, 58, 219, 171, 69, 150,
        197, 80, 86, 218, 89, 171, 2, 21, 0, 23, 30, 64,
        50, 42, 163, 74, 52, 158, 99, 62, 35, 124, 73, 122,
        149, 83, 220, 174, 94, 151, 200, 105, 87, 221, 114, 172,
        7, 61, 0, 28, 70, 67, 55, 82, 166, 79, 92, 161,
        104, 102, 38, 129, 113, 125, 154, 123, 223, 179, 134, 154,
        205, 145, 90, 226, 154, 175, 12, 96, 2, 33, 105, 68,
        60, 117, 167, 84, 127, 162, 109, 137, 39, 134, 148, 126,
        159, 158, 224, 184, 169, 155, 210, 180, 91, 231, 189, 176,
        17, 132, 3, 38, 141, 71, 65, 153, 170, 89, 162, 165,
        114, 174, 42, 139, 199, 129, 164, 210, 227, 189, 221, 158,
        215, 232, 94, 236, 241, 179, 21, 170, 6, 42, 179, 73,
        69, 191, 172, 93, 202, 167, 118, 209, 44, 143, 190, 131,
        168, 197, 229, 193, 209, 160, 219, 220, 96, 240, 229, 181,
        26, 217, 7, 47, 226, 74, 74, 238, 173, 98, 255, 168,
        123, 243, 45, 148, 44, 132, 173, 31, 230, 198, 50, 161,
        224, 61, 97, 245, 70, 182, 31, 107, 10, 52, 116, 77,
        79, 128, 176, 103, 142, 171, 128, 139, 48, 153, 32, 135,
        178, 29, 233, 203, 44, 164, 229, 55, 100, 250, 64, 185,
        34, 0, 11, 55, 4, 78, 82, 16, 177, 106, 25, 172,
        131, 37, 49, 156, 62, 136, 181, 74, 234, 206, 84, 165,
        232, 95, 101, 253, 104, 186,
    ];

    [Fact]
    public void PilResizeDownscaleMatchesPillow() =>
        Assert.Equal(Downscaled3x2, PilResize.PilResizeBicubicRgb(Source, SrcWidth, SrcHeight, 3, 2));

    [Fact]
    public void PilResizeUpscaleMatchesPillow() =>
        Assert.Equal(Upscaled10x9, PilResize.PilResizeBicubicRgb(Source, SrcWidth, SrcHeight, 10, 9));

    [Fact]
    public void PilResizeSameSizeIsIdentity() =>
        Assert.Equal(Source, PilResize.PilResizeBicubicRgb(Source, SrcWidth, SrcHeight, SrcWidth, SrcHeight));

    [Fact]
    public void PilResizeFlatImageStaysFlat()
    {
        var flat = Enumerable.Repeat((byte)123, 9 * 5 * 3).ToArray();
        var resized = PilResize.PilResizeBicubicRgb(flat, 9, 5, 4, 11);
        Assert.Equal(4 * 11 * 3, resized.Length);
        Assert.All(resized, v => Assert.Equal(123, v));
    }

    [Fact]
    public void PilResizeDegenerateInputsReturnEmpty()
    {
        Assert.Empty(PilResize.PilResizeBicubicRgb(null, SrcWidth, SrcHeight, 3, 2));
        Assert.Empty(PilResize.PilResizeBicubicRgb(Source, 0, SrcHeight, 3, 2));
        Assert.Empty(PilResize.PilResizeBicubicRgb(Source, SrcWidth, -1, 3, 2));
        Assert.Empty(PilResize.PilResizeBicubicRgb(Source, SrcWidth, SrcHeight, 0, 2));
        Assert.Empty(PilResize.PilResizeBicubicRgb(Source, SrcWidth, SrcHeight, 3, -5));
    }

    // ---- minicpmv_image_preprocess_test.cc ----

    private static void AppendLe32(uint value, List<byte> output)
    {
        for (int i = 0; i < 4; i++) output.Add((byte)((value >> (8 * i)) & 0xFF));
    }

    private static void AppendLe16(ushort value, List<byte> output)
    {
        for (int i = 0; i < 2; i++) output.Add((byte)((value >> (8 * i)) & 0xFF));
    }

    /// <summary>MakeBmp: an uncompressed 24-bit BMP; pixel (x, y) is (r, g, b) = (7x, 11y, x + y) mod 256 unless solid
    /// (mid-white).</summary>
    internal static byte[] MakeBmp(int width, int height, bool solid = false)
    {
        int rowStride = (width * 3 + 3) / 4 * 4;
        uint pixelBytes = (uint)(rowStride * height);
        var bmp = new List<byte> { (byte)'B', (byte)'M' };
        AppendLe32(54 + pixelBytes, bmp);
        AppendLe16(0, bmp);
        AppendLe16(0, bmp);
        AppendLe32(54, bmp);
        AppendLe32(40, bmp);
        AppendLe32((uint)width, bmp);
        AppendLe32((uint)height, bmp);
        AppendLe16(1, bmp);
        AppendLe16(24, bmp);
        AppendLe32(0, bmp);
        AppendLe32(pixelBytes, bmp);
        for (int i = 0; i < 4; i++) AppendLe32(0, bmp);
        // BMP rows are stored bottom-up, as BGR triples.
        for (int y = height - 1; y >= 0; y--)
        {
            int written = 0;
            for (int x = 0; x < width; x++)
            {
                bmp.Add(solid ? (byte)255 : (byte)((x + y) % 256));
                bmp.Add(solid ? (byte)255 : (byte)(y * 11 % 256));
                bmp.Add(solid ? (byte)255 : (byte)(x * 7 % 256));
                written += 3;
            }
            for (; written < rowStride; written++) bmp.Add(0);
        }
        return bmp.ToArray();
    }

    private static void AssertSliceIsWellFormed(MiniCpmVSlice slice)
    {
        Assert.True(slice.TgtH > 0);
        Assert.True(slice.TgtW > 0);
        Assert.Equal(slice.TgtH * slice.TgtW, slice.NumPatches);
        Assert.True(slice.NumPatches <= MiniCpmVImagePreprocess.MaxPatchLen);
        Assert.Equal(3 * MiniCpmVImagePreprocess.PatchSize * slice.NumPatches * MiniCpmVImagePreprocess.PatchSize, slice.Strip.Length);
        Assert.Equal(slice.NumPatches, slice.PositionIds.Length);
        foreach (long id in slice.PositionIds)
        {
            Assert.True(id >= 0);
            Assert.True(id < MiniCpmVImagePreprocess.NumPatchesPerSide * MiniCpmVImagePreprocess.NumPatchesPerSide);
        }
    }

    // Mirrors production use: one decoder, reused for every image.
    private readonly StbImagePreprocessor _imagePreprocessor = new();

    private MiniCpmVSliced Preprocess(byte[] imageBytes) => MiniCpmVImagePreprocess.PreprocessImageSliced(imageBytes, _imagePreprocessor);

    [Fact]
    public void MiniCpmVSmallImageProducesThumbnailOnly()
    {
        var sliced = Preprocess(MakeBmp(280, 280));
        Assert.Equal(0, sliced.GridX);
        Assert.Equal(0, sliced.GridY);
        AssertSliceIsWellFormed(Assert.Single(sliced.Slices));
    }

    [Fact]
    public void MiniCpmVLargeImageIsSlicedIntoThumbnailPlusGrid()
    {
        var sliced = Preprocess(MakeBmp(1400, 500));
        Assert.True(sliced.GridX > 0);
        Assert.True(sliced.GridY > 0);
        Assert.Equal(1 + sliced.GridX * sliced.GridY, sliced.Slices.Count);
        Assert.True(sliced.GridX >= sliced.GridY);
        foreach (var slice in sliced.Slices) AssertSliceIsWellFormed(slice);
    }

    [Fact]
    public void MiniCpmVNormalizationMapsWhiteToOne()
    {
        var sliced = Preprocess(MakeBmp(300, 300, solid: true));
        Assert.NotEmpty(sliced.Slices);
        Assert.All(sliced.Slices[0].Strip, v => Assert.Equal(1.0f, v));
    }

    [Fact]
    public void MiniCpmVPositionIdsAreRowMajorOnTheViTGrid()
    {
        var slice = Assert.Single(Preprocess(MakeBmp(280, 280)).Slices);
        Assert.Equal(0, slice.PositionIds[0]);
        for (int i = 1; i < slice.PositionIds.Length; i++)
            if (i % slice.TgtW != 0) Assert.True(slice.PositionIds[i] > slice.PositionIds[i - 1]);
    }

    [Fact]
    public void MiniCpmVRejectsUndecodableBytes() =>
        Assert.ThrowsAny<LiteRtLmException>(() => Preprocess(Encoding.ASCII.GetBytes("not an image")));

    [Fact]
    public void MiniCpmVExtremeAspectRatioClampedToSignatureCapacity()
    {
        var sliced = Preprocess(MakeBmp(4000, 50));
        Assert.NotEmpty(sliced.Slices);
        foreach (var slice in sliced.Slices)
        {
            Assert.True(slice.NumPatches <= MiniCpmVImagePreprocess.MaxPatchLen);
            Assert.Equal(slice.TgtW * slice.TgtH, slice.NumPatches);
        }
    }

    [Fact]
    public void MiniCpmVEnsureDivideRoundsHalfToEven()
    {
        // For 212x448 the upscaled height before EnsureDivide is 651: 651 / 14 = 46.5 -> 46 (round half to even).
        var slice = Assert.Single(Preprocess(MakeBmp(212, 448)).Slices);
        Assert.Equal(22, slice.TgtW);
        Assert.Equal(46, slice.TgtH);
    }

    [Fact]
    public void MiniCpmVPadSliceToSignatureLengthAndPackSlicePatchesRoundTrip()
    {
        const int patchSize = 2;
        const int patchesPerSide = 10;
        var slice = new MiniCpmVSlice { TgtH = 1, TgtW = 2, NumPatches = 2, PositionIds = [0, 35] };
        slice.Strip = new float[3 * patchSize * slice.NumPatches * patchSize];
        for (int i = 0; i < slice.Strip.Length; i++) slice.Strip[i] = i + 1;

        MiniCpmVImagePreprocess.PadSliceToSignatureLength(slice, 4, patchSize);
        var packed = MiniCpmVImagePreprocess.PackSlicePatches(slice, patchSize, patchesPerSide);

        Assert.Equal(4, slice.NumPatches);
        Assert.Equal([0L, 35, -1, -1], slice.PositionIds);
        Assert.Equal(4 * 3 * patchSize * patchSize, packed.Images.Length);
        for (int i = 2 * 3 * patchSize * patchSize; i < packed.Images.Length; i++) Assert.Equal(0.0f, packed.Images[i]);
        Assert.Equal(1.0f, packed.Images[0]);
        Assert.Equal(2.0f, packed.Images[1]);
        Assert.Equal(3.0f, packed.Images[3 * patchSize * patchSize]);
        Assert.Equal(4.0f, packed.Images[3 * patchSize * patchSize + 1]);
        Assert.Equal([0, 0, 1, 0, -1, -1, -1, -1], packed.PositionsXy);
        Assert.Equal([0, 0, 5, 3, -1, -1, -1, -1], packed.VitPositions);

        // padded_num_patches <= num_patches is a no-op.
        MiniCpmVImagePreprocess.PadSliceToSignatureLength(slice, 2, patchSize);
        Assert.Equal(4, slice.NumPatches);
        Assert.Equal(3 * patchSize * 4 * patchSize, slice.Strip.Length);
    }

    // ---- minicpmv_data_processor_test.cc ----

    private static JsonObject BytesImage(byte[] bytes) => new() { ["type"] = "image", ["bytes"] = Encoding.Latin1.GetString(bytes) };

    private static JsonObject Text(string text) => new() { ["type"] = "text", ["text"] = text };

    private static JsonArray UserMessage(params JsonObject[] content) =>
        new(new JsonObject { ["role"] = "user", ["content"] = new JsonArray(content.Select(c => (JsonNode)c).ToArray()) });

    private static JsonArray MessagesWithImage(int width, int height) => UserMessage(BytesImage(MakeBmp(width, height)), Text("what is this?"));

    private static string TextOf(InputData data) => data is InputText t ? t.GetRawTextString() : "";

    /// <summary>ExpectSliceTensors: the three tensors of the fused MiniCPM-V signature, padded to its length.</summary>
    private static void AssertSliceTensors(InputData data)
    {
        var image = Assert.IsType<InputImage>(data);
        Assert.True(image.IsTensorBufferMap);
        var tensors = image.TensorMap!;
        Assert.True(tensors.ContainsKey("images"));
        Assert.True(tensors.ContainsKey("positions_xy"));
        Assert.True(tensors.ContainsKey("vit_positions"));
        Assert.Equal([1, MiniCpmVImagePreprocess.MaxPatchLen, 3 * MiniCpmVImagePreprocess.PatchSize * MiniCpmVImagePreprocess.PatchSize],
            tensors["images"].TensorType.Layout.Dimensions.ToArray());
    }

    private static MiniCpmVDataProcessor CreateMiniCpmV() => MiniCpmVDataProcessor.Create(new MiniCpmVDataProcessorConfig());

    [Fact]
    public void MiniCpmVSmallImageEmitsThumbnailOnly()
    {
        var inputs = CreateMiniCpmV().ToInputDataVector("before<image_soft_token>after", MessagesWithImage(280, 280), new DataProcessorArguments());
        Assert.Equal(5, inputs.Count);
        Assert.Equal("before", TextOf(inputs[0]));
        Assert.Equal("<image_id>0</image_id><image>", TextOf(inputs[1]));
        AssertSliceTensors(inputs[2]);
        Assert.Equal("</image>", TextOf(inputs[3]));
        Assert.Equal("after", TextOf(inputs[4]));
    }

    [Fact]
    public void MiniCpmVLargeImageEmitsThumbnailAndSlices()
    {
        var inputs = CreateMiniCpmV().ToInputDataVector("<image_soft_token>", MessagesWithImage(1400, 500), new DataProcessorArguments());
        int numImages = 0, numSliceMarkers = 0;
        foreach (var data in inputs)
        {
            if (data is InputImage)
            {
                numImages++;
                AssertSliceTensors(data);
            }
            else if (TextOf(data) == "<slice>")
            {
                numSliceMarkers++;
            }
        }
        Assert.True(numImages > 1);
        Assert.Equal(numImages - 1, numSliceMarkers);
        Assert.Equal("<image_id>0</image_id><image>", TextOf(inputs[0]));
    }

    [Fact]
    public void MiniCpmVTextOnlyMessageEmitsPlainText()
    {
        var messages = (JsonArray)JsonNode.Parse("""[{"role": "user", "content": "no image here"}]""")!;
        var inputs = CreateMiniCpmV().ToInputDataVector("prompt", messages, new DataProcessorArguments());
        Assert.Equal("prompt", TextOf(Assert.Single(inputs)));
    }

    [Fact]
    public void MiniCpmVMarkerWithoutImageInMessagesIsRejected()
    {
        var messages = (JsonArray)JsonNode.Parse("""[{"role": "user", "content": "no image here"}]""")!;
        Assert.ThrowsAny<LiteRtLmException>(() => CreateMiniCpmV().ToInputDataVector("<image_soft_token>", messages, new DataProcessorArguments()));
    }

    [Fact]
    public void MiniCpmVBase64BlobImageIsSupported()
    {
        var messages = UserMessage(new JsonObject { ["type"] = "image", ["blob"] = Convert.ToBase64String(MakeBmp(280, 280)) }, Text("what is this?"));
        var inputs = CreateMiniCpmV().ToInputDataVector("before<image_soft_token>after", messages, new DataProcessorArguments());
        Assert.Equal(5, inputs.Count);
        AssertSliceTensors(inputs[2]);
    }

    [Fact]
    public void MiniCpmVNonExistentImagePathIsRejected()
    {
        var messages = UserMessage(new JsonObject { ["type"] = "image", ["path"] = "/nonexistent/path/to/image.bmp" }, Text("what is this?"));
        Assert.ThrowsAny<LiteRtLmException>(() => CreateMiniCpmV().ToInputDataVector("<image_soft_token>", messages, new DataProcessorArguments()));
    }

    [Fact]
    public void MiniCpmVNonStringImageBytesIsRejected()
    {
        var messages = UserMessage(new JsonObject { ["type"] = "image", ["bytes"] = 123 }, Text("what is this?"));
        var e = Assert.ThrowsAny<LiteRtLmException>(() => CreateMiniCpmV().ToInputDataVector("<image_soft_token>", messages, new DataProcessorArguments()));
        Assert.Equal(StatusCode.InvalidArgument, e.Code);
    }

    [Fact]
    public void MiniCpmVToMessageWrapsResponseText()
    {
        var message = CreateMiniCpmV().ToMessage(new Responses(TaskState.Processing) { Texts = ["a cat"] }, new DataProcessorArguments());
        Assert.True(JsonNode.DeepEquals(JsonNode.Parse("""{"role": "assistant", "content": [{"type": "text", "text": "a cat"}]}"""), message));
    }

    [Fact]
    public void MiniCpmVMultiImageEmitsIndexedImageIdsAndSlices()
    {
        var messages = UserMessage(BytesImage(MakeBmp(280, 280)), BytesImage(MakeBmp(280, 280)), Text("compare these"));
        var inputs = CreateMiniCpmV().ToInputDataVector("first:<image_soft_token> second:<image_soft_token> end", messages, new DataProcessorArguments());
        Assert.Equal(9, inputs.Count);
        Assert.Equal("first:", TextOf(inputs[0]));
        Assert.Equal("<image_id>0</image_id><image>", TextOf(inputs[1]));
        AssertSliceTensors(inputs[2]);
        Assert.Equal("</image>", TextOf(inputs[3]));
        Assert.Equal(" second:", TextOf(inputs[4]));
        Assert.Equal("<image_id>1</image_id><image>", TextOf(inputs[5]));
        AssertSliceTensors(inputs[6]);
        Assert.Equal("</image>", TextOf(inputs[7]));
        Assert.Equal(" end", TextOf(inputs[8]));
    }

    [Fact]
    public void MiniCpmVMissingSoftTokenMarkerIsRejected() =>
        Assert.ThrowsAny<LiteRtLmException>(() =>
            CreateMiniCpmV().ToInputDataVector("prompt without marker", MessagesWithImage(280, 280), new DataProcessorArguments()));

    [Fact]
    public void MiniCpmVMismatchedImageAndMarkerCountIsRejected()
    {
        var e = Assert.ThrowsAny<LiteRtLmException>(() =>
            CreateMiniCpmV().ToInputDataVector("<image_soft_token> and <image_soft_token>", MessagesWithImage(280, 280), new DataProcessorArguments()));
        Assert.Equal("MiniCPM-V: number of images in messages (1) does not match number of <image_soft_token> markers (2) in rendered prompt.",
            e.Message);
    }

    // ---- model_data_processor_factory_test.cc ----

    [Fact]
    public void CreateFastVlmDataProcessor()
    {
        var modelType = new LlmModelType { FastVlm = new FastVlm() };
        var config = Assert.IsType<FastVlmDataProcessorConfig>(
            ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(modelType, null, [], null));
        var processor = ModelDataProcessorFactory.CreateModelDataProcessor(config, null);
        processor.ToInputDataVector("test prompt", [], new DataProcessorArguments());
        processor.ToMessage(new Responses(TaskState.Processing) { Texts = ["test response"] }, new DataProcessorArguments());
        Assert.Equal(1024, config.ImageTensorHeight);
        Assert.Equal(1024, config.ImageTensorWidth);
    }

    [Fact]
    public void CreateMiniCpmVDataProcessor()
    {
        var modelType = new LlmModelType { Minicpmv4 = new MiniCpmV4() };
        var config = Assert.IsType<MiniCpmVDataProcessorConfig>(
            ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(modelType, null, [], null));
        Assert.IsType<MiniCpmVDataProcessor>(ModelDataProcessorFactory.CreateModelDataProcessor(config, null));
    }

    // ---- FastVLM image prompts (port) ----

    [Fact]
    public void FastVlmImagePromptIsSplitAtTheSoftToken()
    {
        var modelType = new LlmModelType { FastVlm = new FastVlm { ImageTensorHeight = 64, ImageTensorWidth = 48 } };
        var config = Assert.IsType<FastVlmDataProcessorConfig>(
            ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(modelType, null, [], null));
        Assert.Equal(64, config.ImageTensorHeight);
        Assert.Equal(48, config.ImageTensorWidth);
        var processor = FastVlmDataProcessor.Create(config);
        var messages = UserMessage(new JsonObject { ["type"] = "image", ["blob"] = Convert.ToBase64String(MakeBmp(100, 80)) }, Text("what is this?"));
        var inputs = processor.ToInputDataVector("user: <image_soft_token>what is this?", messages, new DataProcessorArguments());
        Assert.Equal(3, inputs.Count);
        Assert.Equal("user: ", TextOf(inputs[0]));
        var image = Assert.IsType<InputImage>(inputs[1]);
        Assert.True(image.IsTensorBuffer);
        Assert.Equal([1, 64, 48, 3], image.Tensor!.TensorType.Layout.Dimensions.ToArray());
        Assert.Equal("what is this?", TextOf(inputs[2]));
        Assert.Equal("Provided less images than expected in the prompt.",
            Assert.ThrowsAny<LiteRtLmException>(() =>
                processor.ToInputDataVector("<image_soft_token><image_soft_token>", messages, new DataProcessorArguments())).Message);
    }
}
