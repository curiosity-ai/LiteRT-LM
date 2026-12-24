// The externalized end-of-multimodal model that upstream's tests build in code (ExternalizeEndOfMultiModalModel in
// embedding_lookup_end_of_multi_modal_test.cc and the same loop in embedding_lookup_manager_test.cc and
// litert_compiled_model_executor_utils_test.cc), recreated by tools/golden/make_external_weight_models.py under
// tests/golden/external_weights/: dummy_end_of_multi_modal_model.tflite with its constants in external buffer group 1,
// "tflite_weights:tf_lite_embedder".
namespace LiteRT.LM.Tests;

internal static class ExternalWeightTestModels
{
    public const string GroupName = "tflite_weights:tf_lite_embedder";

    private static string Dir => Path.Combine(TestData.Root, "dotnet", "tests", "golden", "external_weights");

    /// <summary>The externalized model's bytes (ExternalizedModelData::model_bytes).</summary>
    public static byte[] ModelBytes => File.ReadAllBytes(Path.Combine(Dir, "dummy_end_of_multi_modal_model_ext.tflite"));

    /// <summary>Its external weights (ExternalizedModelData::external_weights).</summary>
    public static byte[] ExternalWeights => File.ReadAllBytes(Path.Combine(Dir, "dummy_end_of_multi_modal_model_ext.bin"));

    /// <summary>Model::CreateFromBuffer of the externalized model (no model directory, like upstream).</summary>
    public static Model CreateModel() => Model.CreateFromBuffer(ModelBytes);

    /// <summary>The weights in a temporary file.</summary>
    public static string WriteWeightsFile(string name)
    {
        string path = Path.Combine(Path.GetTempPath(), $"{name}_{System.Environment.ProcessId}_{Guid.NewGuid():N}.bin");
        File.WriteAllBytes(path, ExternalWeights);
        return path;
    }

    /// <summary>The end-of-multimodal embedding, (100 * idx2 + idx3) * 2 for [4, 32].</summary>
    public static void AssertEndOfMultiModalEmbedding(float[] output)
    {
        int offset = 0;
        for (int idx2 = 0; idx2 < 4; ++idx2)
            for (int idx3 = 0; idx3 < 32; ++idx3)
            {
                float expected = (100.0f * idx2 + idx3) * 2;
                Xunit.Assert.True(MathF.Abs(output[offset] - expected) <= 1e-5f, $"at idx2={idx2}, idx3={idx3}: {output[offset]}");
                offset++;
            }
    }
}
