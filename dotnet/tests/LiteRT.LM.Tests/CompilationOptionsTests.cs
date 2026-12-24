// CreateCompilationOptions (runtime/executor/llm_executor_settings_utils.cc) registers LiteRT's gated delta net custom
// ops (RegisterGatedDeltaNetCustomOps) on the LLM executor's compilation options; upstream has no unit test for it.
// tests/golden/gated_delta_net/gated_delta_net.tflite is the gated_delta_update + gdn_tril_inv model of the C# LiteRT
// port's GatedDeltaNetTests (LiteRT dotnet/tools/golden/make_gated_delta_golden.py), whose outputs it checks against
// upstream's kernels.
using LiteRT.LM.Executor;
using Xunit;

namespace LiteRT.LM.Tests;

public class CompilationOptionsTests
{
    private static readonly string ModelPath = Path.Combine(TestData.Root, "dotnet", "tests", "golden", "gated_delta_net", "gated_delta_net.tflite");

    [Fact]
    public void CompilationOptionsRegisterGatedDeltaNetCustomOps()
    {
        using var env = LiteRT.Environment.Create();
        using var model = LiteRT.Model.CreateFromFile(ModelPath);
        // Without the custom ops the model does not compile.
        Assert.ThrowsAny<Exception>(() => LiteRT.CompiledModel.Create(env, model, new LiteRT.Options { HardwareAccelerators = LiteRT.HardwareAccelerator.Cpu }).Dispose());

        var options = LlmLiteRtCompiledModelExecutor.CreateCpuOptions(new LlmExecutorSettings());
        using var compiled = LiteRT.CompiledModel.Create(env, model, options);
        var inputs = compiled.CreateInputBuffers();
        var outputs = compiled.CreateOutputBuffers();
        try
        {
            // Zero q / k / v / state give zero outputs.
            foreach (var b in inputs) b.Write<float>(new float[b.ToArray<float>().Length]);
            compiled.Run(inputs, outputs);
            Assert.All(outputs[0].ToArray<float>(), x => Assert.Equal(0f, x));
            Assert.All(outputs[1].ToArray<float>(), x => Assert.Equal(0f, x));
        }
        finally
        {
            foreach (var b in inputs.Concat(outputs)) b.Dispose();
        }
    }
}
