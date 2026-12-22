// Lists the signatures, tensors and operators of a .tflite model, or of the TFLite sections of a .litertlm file,
// as the C# LiteRT port loads them, and reports operators the port cannot resolve.
// Run: dotnet run tools/inspect_model/inspect_model.cs -- model.litertlm|model.tflite [--allocate]
#:project ../../src/LiteRT.LM.Schema/LiteRT.LM.Schema.csproj
#:package LiteRT@0.1.0-*
using LiteRT.LM.Schema;
using LiteRT.Runtime;
using LiteRT.Runtime.Kernels;

string path = args[0];
bool allocate = args.Contains("--allocate");
var models = new List<(string Name, FlatBufferModel Model)>();
if (path.EndsWith(".litertlm"))
{
    using var h = LitertlmHeader.Read(path);
    foreach (var s in h.Sections.Where(s => s.DataType == AnySectionDataType.TFLiteModel))
        models.Add(($"section {s.Index} ({s.Items.GetValueOrDefault("model_type")})", LitertlmReader.ReadTFLiteFile(path, s.Index)));
}
else models.Add((Path.GetFileName(path), FlatBufferModel.BuildFromFile(path)));

var resolver = new BuiltinOpResolver();
foreach (var (name, fb) in models)
{
    var m = fb.Model;
    Console.WriteLine($"== {name}: {m.Subgraphs.Length} subgraphs, {m.SignatureDefs.Length} signatures, {m.Buffers.Length} buffers");
    for (int i = 0; i < m.SignatureDefs.Length; i++)
    {
        var sd = m.SignatureDefs[i];
        var sg = m.Subgraphs[(int)sd.SubgraphIndex];
        string T(int t) { var x = sg.Tensors[t]; var sh = x.Shape; var d = new int[sh.Length]; for (int q = 0; q < d.Length; q++) d[q] = sh[q]; return $"{x.Type}[{string.Join(",", d)}]"; }
        Console.WriteLine($"  signature '{sd.SignatureKey}' -> subgraph {sd.SubgraphIndex} ({sg.Operators.Length} ops)");
        for (int k = 0; k < sd.Inputs.Length; k++) Console.WriteLine($"    in  {sd.Inputs[k].Name}: {T((int)sd.Inputs[k].TensorIndex)}");
        for (int k = 0; k < sd.Outputs.Length; k++) Console.WriteLine($"    out {sd.Outputs[k].Name}: {T((int)sd.Outputs[k].TensorIndex)}");
    }
    var counts = new SortedDictionary<string, int>();
    var missing = new SortedSet<string>();
    for (int g = 0; g < m.Subgraphs.Length; g++)
        for (int oi = 0; oi < m.Subgraphs[g].Operators.Length; oi++)
        {
            var op = m.Subgraphs[g].Operators[oi];
            var oc = m.OperatorCodes[(int)op.OpcodeIndex];
            var bop = (LiteRT.Schema.Tflite.BuiltinOperator)Math.Max((int)oc.DeprecatedBuiltinCode, (int)oc.BuiltinCode);
            string key = bop == LiteRT.Schema.Tflite.BuiltinOperator.Custom ? $"CUSTOM:{oc.CustomCode}" : $"{bop} v{oc.Version}";
            counts[key] = counts.GetValueOrDefault(key) + 1;
            var reg = bop == LiteRT.Schema.Tflite.BuiltinOperator.Custom ? resolver.FindOp(oc.CustomCode ?? "", oc.Version) : resolver.FindOp(bop, oc.Version);
            if (reg == null) missing.Add(key);
        }
    Console.WriteLine("  ops: " + string.Join(", ", counts.Select(kv => $"{kv.Key} x{kv.Value}")));
    Console.WriteLine(missing.Count == 0 ? "  all ops resolve" : "  MISSING: " + string.Join(", ", missing));
    if (args.Contains("--weights"))
    {
        var wt = new SortedDictionary<string, int>();
        for (int g = 0; g < m.Subgraphs.Length; g++)
        {
            var sg = m.Subgraphs[g];
            for (int oi = 0; oi < sg.Operators.Length; oi++)
            {
                var op = sg.Operators[oi];
                var oc = m.OperatorCodes[(int)op.OpcodeIndex];
                var bop = (LiteRT.Schema.Tflite.BuiltinOperator)Math.Max((int)oc.DeprecatedBuiltinCode, (int)oc.BuiltinCode);
                var ins = op.Inputs;
                for (int q = 0; q < ins.Length; q++)
                {
                    int ti = ins[q];
                    if (ti < 0) continue;
                    var t = sg.Tensors[ti];
                    if (m.Buffers[(int)t.Buffer].Data.Length == 0) continue;
                    string key = $"{bop} input {q}: {t.Type}" + (!t.Quantization.IsNull && t.Quantization.Scale.Length > 0 ? $" q(scales={t.Quantization.Scale.Length})" : "");
                    wt[key] = wt.GetValueOrDefault(key) + 1;
                }
            }
        }
        foreach (var kv in wt) Console.WriteLine($"  const {kv.Key} x{kv.Value}");
    }
    if (allocate)
    {
        using var interp = new InterpreterBuilder(fb, resolver).Build();
        Console.WriteLine($"  AllocateTensors: {interp.AllocateTensors()}");
    }
}
