// Partial port of python/litert_lm_builder/litertlm_peek.py: prints the version, system metadata and sections of
// .litertlm files. Run: dotnet run tools/litertlm_peek/litertlm_peek.cs -- model.litertlm [...]
#:project ../../src/LiteRT.LM.Schema/LiteRT.LM.Schema.csproj
using LiteRT.LM.Schema;

foreach (var f in args)
{
    using var h = LitertlmHeader.Read(f, new ReadHeaderOptions { Verify = true });
    Console.WriteLine($"{Path.GetFileName(f)}: LiteRT-LM v{h.MajorVersion}.{h.MinorVersion}.{h.PatchVersion}, header ends at {h.HeaderEndOffset}");
    foreach (var kv in h.SystemMetadata) Console.WriteLine($"  {kv.Key} = {kv.Value}");
    foreach (var s in h.Sections)
    {
        Console.WriteLine($"  section {s.Index}: {s.DataType.ToName()}, [{s.BeginOffset}, {s.EndOffset}) {s.Size} bytes");
        foreach (var kv in s.Items) Console.WriteLine($"    {kv.Key} = {kv.Value}");
    }
}
