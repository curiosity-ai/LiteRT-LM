namespace LiteRT.LM.Tests;

/// <summary>Paths of the upstream test data (runtime/testdata, schema/testdata) used by the ported tests.</summary>
internal static class TestData
{
    public static string Root { get; } = FindRoot();

    public static string Runtime(string name) => Path.Combine(Root, "runtime", "testdata", name);
    public static string Schema(string name) => Path.Combine(Root, "schema", "testdata", name);

    private static string FindRoot()
    {
        for (var d = new DirectoryInfo(AppContext.BaseDirectory); d != null; d = d.Parent)
            if (File.Exists(Path.Combine(d.FullName, "schema", "core", "litertlm_header_schema.fbs"))) return d.FullName;
        throw new DirectoryNotFoundException("LiteRT-LM repository root not found above the test binaries.");
    }
}
