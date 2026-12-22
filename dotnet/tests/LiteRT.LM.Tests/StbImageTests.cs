// Golden tests of StbImage (the C# port of the stb_image decoders that support/preprocessor/stb_image_preprocessor.cc
// uses): every image under tests/golden/stb_image is decoded for desired_channels 0..4 and compared byte for byte
// (and dims / channels_in_file / failure reason) with stb_image.h at upstream's pinned commit
// (tools/golden/make_stb_image_golden.py + tools/golden/stb_harness.c), and its header is read with InfoFromMemory and
// compared with stbi_info_from_memory. Plus a randomized check that the SSE2 IDCT and its scalar emulation agree,
// including on extreme coefficients where stb's SIMD and generic kernels differ.
using System.IO.Compression;
using System.Text.Json.Nodes;
using LiteRT.LM.Components.Preprocessor;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class StbImageTests
{
    private static string Dir => Path.Combine(TestData.Root, "dotnet", "tests", "golden", "stb_image");

    private static readonly Lazy<JsonArray> Cases = new(() =>
        JsonNode.Parse(File.ReadAllText(Path.Combine(Dir, "cases.json")))!.AsArray());

    private static readonly Lazy<byte[]> Outputs = new(() =>
    {
        using var gz = new GZipStream(File.OpenRead(Path.Combine(Dir, "outputs.bin.gz")), CompressionMode.Decompress);
        using var ms = new MemoryStream();
        gz.CopyTo(ms);
        return ms.ToArray();
    });

    public static TheoryData<string> CaseNames()
    {
        var data = new TheoryData<string>();
        foreach (var c in Cases.Value) data.Add((string)c!["name"]!);
        return data;
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void MatchesStbImage(string name)
    {
        JsonNode c = Cases.Value.First(n => (string)n!["name"]! == name)!;
        byte[] file = File.ReadAllBytes(Path.Combine(Dir, (string)c["file"]!));
        foreach (var r in c["results"]!.AsArray())
        {
            int desired = (int)r!["desired"]!;
            byte[]? pixels = StbImage.LoadFromMemory(file, out int w, out int h, out int channels, desired);
            if (r["error"] is { } error)
            {
                Assert.True(pixels == null, $"{name} desired={desired}: expected failure '{error}'");
                Assert.Equal((string)error!, StbImage.FailureReason);
                continue;
            }
            Assert.True(pixels != null, $"{name} desired={desired}: failed with '{StbImage.FailureReason}'");
            Assert.Equal(((int)r["width"]!, (int)r["height"]!, (int)r["channels"]!), (w, h, channels));
            var expected = Outputs.Value.AsSpan((int)r["offset"]!, (int)r["length"]!);
            Assert.Equal(expected.Length, pixels!.Length);
            int mismatch = expected.CommonPrefixLength(pixels);
            Assert.True(mismatch == expected.Length,
                $"{name} desired={desired}: first difference at byte {mismatch} " +
                (mismatch < expected.Length ? $"(expected {expected[mismatch]}, got {pixels[mismatch]})" : ""));
        }
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void InfoMatchesStbImage(string name)
    {
        JsonNode c = Cases.Value.First(n => (string)n!["name"]! == name)!;
        byte[] file = File.ReadAllBytes(Path.Combine(Dir, (string)c["file"]!));
        JsonNode info = c["info"]!;
        bool ok = StbImage.InfoFromMemory(file, out int w, out int h, out int channels);
        if (info["error"] is { } error)
        {
            Assert.False(ok, $"{name}: expected failure '{error}', got {w}x{h}x{channels}");
            Assert.Equal((string)error!, StbImage.FailureReason);
            return;
        }
        Assert.True(ok, $"{name}: failed with '{StbImage.FailureReason}'");
        Assert.Equal(((int)info["width"]!, (int)info["height"]!, (int)info["channels"]!), (w, h, channels));
    }

    [Fact]
    public void InfoCoversHeadersOfImagesThatFailToDecode()
    {
        // stbi_info_from_memory reads only the header, so it succeeds on images whose pixel data is corrupt or truncated.
        var names = Cases.Value
            .Where(n => n!["info"]!["error"] == null && n["results"]!.AsArray().Any(r => r!["error"] != null))
            .Select(n => (string)n!["name"]!).ToList();
        Assert.True(names.Count >= 10, $"only {names.Count} cases: {string.Join(", ", names)}");
        Assert.Contains("pnm_truncated", names);
        Assert.Contains("png_truncated_idat", names);
    }

    [Fact]
    public void CoversTheFormatsAndVariants()
    {
        var names = Cases.Value.Select(n => (string)n!["name"]!).ToHashSet();
        foreach (var prefix in new[] { "jpeg_", "jpeg_prog_", "png_", "bmp_", "gif_", "tga_", "pnm_", "psd_", "hdr_", "pic_" })
            Assert.Contains(names, n => n.StartsWith(prefix, StringComparison.Ordinal));
        // a failure case per main format
        int failures = Cases.Value.Count(n => n!["results"]!.AsArray().Any(r => r!["error"] != null));
        Assert.True(failures >= 20, $"only {failures} failure cases");
    }

    [Fact]
    public void FailureReasonIsThreadLocal()
    {
        Assert.Null(StbImage.LoadFromMemory([1, 2, 3], out _, out _, out _, 3));
        Assert.Equal("unknown image type", StbImage.FailureReason);
        string? other = "unset";
        var t = new Thread(() => other = StbImage.FailureReason);
        t.Start();
        t.Join();
        Assert.Null(other);
    }

    [Fact]
    public unsafe void IdctSse2MatchesScalarEmulation()
    {
        if (!System.Runtime.Intrinsics.X86.Sse2.IsSupported) return;
        var rng = new Random(1234);
        short* data = stackalloc short[64];
        byte* a = stackalloc byte[8 * 8];
        byte* b = stackalloc byte[8 * 8];
        for (int iter = 0; iter < 20000; ++iter)
        {
            int mode = iter % 4;
            for (int i = 0; i < 64; ++i)
            {
                data[i] = mode switch
                {
                    0 => (short)rng.Next(-1024, 1024),                                    // typical
                    1 => (short)rng.Next(short.MinValue, short.MaxValue + 1),             // anything (wraps / saturates)
                    2 => i == 0 ? (short)rng.Next(short.MinValue, short.MaxValue + 1) : (short)0, // DC only
                    _ => rng.Next(4) == 0 ? (short)(rng.Next(2) == 0 ? short.MaxValue : short.MinValue) : (short)rng.Next(-64, 64),
                };
            }
            StbImage.IdctSse2(a, 8, data);
            StbImage.IdctSimdScalar(b, 8, data);
            Assert.True(new ReadOnlySpan<byte>(a, 64).SequenceEqual(new ReadOnlySpan<byte>(b, 64)), $"iteration {iter}");
        }
    }
}
