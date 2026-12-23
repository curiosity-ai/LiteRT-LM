// Port of regex-syntax-0.8.9/src/unicode_tables/*.rs (the data itself is generated into UnicodeTables.bin and
// UnicodeTables.g.cs by dotnet/tools/gen_llg_unicode_tables.py).
//
// Port note: derivre parses regexes with the Rust regex-syntax crate, whose Unicode classes (\p{..}, \w, \d, \s,
// case folding) come from these ucd-generate tables (Unicode 16.0.0). .NET's CharUnicodeInfo would only cover general
// categories (of the runtime's own Unicode version) and has no scripts or binary properties, so the port embeds the
// crate's tables to match it exactly. The Python llguidance wheel may have been built against an older regex-syntax
// (e.g. 0.8.5 = Unicode 15.x); characters assigned or re-categorized in Unicode 16.0 can then differ.

using System.IO.Compression;

namespace LiteRT.LM.LLGuidance.RegexSyntax;

internal static partial class UnicodeTables
{
    private static byte[]? _blob;
    private static Dictionary<(string, string), (uint, uint)[]>? _cache;
    private static uint[]? _cfKeys;
    private static int[]? _cfStart;
    private static uint[]? _cfValues;
    private static readonly Lock Sync = new();

    private static byte[] Blob
    {
        get
        {
            if (_blob is { } b) return b;
            lock (Sync)
            {
                if (_blob is null)
                {
                    using var s = typeof(UnicodeTables).Assembly.GetManifestResourceStream(
                        "LiteRT.LM.LLGuidance.RegexSyntax.UnicodeTables.bin")
                        ?? throw new InvalidOperationException("missing UnicodeTables.bin resource");
                    using var d = new DeflateStream(s, CompressionMode.Decompress);
                    var data = new byte[DecompressedSize];
                    d.ReadExactly(data);
                    _blob = data;
                }
                return _blob;
            }
        }
    }

    private static uint ReadVarint(byte[] b, ref int pos)
    {
        uint v = 0;
        var shift = 0;
        while (true)
        {
            var x = b[pos++];
            v |= (uint)(x & 0x7F) << shift;
            if ((x & 0x80) == 0) return v;
            shift += 7;
        }
    }

    /// <summary>The ranges of table <paramref name="name"/> in <paramref name="module"/>, or null.</summary>
    public static (uint Start, uint End)[]? Get(string module, string name)
    {
        lock (Sync)
        {
            _cache ??= [];
            if (_cache.TryGetValue((module, name), out var r)) return r;
            foreach (var (m, n, off, count) in Directory)
            {
                if (m != module || n != name) continue;
                var blob = Blob;
                var pos = off;
                var res = new (uint, uint)[count];
                uint prev = 0;
                for (var i = 0; i < count; i++)
                {
                    var s = prev + ReadVarint(blob, ref pos);
                    var e = s + ReadVarint(blob, ref pos);
                    res[i] = (s, e);
                    prev = e;
                }
                _cache[(module, name)] = res;
                return res;
            }
            return null;
        }
    }

    /// <summary>Names of the tables of a module, in BY_NAME (sorted) order.</summary>
    public static IEnumerable<string> Names(string module)
    {
        foreach (var (m, n, _, _) in Directory)
            if (m == module) yield return n;
    }

    private static void EnsureCaseFolding()
    {
        if (_cfKeys is not null) return;
        lock (Sync)
        {
            if (_cfKeys is not null) return;
            var blob = Blob;
            var pos = CaseFoldingOffset;
            var keys = new uint[CaseFoldingCount];
            var start = new int[CaseFoldingCount + 1];
            var values = new List<uint>();
            uint prev = 0;
            for (var i = 0; i < CaseFoldingCount; i++)
            {
                var key = prev + ReadVarint(blob, ref pos);
                var n = (int)ReadVarint(blob, ref pos);
                keys[i] = key;
                start[i] = values.Count;
                for (var j = 0; j < n; j++)
                {
                    var z = ReadVarint(blob, ref pos);
                    var delta = (int)(z >> 1) ^ -(int)(z & 1);
                    values.Add((uint)((int)key + delta));
                }
                prev = key;
            }
            start[CaseFoldingCount] = values.Count;
            _cfValues = [.. values];
            _cfStart = start;
            _cfKeys = keys;
        }
    }

    /// <summary>case_folding_simple::CASE_FOLDING_SIMPLE keys (sorted code points).</summary>
    public static uint[] CaseFoldingKeys
    {
        get
        {
            EnsureCaseFolding();
            return _cfKeys!;
        }
    }

    /// <summary>The simple case folding equivalents of the entry at <paramref name="index"/>.</summary>
    public static ReadOnlySpan<uint> CaseFoldingValues(int index)
    {
        EnsureCaseFolding();
        return _cfValues.AsSpan(_cfStart![index], _cfStart[index + 1] - _cfStart[index]);
    }
}
