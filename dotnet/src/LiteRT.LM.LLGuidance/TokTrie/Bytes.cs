// Port of toktrie-1.9.1/src/bytes.rs (byte/string helpers).

using System.Buffers.Binary;
using System.Text;

namespace LiteRT.LM.LLGuidance.TokTrie;

/// <summary>Port of <c>toktrie::bytes</c>.</summary>
public static class Bytes
{
    /// <summary>
    /// Writes <paramref name="words"/> into <paramref name="dst"/> in little-endian order. If <paramref name="dst"/> is
    /// shorter, only the bytes that fit are written; if longer, the extra bytes are left untouched.
    /// </summary>
    public static void WriteU32sAsLeBytes(ReadOnlySpan<uint> words, Span<byte> dst)
    {
        Span<byte> tmp = stackalloc byte[4];
        for (var i = 0; i < words.Length; i++)
        {
            var start = i * 4;
            if (start >= dst.Length) break;
            var end = Math.Min(start + 4, dst.Length);
            BinaryPrimitives.WriteUInt32LittleEndian(tmp, words[i]);
            tmp[..(end - start)].CopyTo(dst[start..end]);
        }
    }

    public static string LimitStr(string s, int maxLen) => LimitBytes(Encoding.UTF8.GetBytes(s), maxLen);

    public static string LimitBytes(ReadOnlySpan<byte> s, int maxLen) =>
        s.Length > maxLen ? Utf8Lossy(s[..maxLen]) + "..." : Utf8Lossy(s);

    public static string ToHexString(ReadOnlySpan<byte> bytes) => Convert.ToHexStringLower(bytes);

    public static byte[] FromHexString(string s)
    {
        var result = new List<byte>(s.Length / 2);
        var i = 0;
        while (i < s.Length)
        {
            if (i + 1 >= s.Length) throw new LLGuidanceException("expecting even number of chars");
            result.Add(byte.Parse(s.AsSpan(i, 2), System.Globalization.NumberStyles.HexNumber));
            i += 2;
        }
        return [.. result];
    }

    /// <summary>
    /// Port of <c>limit_display</c>: formats at most <paramref name="maxLen"/> UTF-8 bytes of the object, cutting at
    /// a character boundary and appending "..." when truncated.
    /// </summary>
    public static string LimitDisplay(object obj, int maxLen)
    {
        var s = obj.ToString() ?? "";
        var bytes = Encoding.UTF8.GetBytes(s);
        if (bytes.Length <= maxLen) return s;
        // The writer copies at most maxLen bytes, then the longest valid UTF-8 prefix is kept.
        var l = maxLen;
        while (l > 0 && !IsValidUtf8(bytes.AsSpan(0, l))) l--;
        return Encoding.UTF8.GetString(bytes, 0, l) + "...";
    }

    /// <summary>Rust <c>String::from_utf8_lossy</c> (invalid sequences become U+FFFD, maximal subparts).</summary>
    public static string Utf8Lossy(ReadOnlySpan<byte> bytes) => Encoding.UTF8.GetString(bytes);

    public static bool IsValidUtf8(ReadOnlySpan<byte> bytes) => System.Text.Unicode.Utf8.IsValid(bytes);
}
