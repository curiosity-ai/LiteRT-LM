// Port of the UTF-8 helpers of SentencePiece src/util.{h,cc} (OneCharLen, DecodeUTF8, IsValidDecodeUTF8).
namespace LiteRT.LM.Tokenizer.SentencePiece;

internal static class Utf8Util
{
    public const uint UnicodeError = 0xFFFD;

    /// <summary>The length a UTF-8 lead byte announces (1 for stray trail bytes and ASCII).</summary>
    public static int OneCharLen(byte lead) => "\u0001\u0001\u0001\u0001\u0001\u0001\u0001\u0001\u0001\u0001\u0001\u0001\u0002\u0002\u0003\u0004"[lead >> 4];

    public static bool IsTrailByte(byte x) => (sbyte)x < -0x40;

    public static bool IsValidCodepoint(uint c) => c < 0xD800 || (c >= 0xE000 && c <= 0x10FFFF);

    public static uint DecodeUTF8(ReadOnlySpan<byte> s, out int mblen)
    {
        int len = s.Length;
        byte b0 = s[0];
        if (b0 < 0x80) { mblen = 1; return b0; }
        if (len >= 2 && (b0 & 0xE0) == 0xC0)
        {
            uint cp = (uint)(((b0 & 0x1F) << 6) | (s[1] & 0x3F));
            if (IsTrailByte(s[1]) && cp >= 0x80 && IsValidCodepoint(cp)) { mblen = 2; return cp; }
        }
        else if (len >= 3 && (b0 & 0xF0) == 0xE0)
        {
            uint cp = (uint)(((b0 & 0x0F) << 12) | ((s[1] & 0x3F) << 6) | (s[2] & 0x3F));
            if (IsTrailByte(s[1]) && IsTrailByte(s[2]) && cp >= 0x800 && IsValidCodepoint(cp)) { mblen = 3; return cp; }
        }
        else if (len >= 4 && (b0 & 0xF8) == 0xF0)
        {
            uint cp = (uint)(((b0 & 0x07) << 18) | ((s[1] & 0x3F) << 12) | ((s[2] & 0x3F) << 6) | (s[3] & 0x3F));
            if (IsTrailByte(s[1]) && IsTrailByte(s[2]) && IsTrailByte(s[3]) && cp >= 0x10000 && IsValidCodepoint(cp)) { mblen = 4; return cp; }
        }
        mblen = 1;
        return UnicodeError;
    }

    /// <summary>A valid character, or U+FFFD itself (which decodes to the error value with length 3).</summary>
    public static bool IsValidDecodeUTF8(ReadOnlySpan<byte> s, out int mblen) => DecodeUTF8(s, out mblen) != UnicodeError || mblen == 3;
}
