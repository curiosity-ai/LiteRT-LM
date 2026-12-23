// Port of derivre-0.3.13/src/pp.rs (PrettyPrinter, byte/byteset/symbol formatting).

using System.Text;

namespace LiteRT.LM.LLGuidance.Derivre;

public sealed class PrettyPrinter
{
    private readonly byte[] _alphabetMapping;
    private readonly int _alphabetSize;
    private readonly bool _hasMapping;

    private PrettyPrinter(byte[] mapping, int size, bool hasMapping)
    {
        _alphabetMapping = mapping;
        _alphabetSize = size;
        _hasMapping = hasMapping;
    }

    public string ExprToString(ExprSet exprset, ExprRef id, int maxLen)
    {
        var s = new StringBuilder();
        WriteExpr(exprset, id, s, maxLen);
        return s.ToString();
    }

    public string ByteToString(byte b) => _hasMapping ? SymbolToString(b) : ByteToStringStatic(b);

    public string BytesetToString(ReadOnlySpan<uint> s) =>
        _hasMapping ? SymbolsetToString(s, _alphabetSize) : BytesetToStringStatic(s);

    public static PrettyPrinter NewSimple(int alphabetSize)
    {
        var m = new byte[alphabetSize];
        for (var i = 0; i < alphabetSize; i++) m[i] = (byte)i;
        return new PrettyPrinter(m, alphabetSize, false);
    }

    public static PrettyPrinter New(byte[] alphabetMapping, int alphabetSize)
    {
        var hasMapping = alphabetSize < 256;
        if (!hasMapping)
            for (var i = 0; i < alphabetMapping.Length; i++)
                if (alphabetMapping[i] != (byte)i)
                {
                    hasMapping = true;
                    break;
                }
        return new PrettyPrinter(alphabetMapping, alphabetSize, hasMapping);
    }

    public string AlphabetInfo()
    {
        if (!_hasMapping) return "";
        var bytesByAlphaId = new Dictionary<byte, List<byte>>();
        for (var b = 0; b < _alphabetMapping.Length; b++)
        {
            var alphaId = _alphabetMapping[b];
            if (!bytesByAlphaId.TryGetValue(alphaId, out var l)) bytesByAlphaId[alphaId] = l = [];
            l.Add((byte)b);
        }
        var r = new StringBuilder("\n");
        for (var alphaId = 0; alphaId < _alphabetSize; alphaId++)
        {
            r.Append($"    {SymbolToString((byte)alphaId)}: ");
            if (bytesByAlphaId.TryGetValue((byte)alphaId, out var bytes))
            {
                if (bytes.Count == 1)
                {
                    r.Append(ByteToStringStatic(bytes[0]));
                }
                else
                {
                    var byteset = ExprSet.Byteset256();
                    foreach (var b in bytes) ExprSet.BytesetSet(byteset, b);
                    r.Append(BytesetToStringStatic(byteset));
                }
            }
            else
            {
                r.Append("???");
            }
            r.Append('\n');
        }
        return r.ToString();
    }

    private void WriteConcat(ExprSet exprset, ExprRef concatExpr, StringBuilder f, int maxLen)
    {
        f.Append('(');
        var i = 0;
        var it = exprset.IterConcat(concatExpr);
        while (it.MoveNext())
        {
            var elt = it.Current;
            if (ByteLen(f) > maxLen)
            {
                f.Append('…');
                break;
            }
            if (i > 0) f.Append(' ');
            i++;
            if (elt.IsBytes)
            {
                if (TokTrie.Bytes.IsValidUtf8(elt.Bytes))
                {
                    var s = Encoding.UTF8.GetString(elt.Bytes);
                    if (ByteLen(f) + elt.Bytes.Length > maxLen)
                    {
                        f.Append('…');
                        break;
                    }
                    f.Append(RustFmt.DebugStr(s));
                }
                else
                {
                    var parts = new List<string>();
                    foreach (var b in elt.Bytes) parts.Add(ByteToString(b));
                    f.Append(string.Join(" ", parts));
                }
            }
            else
            {
                WriteExpr(exprset, elt.Expr, f, maxLen);
            }
        }
        f.Append(')');
    }

    private void WriteExprs(ExprSet exprset, string sep, ReadOnlySpan<ExprRef> ids, StringBuilder f, int maxLen)
    {
        f.Append('(');
        for (var i = 0; i < ids.Length; i++)
        {
            if (ByteLen(f) > maxLen)
            {
                f.Append('…');
                break;
            }
            if (i > 0) f.Append(sep);
            WriteExpr(exprset, ids[i], f, maxLen);
        }
        f.Append(')');
    }

    private void WriteExpr(ExprSet exprset, ExprRef id, StringBuilder f, int maxLen)
    {
        var e = exprset.Get(id);
        // these two get huge expressions otherwise due to UTF8
        if (id == exprset.AnyUnicode)
        {
            f.Append('_');
            return;
        }
        if (id == exprset.AnyUnicodeNonNl)
        {
            f.Append('.');
            return;
        }
        switch (e.Tag)
        {
            case ExprTag.EmptyString:
                f.Append('ε');
                break;
            case ExprTag.NoMatch:
                f.Append('∅');
                break;
            case ExprTag.Byte:
                f.Append(ByteToString(e.Byte));
                break;
            case ExprTag.ByteSet:
                f.Append('[').Append(BytesetToString(e.ByteSet)).Append(']');
                break;
            case ExprTag.Lookahead:
                f.Append($"(?[+{e.LookaheadOffset}]=");
                WriteExprs(exprset, "", [e.Arg], f, maxLen);
                f.Append(')');
                break;
            case ExprTag.Not:
                f.Append("(¬");
                WriteExprs(exprset, "", [e.Arg], f, maxLen);
                f.Append(')');
                break;
            case ExprTag.Repeat:
            {
                var min = e.RepeatMin;
                var max = e.RepeatMax;
                WriteExprs(exprset, "", [e.Arg], f, maxLen);
                if (min == 0 && max == uint.MaxValue) f.Append('*');
                else if (min == 1 && max == uint.MaxValue) f.Append('+');
                else if (min == 0 && max == 1) f.Append('?');
                else f.Append($"{{{min}, {max}}}");
                break;
            }
            case ExprTag.RemainderIs:
                f.Append($"( % {e.Divisor} == {e.Remainder} )");
                break;
            case ExprTag.ByteConcat:
            case ExprTag.Concat:
                WriteConcat(exprset, id, f, maxLen);
                break;
            case ExprTag.Or:
                WriteExprs(exprset, " | ", e.Args, f, maxLen);
                break;
            case ExprTag.And:
                WriteExprs(exprset, " & ", e.Args, f, maxLen);
                break;
        }
    }

    /// <summary>Rust's String::len() (UTF-8 bytes) of the output so far; the length limits count bytes.</summary>
    internal static int ByteLen(StringBuilder sb)
    {
        var n = 0;
        foreach (var chunk in sb.GetChunks()) n += Encoding.UTF8.GetByteCount(chunk.Span);
        return n;
    }

    public static string SymbolToString(byte b) => $"s{b}";

    public static string SymbolsetToString(ReadOnlySpan<uint> s, int alphaSize)
    {
        var res = new StringBuilder();
        int? start = null;
        var first = true;
        var numSet = 0;
        for (var i = 0; i <= alphaSize; i++)
        {
            if (i < alphaSize && ExprSet.BytesetContains(s, i))
            {
                numSet++;
                start ??= i;
            }
            else
            {
                if (start is { } st)
                {
                    if (!first) res.Append(';');
                    first = false;
                    res.Append(SymbolToString((byte)st));
                    if (i - st > 1) res.Append('-').Append(SymbolToString((byte)(i - 1)));
                }
                start = null;
            }
        }
        return numSet == alphaSize ? "_" : res.ToString();
    }

    public static string ByteToStringStatic(byte b) => b is < 0x20 or >= 0x7f ? b.ToString("X2") : RustFmt.DebugChar(b);

    public static string BytesetToStringStatic(ReadOnlySpan<uint> s)
    {
        var res = new StringBuilder();
        int? start = null;
        var first = true;
        for (var i = 0; i <= 256; i++)
        {
            if (i <= 0xff && ExprSet.BytesetContains(s, i))
            {
                start ??= i;
            }
            else
            {
                if (start is { } st)
                {
                    if (!first) res.Append(';');
                    first = false;
                    res.Append(ByteToStringStatic((byte)st));
                    if (i - st > 1) res.Append('-').Append(ByteToStringStatic((byte)(i - 1)));
                }
                start = null;
            }
        }
        return res.ToString();
    }
}
