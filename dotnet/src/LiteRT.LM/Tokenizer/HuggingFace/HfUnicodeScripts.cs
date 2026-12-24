// Port of the tokenizers crate 0.21.0's src/pre_tokenizers/unicode_scripts/{scripts.rs (get_script),
// pre_tokenizer.rs (fixed_script)}; the table is HfUnicodeScripts.g.cs.
using System.Text;

namespace LiteRT.LM.Tokenizer.HuggingFace;

internal static partial class HfUnicodeScripts
{
    /// <summary><c>get_script</c>: the script of a code point, <see cref="HfScript.Any"/> when the table has none.</summary>
    public static HfScript GetScript(int c)
    {
        var starts = RangeStarts;
        int lo = 0, hi = starts.Length - 1;
        while (lo <= hi)
        {
            int mid = (lo + hi) >>> 1;
            if (starts[mid] <= c) lo = mid + 1;
            else hi = mid - 1;
        }
        return hi >= 0 && c <= RangeEnds[hi] ? (HfScript)RangeScripts[hi] : HfScript.Any;
    }

    /// <summary><c>fixed_script</c>: Unigram's IsValidSentencePiece view (kana and U+30FC are Han, ' ' is Any).</summary>
    public static HfScript FixedScript(Rune c)
    {
        if (c.Value == 0x30FC) return HfScript.Han;
        if (c.Value == ' ') return HfScript.Any;
        var raw = GetScript(c.Value);
        return raw is HfScript.Hiragana or HfScript.Katakana ? HfScript.Han : raw;
    }
}
