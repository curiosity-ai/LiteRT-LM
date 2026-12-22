// Decoders of the HuggingFace tokenizers crate 0.21.0 (src/decoders: bpe.rs, byte_fallback.rs, ctc.rs, fuse.rs,
// sequence.rs, strip.rs, wordpiece.rs; ByteLevel in pre_tokenizers/byte_level.rs, Metaspace in pre_tokenizers/metaspace.rs,
// Replace in normalizers/replace.rs). Decoder::decode joins what decode_chain returns.
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace LiteRT.LM.Tokenizer.HuggingFace;

internal interface IHfDecoder
{
    List<string> DecodeChain(List<string> tokens);
}

internal static class HfDecoders
{
    public static IHfDecoder? Parse(JsonElement e)
    {
        if (e.ValueKind == JsonValueKind.Null) return null;
        string type = e.GetProperty("type").GetString()!;
        return type switch
        {
            "Sequence" => new Sequence([.. e.GetProperty("decoders").EnumerateArray().Select(d => Parse(d)!)]),
            "ByteLevel" => new ByteLevel(),
            "Metaspace" => new Metaspace(HfPreTokenizers.Metaspace.Parse(e)),
            "Replace" => new Replace(HfJson.Pattern(e.GetProperty("pattern")), e.GetProperty("content").GetString()!),
            "ByteFallback" => new ByteFallback(),
            "Fuse" => new Fuse(),
            "Strip" => new Strip(HfJson.Char(e, "content", new Rune(' ')), e.GetProperty("start").GetInt32(), e.GetProperty("stop").GetInt32()),
            "WordPiece" => new WordPiece(HfJson.String(e, "prefix") ?? "##", HfJson.Bool(e, "cleanup", true)),
            "BPEDecoder" => new BpeDecoder(HfJson.String(e, "suffix") ?? "</w>"),
            "CTC" => new Ctc(HfJson.String(e, "pad_token") ?? "<pad>", HfJson.String(e, "word_delimiter_token") ?? "|", HfJson.Bool(e, "cleanup", true)),
            _ => throw LiteRtLmException.Unimplemented($"The HuggingFace decoder '{type}' is not supported by the C# port yet."),
        };
    }

    private sealed class Sequence(IHfDecoder[] decoders) : IHfDecoder
    {
        public List<string> DecodeChain(List<string> tokens)
        {
            foreach (var d in decoders) tokens = d.DecodeChain(tokens);
            return tokens;
        }
    }

    /// <summary>Byte-level characters back to bytes (a token with other characters keeps its UTF-8), decoded lossily.</summary>
    private sealed class ByteLevel : IHfDecoder
    {
        public List<string> DecodeChain(List<string> tokens)
        {
            var bytes = new List<byte>();
            foreach (var t in tokens)
            {
                int start = bytes.Count;
                bool all = true;
                foreach (char c in t)
                {
                    if (!HfByteLevel.CharToByte.TryGetValue(c, out byte b))
                    {
                        all = false;
                        break;
                    }
                    bytes.Add(b);
                }
                if (!all)
                {
                    bytes.RemoveRange(start, bytes.Count - start);
                    bytes.AddRange(Encoding.UTF8.GetBytes(t));
                }
            }
            return [Encoding.UTF8.GetString(bytes.ToArray())];
        }
    }

    private sealed class Metaspace(HfPreTokenizers.Metaspace m) : IHfDecoder
    {
        public List<string> DecodeChain(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            for (int i = 0; i < tokens.Count; i++)
            {
                var sb = new StringBuilder(tokens[i].Length);
                foreach (var r in tokens[i].EnumerateRunes())
                {
                    if (r == m.Replacement)
                    {
                        if (!(i == 0 && m.Scheme != HfPreTokenizers.PrependScheme.Never)) sb.Append(' ');
                    }
                    else sb.Append(r.ToString());
                }
                result.Add(sb.ToString());
            }
            return result;
        }
    }

    private sealed class Replace(HfRegex regex, string content) : IHfDecoder
    {
        public List<string> DecodeChain(List<string> tokens) => [.. tokens.Select(t => HfNormalizers.Replace.Apply(regex, content, t))];
    }

    /// <summary>Runs of <c>&lt;0xNN&gt;</c> tokens become their UTF-8 text, or one U+FFFD per byte if invalid.</summary>
    private sealed class ByteFallback : IHfDecoder
    {
        public List<string> DecodeChain(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            var pending = new List<byte>();
            foreach (var t in tokens)
            {
                if (ParseByte(t) is byte b)
                {
                    pending.Add(b);
                    continue;
                }
                Flush(pending, result);
                result.Add(t);
            }
            Flush(pending, result);
            return result;
        }

        private static void Flush(List<byte> pending, List<string> result)
        {
            if (pending.Count == 0) return;
            try
            {
                result.Add(new UTF8Encoding(false, throwOnInvalidBytes: true).GetString(pending.ToArray()));
            }
            catch (DecoderFallbackException)
            {
                for (int i = 0; i < pending.Count; i++) result.Add("\uFFFD");
            }
            pending.Clear();
        }

        /// <summary><c>token.len() == 6 &amp;&amp; starts_with("&lt;0x") &amp;&amp; ends_with('&gt;')</c>, then <c>u8::from_str_radix(&amp;token[3..5], 16)</c>.</summary>
        private static byte? ParseByte(string t)
        {
            if (Encoding.UTF8.GetByteCount(t) != 6 || !t.StartsWith("<0x", StringComparison.Ordinal) || !t.EndsWith('>')) return null;
            string hex = t[3..5];
            if (hex[0] == '+') hex = hex[1..]; // from_str_radix accepts a leading '+'
            return hex.Length > 0 && byte.TryParse(hex, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out byte v) ? v : null;
        }
    }

    private sealed class Fuse : IHfDecoder
    {
        public List<string> DecodeChain(List<string> tokens) => [string.Concat(tokens)];
    }

    private sealed class Strip(Rune content, int start, int stop) : IHfDecoder
    {
        public List<string> DecodeChain(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            foreach (var t in tokens)
            {
                var chars = t.EnumerateRunes().ToArray();
                int startCut = 0;
                for (int i = 0; i < Math.Min(start, chars.Length); i++)
                {
                    if (chars[i] != content) break;
                    startCut = i + 1;
                }
                int stopCut = chars.Length;
                for (int i = 0; i < stop && i < chars.Length; i++)
                {
                    int index = chars.Length - i - 1;
                    if (chars[index] != content) break;
                    stopCut = index;
                }
                var sb = new StringBuilder();
                for (int i = startCut; i < stopCut; i++) sb.Append(chars[i].ToString());
                result.Add(sb.ToString());
            }
            return result;
        }
    }

    private sealed class WordPiece(string prefix, bool cleanup) : IHfDecoder
    {
        public List<string> DecodeChain(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            for (int i = 0; i < tokens.Count; i++)
            {
                string t = tokens[i];
                if (i != 0)
                {
                    if (t.StartsWith(prefix, StringComparison.Ordinal))
                    {
                        int at = t.IndexOf(prefix, StringComparison.Ordinal);
                        t = t.Remove(at, prefix.Length);
                    }
                    else t = " " + t;
                }
                if (cleanup) t = Cleanup(t);
                result.Add(t);
            }
            return result;
        }

        public static string Cleanup(string s) => s.Replace(" .", ".").Replace(" ?", "?").Replace(" !", "!").Replace(" ,", ",")
            .Replace(" ' ", "'").Replace(" n't", "n't").Replace(" 'm", "'m").Replace(" do not", " don't").Replace(" 's", "'s")
            .Replace(" 've", "'ve").Replace(" 're", "'re");
    }

    private sealed class BpeDecoder(string suffix) : IHfDecoder
    {
        public List<string> DecodeChain(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            for (int i = 0; i < tokens.Count; i++) result.Add(tokens[i].Replace(suffix, i == tokens.Count - 1 ? "" : " "));
            return result;
        }
    }

    private sealed class Ctc(string padToken, string wordDelimiter, bool cleanup) : IHfDecoder
    {
        public List<string> DecodeChain(List<string> tokens)
        {
            var result = new List<string>();
            string? previous = null;
            foreach (var t in tokens)
            {
                if (t == previous) continue; // Itertools::dedup
                previous = t;
                string r = t.Replace(padToken, "");
                if (cleanup) r = WordPiece.Cleanup(r).Replace(wordDelimiter, " ");
                if (r.Length > 0) result.Add(r);
            }
            return result;
        }
    }
}
