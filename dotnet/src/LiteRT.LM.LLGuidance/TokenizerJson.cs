// Port of llguidance-1.9.1/src/tokenizer_json.rs (token_bytes_from_tokenizer_json).

using System.Text;
using System.Text.Json.Nodes;

namespace LiteRT.LM.LLGuidance;

public static class TokenizerJson
{
    private static void AddBytes(List<byte[]> tokens, int idx, byte[] bytes)
    {
        while (tokens.Count <= idx) tokens.Add([]);
        tokens[idx] = bytes;
    }

    private static bool IsSelfMapped(uint c) => c is >= '!' and <= '~' or >= 0xA1 and <= 0xAC or >= 0xAE and <= 0xFF;

    private static Dictionary<int, byte> BuildCharMap()
    {
        var res = new Dictionary<int, byte>();
        var k = 0x100;
        for (var b = 0; b <= 255; b++)
        {
            if (IsSelfMapped((uint)b)) res[b] = (byte)b;
            else res[k++] = (byte)b;
        }
        return res;
    }

    /// <summary>Parse HF tokenizer.json file and return bytes for every token.</summary>
    public static List<byte[]> TokenBytesFromTokenizerJson(JsonNode tokenizerJson)
    {
        var isByteLevel = false;
        var isByteFallback = false;
        var spaceCh = " ";

        var decoder = tokenizerJson["decoder"];
        var dtype = (decoder?["type"] as JsonValue)?.TryGetValue<string>(out var t) == true ? t : null;
        if (dtype == "ByteLevel")
        {
            isByteLevel = true;
        }
        else if (dtype == "Sequence")
        {
            if (decoder?["decoders"] is JsonArray decoders)
            {
                foreach (var d in decoders)
                {
                    var ty = (d?["type"] as JsonValue)?.TryGetValue<string>(out var tt) == true ? tt : null;
                    var content = (d?["content"] as JsonValue)?.TryGetValue<string>(out var cc) == true ? cc : null;
                    if (ty == "ByteFallback")
                    {
                        isByteFallback = true;
                    }
                    else if (ty == "Replace" && content == " ")
                    {
                        if ((d?["pattern"]?["String"] as JsonValue)?.TryGetValue<string>(out var s) == true)
                        {
                            var runes = s.EnumerateRunes().ToList();
                            if (runes.Count == 1) spaceCh = runes[0].ToString();
                        }
                    }
                }
            }
        }

        if (!isByteFallback && !isByteLevel)
            throw new LLGuidanceException($"can't determine decoder type: {Json.JsonUtil.DebugValue(decoder?["type"])}");

        var tokenBytes = new List<byte[]>();
        var addedTokens = tokenizerJson["added_tokens"] as JsonArray ?? throw new LLGuidanceException("error parsing added_tokens: invalid type: null, expected a sequence");
        foreach (var info in addedTokens)
        {
            var id = (int)Json.JsonUtil.AsU64(info!["id"])!.Value;
            var content = info["content"]!.GetValue<string>();
            var special = info["special"]!.GetValue<bool>();
            var bytes = Encoding.UTF8.GetBytes(content);
            if (special) bytes = [TokTrie.TokTrie.SPECIAL_TOKEN_MARKER, .. bytes];
            AddBytes(tokenBytes, id, bytes);
        }

        var charMap = BuildCharMap();
        var vocab = tokenizerJson["model"]?["vocab"] as JsonObject ?? throw new LLGuidanceException("error parsing vocab: invalid type: null, expected a map");
        foreach (var (tokName, v) in vocab)
        {
            var tokId = (int)Json.JsonUtil.AsU64(v)!.Value;
            if (tokId < tokenBytes.Count && tokenBytes[tokId].Length != 0) continue; // skip specials already added

            byte[] bytes;
            if (isByteFallback)
            {
                if (tokName.Length == 6 && tokName.StartsWith("<0x", StringComparison.Ordinal) && tokName.EndsWith('>'))
                {
                    // parse hex number from tok_name
                    bytes = [Convert.ToByte(tokName[3..5], 16)];
                }
                else
                {
                    if (tokName.StartsWith("<0x", StringComparison.Ordinal)) throw new InvalidOperationException("assertion failed: !tok_name.starts_with(\"<0x\")");
                    bytes = Encoding.UTF8.GetBytes(tokName.Replace(spaceCh, " "));
                }
            }
            else
            {
                var list = new List<byte>();
                foreach (var r in tokName.EnumerateRunes())
                {
                    if (!charMap.TryGetValue(r.Value, out var b))
                        throw new LLGuidanceException($"error: missing char: {r} decoding {RustFmt.DebugStr(tokName)}");
                    list.Add(b);
                }
                bytes = [.. list];
            }
            AddBytes(tokenBytes, tokId, bytes);
        }
        return tokenBytes;
    }
}
