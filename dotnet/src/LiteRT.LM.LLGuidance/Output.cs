// Port of llguidance-1.9.1/src/output.rs (ParserOutput, BytesOutput, Reporter).

using System.Diagnostics;
using System.Text.Json.Nodes;
using LiteRT.LM.LLGuidance.Json;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance;

public sealed class BytesOutput
{
    public string Str = "";
    public string Hex = "";

    public static BytesOutput FromBytes(ReadOnlySpan<byte> bytes) => new() { Str = Bytes.Utf8Lossy(bytes), Hex = Bytes.ToHexString(bytes) };
}

/// <summary>Rust <c>enum ParserOutput { Capture, FinalText, Text }</c> (serde tag "object").</summary>
public sealed class ParserOutput
{
    public string Object = "";
    public string? Name;
    public BytesOutput Bytes = new();
    public double LogProb;
    public StopReason StopReason;
    public int NumTokens;
    public bool IsGenerated;
    public long RuntimeUs;
    public Earley.ParserStats? Stats;

    public string ToJsonString()
    {
        var o = new JsonObject { ["object"] = Object };
        switch (Object)
        {
            case "capture":
                o["name"] = Name;
                o["str"] = Bytes.Str;
                o["hex"] = Bytes.Hex;
                o["log_prob"] = LogProb;
                break;
            case "final_text":
                o["str"] = Bytes.Str;
                o["hex"] = Bytes.Hex;
                o["stop_reason"] = StopReason.Display();
                break;
            default:
                o["str"] = Bytes.Str;
                o["hex"] = Bytes.Hex;
                o["log_prob"] = LogProb;
                o["num_tokens"] = NumTokens;
                o["is_generated"] = IsGenerated;
                var s = Stats!;
                o["stats"] = new JsonObject
                {
                    ["runtime_us"] = RuntimeUs,
                    ["compute_time_us"] = s.ComputeTimeUs,
                    ["rows"] = s.Rows,
                    ["cached_rows"] = s.CachedRows,
                    ["all_items"] = s.AllItems,
                    ["lexer_cost"] = s.LexerCost,
                    ["slices_applied"] = s.SlicesApplied,
                    ["trie_nodes_walked"] = s.TrieNodesWalked,
                    ["definitive_bytes"] = s.DefinitiveBytes,
                    ["lexer_ops"] = s.LexerOps,
                    ["num_lex_errors"] = s.NumLexErrors,
                    ["num_lexemes"] = s.NumLexemes,
                };
                break;
        }
        return JsonUtil.ToJsonString(o);
    }
}

public sealed class Reporter
{
    private int _reportedCaptures;
    private int _textPtr;
    private int _tokenPtr;
    private Earley.ParserStats _prevStats = new();
    private bool _isGenerated;

    public Reporter Clone()
    {
        var r = (Reporter)MemberwiseClone();
        r._prevStats = _prevStats.Clone();
        return r;
    }

    public List<ParserOutput> GetProgress(TokenParser tokParser, Branch<SimpleVob> midRes)
    {
        var res = GetProgressCore(tokParser);
        _isGenerated = !midRes.IsStop() && midRes.Splices.Count == 0;
        if (midRes.IsStop()) res.Add(FinalText(tokParser));
        return res;
    }

    public ParserOutput FinalText(TokenParser tokParser) => new()
    {
        Object = "final_text",
        Bytes = BytesOutput.FromBytes(tokParser.FinalBytes()),
        StopReason = tokParser.StopReason,
    };

    public void SetIsGenerated(bool isGenerated) => _isGenerated = isGenerated;

    public List<ParserOutput> GetProgressCore(TokenParser tokParser)
    {
        var res = new List<ParserOutput>();

        // start with captures
        var all = tokParser.Parser.Captures;
        var captures = all.Skip(_reportedCaptures).ToList();
        _reportedCaptures += captures.Count;

        // remove duplicate names
        var seen = new HashSet<string>();
        var dedup = new List<(string, byte[])>();
        for (var i = captures.Count - 1; i >= 0; i--)
        {
            if (seen.Add(captures[i].Name)) dedup.Add(captures[i]);
        }
        dedup.Reverse();
        foreach (var (name, val) in dedup)
            res.Add(new ParserOutput { Object = "capture", Name = name, Bytes = BytesOutput.FromBytes(val), LogProb = 0.0 });

        // compute stats
        var delta = tokParser.ParserStats.Delta(_prevStats);
        _prevStats = tokParser.ParserStats.Clone();
        var runtimeUs = Stopwatch.GetElapsedTime(tokParser.ComputeMaskStartTime).Ticks / 10;

        // report newly generated text
        var numTokens = tokParser.NumTokens;
        var newText = tokParser.BytesSince(_textPtr);
        res.Add(new ParserOutput
        {
            Object = "text",
            Bytes = BytesOutput.FromBytes(newText),
            LogProb = 0.0,
            NumTokens = Math.Max(0, numTokens - _tokenPtr),
            IsGenerated = _isGenerated,
            RuntimeUs = runtimeUs,
            Stats = delta,
        });
        _textPtr += newText.Length;
        _tokenPtr = numTokens;
        return res;
    }
}
