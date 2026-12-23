// Port of llguidance-1.9.1/src/stop_controller.rs (StopController: stop tokens / strings / regex detection).

using System.Text;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.Earley;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance;

public sealed class StopController
{
    private sealed class StopRegex
    {
        public RegexVec Dfa = null!; // shared between clones (Rust Arc<Mutex<RegexVec>>)
        public StateID State;
        public StateID InitialState;
    }

    private readonly ITokenizerEnv _tokEnv;
    private bool _isStopped;
    private readonly List<uint> _stopTokens;
    private StopRegex? _regex;
    private List<byte> _pendingBytes = [];

    public StopController(ITokenizerEnv tokEnv, List<uint> stopTokens, string? stopRegex, List<string> stopStrings)
    {
        _tokEnv = tokEnv;
        _stopTokens = stopTokens;

        RegexAst rxAst = stopRegex != null ? new RegexAst.Regex(stopRegex) : new RegexAst.NoMatch();
        if (stopStrings.Count != 0)
        {
            var alts = stopStrings.ConvertAll(s => (RegexAst)new RegexAst.Regex(s));
            alts.Add(rxAst);
            rxAst = new RegexAst.Or(alts);
        }

        if (rxAst is not RegexAst.NoMatch)
        {
            var fin = new RegexAst.LookAhead(rxAst);
            var pref = new RegexAst.Regex("(?s:.*)");
            var rx0 = new RegexAst.Concat([pref, fin]);
            var builder = new RegexBuilder();
            var rx = builder.Mk(rx0);
            var allRegex = new LexemeSet(1);
            allRegex.Add(LexemeIdx.New(0));
            var dfa = RegexVec.NewWithExprset(builder.IntoExprset(), [new RxLexeme { Rx = rx, Lazy = true, Priority = 0 }], null,
                new ParserLimits());
            var initialState = dfa.InitialState(allRegex);
            _regex = new StopRegex { Dfa = dfa, State = initialState, InitialState = initialState };
        }
    }

    public StopController Clone()
    {
        var c = (StopController)MemberwiseClone();
        c._pendingBytes = [.. _pendingBytes];
        c._regex = _regex is { } r ? new StopRegex { Dfa = r.Dfa, State = r.State, InitialState = r.InitialState } : null;
        return c;
    }

    public bool IsStopped => _isStopped;

    private List<byte> CommitTokenU8(uint tokId)
    {
        var buf = _pendingBytes;
        _pendingBytes = [];

        if (_stopTokens.Contains(tokId))
        {
            _isStopped = true;
        }
        else
        {
            var bytes = _tokEnv.TokTrie.Token(tokId);
            if (!bytes.IsEmpty && bytes[0] == TokTrie.TokTrie.SPECIAL_TOKEN_MARKER)
            {
                if (_regex != null) _regex.State = _regex.InitialState;
                buf.AddRange(bytes[1..]);
            }
            else if (bytes.IsEmpty)
            {
                if (_regex != null) _regex.State = _regex.InitialState;
                buf.AddRange(Encoding.UTF8.GetBytes($"<[{tokId}]>"));
            }
            else if (_regex is { } rx)
            {
                var state = rx.State;
                lock (rx.Dfa)
                {
                    var dfa = rx.Dfa;
                    foreach (var b in bytes)
                    {
                        buf.Add(b);
                        state = dfa.Transition(state, b);
                        if (state.IsDead) throw new InvalidOperationException("assertion failed: !state.is_dead()");
                        if (state.HasLowestMatch)
                        {
                            _isStopped = true;
                            rx.State = state;
                            var stopLen = dfa.LookaheadLenForState(state) ?? 0;
                            var keep = Math.Max(0, buf.Count - stopLen);
                            buf.RemoveRange(keep, buf.Count - keep);
                            return buf;
                        }
                    }

                    rx.State = state;
                    var chop = dfa.PossibleLookaheadLen(state);
                    var toReturn = Math.Max(0, buf.Count - chop);
                    var validLen = ValidUtf8Len(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(buf)[..toReturn]);
                    _pendingBytes = buf.GetRange(validLen, buf.Count - validLen);
                    buf.RemoveRange(validLen, buf.Count - validLen);
                }
            }
            else
            {
                buf.AddRange(bytes);
                var validLen = ValidUtf8Len(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(buf));
                _pendingBytes = buf.GetRange(validLen, buf.Count - validLen);
                buf.RemoveRange(validLen, buf.Count - validLen);
            }
        }
        return buf;
    }

    public string CommitToken(uint tokId)
    {
        if (_isStopped) return "";
        var bytes = CommitTokenU8(tokId);
        return Bytes.Utf8Lossy(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(bytes));
    }

    private static int ValidUtf8Len(ReadOnlySpan<byte> data)
    {
        if (data.IsEmpty) return 0;
        // Find where the last valid UTF-8 sequence starts by scanning the final bytes
        var i = data.Length - 1;
        // Check if we have a continuation byte (0b10xxxxxx)
        while (i > 0 && (data[i] & 0b1100_0000) == 0b1000_0000) i--;
        // Check how many bytes the starting byte indicates for the UTF-8 sequence
        var firstByte = data[i];
        var expectedLen = (firstByte & 0b1000_0000) == 0 ? 1
            : (firstByte & 0b1110_0000) == 0b1100_0000 ? 2
            : (firstByte & 0b1111_0000) == 0b1110_0000 ? 3
            : (firstByte & 0b1111_1000) == 0b1111_0000 ? 4
            : 1; // Invalid UTF-8, truncate it
        // If there aren't enough bytes left for a valid character, truncate
        return i + expectedLen <= data.Length ? i + expectedLen : i;
    }
}
