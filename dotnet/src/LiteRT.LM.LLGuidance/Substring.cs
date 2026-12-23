// Port of llguidance-1.9.1/src/substring.rs (suffix automaton -> regex of all substrings of a chunk sequence).
//
// Port note: Rust iterates the automaton's std HashMap (random order) when building the prefix trees; this port uses
// insertion order. The resulting regex matches the same language.

using System.Text;
using LiteRT.LM.LLGuidance.Derivre;

namespace LiteRT.LM.LLGuidance;

public static class Substring
{
    private sealed class State
    {
        public int Len;
        public int? Link;
        public Dictionary<string, int> Next = new(StringComparer.Ordinal);
        public ExprRef? Regex;
    }

    /// <summary>See https://en.wikipedia.org/wiki/Suffix_automaton (based on cp-algorithms.com/string/suffix-automaton.html).</summary>
    private sealed class SuffixAutomaton
    {
        public readonly List<State> States = [new State { Len = 0 }];
        private int _last;

        public static SuffixAutomaton FromString(IEnumerable<string> chunks)
        {
            var sa = new SuffixAutomaton();
            foreach (var s in chunks) sa.Extend(s);
            return sa;
        }

        private void Extend(string s)
        {
            var curIndex = States.Count;
            States.Add(new State { Len = States[_last].Len + 1 });

            int? p = _last;
            while (p is { } pp)
            {
                if (States[pp].Next.ContainsKey(s)) break;
                States[pp].Next[s] = curIndex;
                p = States[pp].Link;
            }

            if (p is { } pq)
            {
                var q = States[pq].Next[s];
                if (States[pq].Len + 1 == States[q].Len)
                {
                    States[curIndex].Link = q;
                }
                else
                {
                    var cloneIndex = States.Count;
                    States.Add(new State
                    {
                        Len = States[pq].Len + 1,
                        Link = States[q].Link,
                        Next = new Dictionary<string, int>(States[q].Next, StringComparer.Ordinal),
                    });
                    while (p is { } ppp)
                    {
                        if (States[ppp].Next[s] == q) States[ppp].Next[s] = cloneIndex;
                        else break;
                        p = States[ppp].Link;
                    }
                    States[q].Link = cloneIndex;
                    States[curIndex].Link = cloneIndex;
                }
            }
            else
            {
                States[curIndex].Link = 0;
            }
            _last = curIndex;
        }
    }

    public static ExprRef Build(RegexBuilder builder, IEnumerable<string> chunks)
    {
        var sa = SuffixAutomaton.FromString(chunks);
        var stateStack = new List<int> { 0 };
        var empty = ExprRef.EMPTY_STRING;

        while (stateStack.Count > 0)
        {
            var stateIndex = stateStack[^1];
            var state = sa.States[stateIndex];
            if (state.Regex.HasValue)
            {
                stateStack.RemoveAt(stateStack.Count - 1);
                continue;
            }

            if (state.Next.Count == 0)
            {
                state.Regex = empty;
                stateStack.RemoveAt(stateStack.Count - 1);
                continue;
            }

            var prevStack = stateStack.Count;
            foreach (var childIndex in state.Next.Values)
            {
                if (!sa.States[childIndex].Regex.HasValue) stateStack.Add(childIndex);
            }

            if (prevStack != stateStack.Count) continue;

            var options = state.Next.Select(kv => (Encoding.UTF8.GetBytes(kv.Key), sa.States[kv.Value].Regex!.Value)).ToList();
            options.Add(([], empty));
            state.Regex = builder.MkPrefixTree(options);
            stateStack.RemoveAt(stateStack.Count - 1);
        }
        return sa.States[0].Regex!.Value;
    }

    public static List<string> ChunkIntoChars(string input)
    {
        var chunks = new List<string>();
        foreach (var r in input.EnumerateRunes()) chunks.Add(r.ToString());
        return chunks;
    }

    private enum TokenType { Whitespace, Word, Other }

    private static TokenType Classify(uint ch)
    {
        if (RegexSyntax.Unicode.IsWhitespace(ch)) return TokenType.Whitespace;
        if (RegexSyntax.Unicode.IsAlphanumeric(ch) || ch == '_') return TokenType.Word;
        return TokenType.Other;
    }

    public static List<string> ChunkIntoWords(string input)
    {
        if (input.Length == 0) return [];
        var chunks = new List<string>();
        var start = 0;
        var i = 0;
        TokenType? currentType = null;
        foreach (var r in input.EnumerateRunes())
        {
            var tokenType = Classify((uint)r.Value);
            currentType ??= tokenType;
            if (tokenType != currentType)
            {
                chunks.Add(input[start..i]);
                start = i;
                currentType = tokenType;
            }
            i += r.Utf16SequenceLength;
        }
        chunks.Add(input[start..]);
        return chunks;
    }
}
