// Port of support/tokenizer/buffered_streaming_detokenizer_test.cc.
// Port note: OrphanedContinuationByteAfterAsciiDoesNotDropAscii and OrphanedContinuationByteAfterFourByteCodepoint are
// not ported: their mock returns a lone UTF-8 continuation byte (0x80) inside the decoded std::string, which a .NET
// string cannot hold (Tokenizer.TokenIdsToText returns a string, so the byte would already be U+FFFD).
using System.Text;
using LiteRT.LM.Tokenizer;
using Xunit;

namespace LiteRT.LM.Tests;

public class BufferedStreamingDetokenizerTests
{
    /// <summary>Port of the test's <c>MockTokenizer</c>; builds the UTF-8 bytes of the decoded text like upstream.</summary>
    private sealed class MockTokenizer : Tokenizer.Tokenizer
    {
        private static readonly byte[] Replacement = [0xEF, 0xBF, 0xBD];

        public override TokenizerType TokenizerType => TokenizerType.Unspecified;

        public override int[] TextToTokenIds(string text) => throw LiteRtLmException.Unimplemented("");

        public override int TokenToId(string token) => throw LiteRtLmException.Unimplemented("");

        public override string TokenIdsToText(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens)
        {
            if (tokenIds.IsEmpty) return "";
            var result = new List<byte>();
            void Append(string s) => result.AddRange(Encoding.UTF8.GetBytes(s));
            for (int i = 0; i < tokenIds.Length; i++)
            {
                int id = tokenIds[i];
                if (id == 1) Append("Hello");
                else if (id == 2) Append(" World");
                else if (id == 3) Append("!");
                else if (id == 4)
                {
                    int runLen = 0;
                    while (i + runLen < tokenIds.Length && tokenIds[i + runLen] == 4) runLen++;
                    if (i + runLen < tokenIds.Length && tokenIds[i + runLen] == 5)
                    {
                        Append("🌟");
                        i += runLen; // skip all 4s and the 5
                    }
                    else result.AddRange(Replacement);
                }
                else if (id == 6)
                {
                    // Simulates 3-byte UTF-8 byte-fallback tokens (<0xEF>, <0xBF>, <0xA1> for "￡" U+FFE1, or <0xA6>
                    // for "￦" U+FFE6) whose UTF-8 encoding shares the 2-byte prefix \xef\xbf with U+FFFD.
                    if (i + 2 < tokenIds.Length && tokenIds[i + 1] == 7 && (tokenIds[i + 2] == 8 || tokenIds[i + 2] == 9))
                    {
                        result.AddRange(tokenIds[i + 2] == 8 ? [0xEF, 0xBF, 0xA1] : [0xEF, 0xBF, 0xA6]);
                        i += 2;
                    }
                    else if (i + 1 < tokenIds.Length && tokenIds[i + 1] == 7)
                    {
                        result.AddRange(Replacement);
                        result.AddRange(Replacement);
                        i += 1;
                    }
                    else result.AddRange(Replacement);
                }
                else if (id == 10)
                {
                    // Simulates context-dependent normalization where [10] decodes to "é" (\xc3\xa9) but [10, 11]
                    // decodes to "è!" (\xc3\xa8!), sharing the leading UTF-8 byte 0xC3.
                    if (i + 1 < tokenIds.Length && tokenIds[i + 1] == 11)
                    {
                        result.AddRange([0xC3, 0xA8, (byte)'!']);
                        i += 1;
                    }
                    else result.AddRange([0xC3, 0xA9]);
                }
                else Append(id.ToString());
            }
            return Encoding.UTF8.GetString([.. result]);
        }

        public override IReadOnlyList<string> GetTokens() => [];

        public override int VocabSize => 0;
    }

    private static int[][] Heads(params int[][] heads) => heads;

    /// <summary>The <c>IsOkAndHolds(std::vector&lt;DetokenizedStep&gt;{...})</c> matcher.</summary>
    private static void AssertSteps(DetokenizedStep[] actual, params (string Text, int[] TokenIds)[] expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i].Text, actual[i].Text);
            Assert.Equal(expected[i].TokenIds, actual[i].TokenIds);
        }
    }

    [Fact]
    public void BasicStreaming()
    {
        var detokenizer = new BufferedStreamingDetokenizer(new MockTokenizer(), outputHeads: 1);

        // Step 1: [1] (Hello); nothing decoded before -> release nothing.
        AssertSteps(detokenizer.ProcessStep(Heads([1])), ("", []));
        // Step 2: [2] -> "Hello World"; release "Hello".
        AssertSteps(detokenizer.ProcessStep(Heads([2])), ("Hello", [1]));
        // Step 3: [3] -> "Hello World!"; release " World".
        AssertSteps(detokenizer.ProcessStep(Heads([3])), (" World", [2]));
        // Step 4: Flush -> release "!".
        AssertSteps(detokenizer.Flush(), ("!", [3]));
    }

    [Fact]
    public void IncompleteBpe()
    {
        var detokenizer = new BufferedStreamingDetokenizer(new MockTokenizer(), outputHeads: 1);

        AssertSteps(detokenizer.ProcessStep(Heads([1])), ("", []));
        // Step 2: [4] (incomplete BPE) decodes to "Hello\xef\xbf\xbd"; LCP with "Hello" is "Hello".
        AssertSteps(detokenizer.ProcessStep(Heads([4])), ("Hello", [1]));
        // Step 3: [5] completes 4 to "🌟"; LCP with "Hello" is "Hello" -> release nothing.
        AssertSteps(detokenizer.ProcessStep(Heads([5])), ("", []));
        // Step 4: [3] -> "Hello🌟!"; release "🌟".
        AssertSteps(detokenizer.ProcessStep(Heads([3])), ("🌟", [4, 5]));
        // Step 5: Flush -> release "!".
        AssertSteps(detokenizer.Flush(), ("!", [3]));
    }

    [Fact]
    public void EmojiConsolidation()
    {
        var detokenizer = new BufferedStreamingDetokenizer(new MockTokenizer(), outputHeads: 1);

        AssertSteps(detokenizer.ProcessStep(Heads([1])), ("", []));
        // "Hello\xef\xbf\xbd", trimmed "Hello".
        AssertSteps(detokenizer.ProcessStep(Heads([4])), ("Hello", [1]));
        // "Hello\xef\xbf\xbd\xef\xbf\xbd", trimmed "Hello"; released_len is already 5.
        AssertSteps(detokenizer.ProcessStep(Heads([4])), ("", []));
        // "Hello🌟"; LCP(Hello, Hello🌟) = 5.
        AssertSteps(detokenizer.ProcessStep(Heads([5])), ("", []));
        // "Hello🌟!"; LCP(Hello🌟, Hello🌟!) = 9.
        AssertSteps(detokenizer.ProcessStep(Heads([3])), ("🌟", [4, 4, 5]));
        AssertSteps(detokenizer.Flush(), ("!", [3]));
    }

    [Fact]
    public void BatchStreaming()
    {
        var detokenizer = new BufferedStreamingDetokenizer(new MockTokenizer(), outputHeads: 2);

        AssertSteps(detokenizer.ProcessStep(Heads([1], [2])), ("", []), ("", []));
        AssertSteps(detokenizer.ProcessStep(Heads([2], [3])), ("Hello", [1]), (" World", [2]));
        // H0: "Hello World" -> " World"; H1: " World!" -> "!".
        AssertSteps(detokenizer.Flush(), (" World", [2]), ("!", [3]));
    }

    [Fact]
    public void LongStreamingWithPruning()
    {
        // lookback_tokens = 2 triggers pruning early.
        var detokenizer = new BufferedStreamingDetokenizer(new MockTokenizer(), outputHeads: 1, lookbackTokens: 2);

        AssertSteps(detokenizer.ProcessStep(Heads([1])), ("", []));
        AssertSteps(detokenizer.ProcessStep(Heads([2])), ("Hello", [1]));
        AssertSteps(detokenizer.ProcessStep(Heads([3])), (" World", [2]));
        // Pruning triggered as released_token_indices > 2.
        AssertSteps(detokenizer.ProcessStep(Heads([2])), ("!", [3]));
        AssertSteps(detokenizer.ProcessStep(Heads([3])), (" World", [2]));
        AssertSteps(detokenizer.Flush(), ("!", [3]));
    }

    [Fact]
    public void FullwidthCurrencyByteFallbackSharingPrefixWithReplacementChar()
    {
        var detokenizer = new BufferedStreamingDetokenizer(new MockTokenizer(), outputHeads: 1);

        AssertSteps(detokenizer.ProcessStep(Heads([1])), ("", []));
        // First byte-fallback token [6] (<0xEF>) -> "Hello\xef\xbf\xbd", trimmed "Hello".
        AssertSteps(detokenizer.ProcessStep(Heads([6])), ("Hello", [1]));
        // Second byte-fallback token [7] (<0xBF>) -> "Hello" + 2 x U+FFFD.
        AssertSteps(detokenizer.ProcessStep(Heads([7])), ("", []));
        // Third byte-fallback token [8] (<0xA1>) completes "￡" (\xef\xbf\xa1). Must not match the \xef\xbf prefix of
        // U+FFFD and must release nothing yet.
        AssertSteps(detokenizer.ProcessStep(Heads([8])), ("", []));
        // [3] ("!") releases the complete 3-byte "￡".
        AssertSteps(detokenizer.ProcessStep(Heads([3])), ("\uFFE1", [6, 7, 8]));
        AssertSteps(detokenizer.Flush(), ("!", [3]));
    }

    [Fact]
    public void LeadingByteFallbackAtStartOfStream()
    {
        var detokenizer = new BufferedStreamingDetokenizer(new MockTokenizer(), outputHeads: 1);

        // Stream starts directly with byte-fallback tokens [6], [7], [9] for "￦" (\xef\xbf\xa6) followed by [2000].
        AssertSteps(detokenizer.ProcessStep(Heads([6])), ("", []));
        AssertSteps(detokenizer.ProcessStep(Heads([7])), ("", []));
        AssertSteps(detokenizer.ProcessStep(Heads([9])), ("", []));
        AssertSteps(detokenizer.ProcessStep(Heads([2000])), ("\uFFE6", [6, 7, 9]));
        AssertSteps(detokenizer.Flush(), ("2000", [2000]));
    }

    [Fact]
    public void IncompleteBpeDuringLookbackPruning()
    {
        // lookback_tokens = 1 so pruning runs on the step where the first incomplete byte token [6] is appended.
        var detokenizer = new BufferedStreamingDetokenizer(new MockTokenizer(), outputHeads: 1, lookbackTokens: 1);

        AssertSteps(detokenizer.ProcessStep(Heads([1])), ("", []));
        AssertSteps(detokenizer.ProcessStep(Heads([2])), ("Hello", [1]));
        // [6] (incomplete <0xEF>) releases " World"; pruning runs while decoded ends with U+FFFD.
        AssertSteps(detokenizer.ProcessStep(Heads([6])), (" World", [2]));
        AssertSteps(detokenizer.ProcessStep(Heads([7])), ("", []));
        // [8] completes "￡"; must not duplicate text or release partial \xef\xbf.
        AssertSteps(detokenizer.ProcessStep(Heads([8])), ("", []));
        AssertSteps(detokenizer.ProcessStep(Heads([3])), ("\uFFE1", [6, 7, 8]));
        AssertSteps(detokenizer.Flush(), ("!", [3]));
    }

    [Fact]
    public void DivergentMultiByteUtf8PrefixDoesNotSplitCodepoint()
    {
        var detokenizer = new BufferedStreamingDetokenizer(new MockTokenizer(), outputHeads: 1);

        AssertSteps(detokenizer.ProcessStep(Heads([1])), ("", []));
        // [10] -> "Helloé" -> releases "Hello".
        AssertSteps(detokenizer.ProcessStep(Heads([10])), ("Hello", [1]));
        // [11] -> "Helloè!". "é" (\xc3\xa9) and "è" (\xc3\xa8) share the lead byte 0xC3; the LCP must not split the
        // 2-byte character, so nothing is released yet.
        AssertSteps(detokenizer.ProcessStep(Heads([11])), ("", []));
        AssertSteps(detokenizer.Flush(), ("è!", [10, 11]));
    }

    [Fact]
    public void FlushWithTrailingIncompleteBpeEmitsReplacementChar()
    {
        var detokenizer = new BufferedStreamingDetokenizer(new MockTokenizer(), outputHeads: 1);

        AssertSteps(detokenizer.ProcessStep(Heads([1])), ("", []));
        AssertSteps(detokenizer.ProcessStep(Heads([6])), ("Hello", [1]));
        // Flush while [6] is still incomplete -> releases U+FFFD.
        AssertSteps(detokenizer.Flush(), ("\uFFFD", [6]));
    }
}
