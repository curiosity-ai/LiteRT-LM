// Checks the port of llg_test_utils' token env (HfByteTokenizerEnv over Phi-3.5-mini-instruct, n_vocab 35000) against
// the llguidance 1.9.1 wheel's LLTokenizer (tools/golden/make_llguidance_crate_test_data.py), so that the ported crate
// tests run over the same tokens as upstream's.

using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Xunit;

namespace LiteRT.LM.Tests.LLGuidance;

public sealed class LlgTestEnvTests
{
    [Fact]
    public void PhiTokEnvMatchesTheWheel()
    {
        var root = JsonDocument.Parse(File.ReadAllText(LlgTestUtils.GoldenPath("phi35_tok_env.json"))).RootElement;
        var env = LlgTestUtils.GetTokEnv();
        var trie = env.TokTrie;
        Assert.Equal(root.GetProperty("vocab_size").GetInt32(), (int)trie.VocabSize);
        Assert.Equal(root.GetProperty("eos_tokens").EnumerateArray().Select(e => e.GetUInt32()), trie.EosTokens.ToArray());

        using var md5 = IncrementalHash.CreateHash(HashAlgorithmName.MD5);
        for (uint i = 0; i < trie.VocabSize; i++)
        {
            var b = trie.Decode([i]);
            md5.AppendData(BitConverter.GetBytes(b.Length));
            md5.AppendData(b);
            md5.AppendData([trie.IsSpecialToken(i) ? (byte)1 : (byte)0]);
        }
        Assert.Equal(root.GetProperty("token_bytes_md5").GetString(), Convert.ToHexStringLower(md5.GetHashAndReset()));

        var failures = new List<string>();
        foreach (var p in root.GetProperty("probes").EnumerateArray())
        {
            var s = p.GetProperty("s").GetString()!;
            var expected = p.GetProperty("tokens").EnumerateArray().Select(e => e.GetUInt32()).ToArray();
            var actual = env.TokenizeSpecial(s).ToArray();
            if (!expected.SequenceEqual(actual)) failures.Add($"{s}: [{string.Join(",", expected)}] vs [{string.Join(",", actual)}]");
        }
        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }
}
