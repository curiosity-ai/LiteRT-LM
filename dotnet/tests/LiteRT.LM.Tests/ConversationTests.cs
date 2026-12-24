// Port of runtime/conversation/conversation_test.cc.
//
// Upstream drives most cases through a MockSession / MockEngine: the test checks the texts the conversation prefills
// and answers the decodes with canned texts. The port's conversations run on a real Session, so those cases run on an
// engine over ScriptedLlmExecutor (Engine.CreateForTesting): it records the prefilled token ids (compared with the
// tokens of the texts upstream expects) and decodes scripted tokens (the tokens of upstream's canned texts, then the
// stop token). The cases that upstream runs on test_lm.litertlm run on it here too. Upstream's checks of the decode
// config passed to RunDecodeAsync use Conversation.OnDecodeConfigForTesting.
//
// Port notes:
// - A scripted reply streams one token per step, where upstream's mock streams the whole canned text at once, so the
//   streamed chunks are compared after merging consecutive chunks of the same kind (text content or one channel).
// - Upstream's parameters (constrained decoding, prefill_preface_on_init) only matter with a preface or tools; the cases
//   whose behavior depends on them are theories over them, the others run with the defaults.
// - ~Conversation is Dispose. The cases whose MockSession's WaitUntilDone fails (WaitUntilDonePropagatesSessionError, the
//   SendMessage / Create timeouts, the Destroy* cases) run on the engine's ExecutionManager.TimeoutForTesting seam (the
//   waits get the mock's status; the waits, cancellations and the release are recorded).
// - Upstream's mocks call the callbacks of RunPrefillAsync / RunDecodeAsync at will; here the session's tasks run them,
//   and the cases that need a task to be held (cancellations while it runs, the refill's timing) hold the scripted
//   executor's prefill or decode on an event (no sleeps).
//
// Not ported (see to-do.md):
// - SendMessageArrayFails, SendMessageAsyncArrayFails and CountTokens' array message: the port's messages are
//   JsonObjects, so an array message can't be passed.
// - CountTokensWithImage, CountTokensWithImageInPreface, SendMessageWithPrefaceAndImage,
//   FilterChannelContentRewindWithImageInPreface: they need a vision executor (MockEngine's GetVisionExecutorProperties);
//   the fake engine has none (the multimodal goldens cover image prompts and counts).
// - The mock-only refill events of WaitForChannelContentRefillDefersEndOfTurnUntilRefillDone /
//   WaitForChannelContentRefillPropagatesRefillErrors that a real session cannot produce: a refill whose callback ends
//   synchronously inside RunPrefillAsync (kDone, kDependentTaskCancelled), a kFailed state (a failed task reports its
//   error), duplicated kDone events, and a RunPrefillAsync that fails with "Input is empty" (an empty refill is not
//   queued).
// - DefaultEnableRewindingByBackend's GPU_ARTISAN part: the port has no GPU Artisan backend.
using System.Text.Json.Nodes;
using LiteRT;
using LiteRT.LM.Components;
using LiteRT.LM.Components.ConstrainedDecoding;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using LiteRT.LM.Executor;
using LiteRT.LM.Tokenizer;
using Litert.Lm.Proto;
using Xunit;
using Channel = LiteRT.LM.Conversation.Channel;
using ConversationT = LiteRT.LM.Conversation.Conversation;

namespace LiteRT.LM.Tests;

/// <summary>An executor that stands for upstream's MockSession: it records the token ids of every prefill and decodes
/// the scripted tokens (see <see cref="AddReply"/>). With a constrained decoder, the scripted token gets the highest
/// logit and the constraint masks the logits (like FakeLlmExecutor).</summary>
internal sealed class ScriptedLlmExecutor : LlmExecutor
{
    private sealed class Context(int step) : ExecutorProcessedContext
    {
        public int Step { get; } = step;
    }

    private readonly Tokenizer.Tokenizer _tokenizer;
    private readonly int _stopTokenId;
    private readonly Queue<int> _decodeTokens = new();
    private readonly ProcessedTokens _processedTokens = new();
    private LlmExecutorSettings _settings = new() { Backend = Backend.Cpu, MaxNumTokens = 1024 };
    private int _currentStep;
    private int _decodeCalls;
    private int? _lastDecodedToken;

    public ScriptedLlmExecutor(Tokenizer.Tokenizer tokenizer, int stopTokenId)
    {
        _tokenizer = tokenizer;
        _stopTokenId = stopTokenId;
    }

    /// <summary>The token ids of each prefill.</summary>
    public List<int[]> Prefills { get; } = [];

    /// <summary>The executor's context operations, in order: SaveContext(step), RestoreContext(step) and
    /// SetCurrentStep(step) (a rewind to a checkpoint).</summary>
    public List<string> ContextOps { get; } = [];

    /// <summary>Called before each prefill with its number (from 0); it can throw to fail the prefill.</summary>
    public Action<int>? OnPrefill { get; set; }

    /// <summary>Called before each decode step with its number (from 0); it can throw to fail the step.</summary>
    public Action<int>? OnDecode { get; set; }

    /// <summary>Scripts the tokens of <paramref name="text"/> and the stop token as the next decoded tokens.</summary>
    public ScriptedLlmExecutor AddReply(string text)
    {
        foreach (int t in _tokenizer.TextToTokenIds(text)) _decodeTokens.Enqueue(t);
        _decodeTokens.Enqueue(_stopTokenId);
        return this;
    }

    /// <summary>Scripts <paramref name="tokens"/> as the next decoded tokens.</summary>
    public ScriptedLlmExecutor AddTokens(params int[] tokens)
    {
        foreach (int t in tokens) _decodeTokens.Enqueue(t);
        return this;
    }

    public int RemainingDecodeTokens => _decodeTokens.Count;

    /// <summary>Whether to decode the scripted tokens whatever the constrained decoder allows.</summary>
    public bool IgnoreConstraints { get; set; }

    public override string ExecutorBackendName => "ScriptedLlmExecutor";

    public override void Prefill(ExecutorInputs inputs)
    {
        OnPrefill?.Invoke(Prefills.Count);
        Prefills.Add([.. inputs.TokenIds]);
        _processedTokens.AddProcessedTokens(inputs.TokenIds);
        _currentStep += inputs.TokenIds.Length;
        _lastDecodedToken = null;
    }

    public override int[][] Decode(ExecutorDecodeParams decodeParams)
    {
        OnDecode?.Invoke(_decodeCalls++);
        if (_decodeTokens.Count == 0) throw LiteRtLmException.InvalidArgument("No more scripted decode tokens.");
        int token = _decodeTokens.Dequeue();
        if (decodeParams.ConstrainedDecoder is { } constrainedDecoder && !IgnoreConstraints)
        {
            // The last decoded token updates the constraint state, as in FakeLlmExecutor.
            if (_lastDecodedToken is int last) constrainedDecoder.UpdateState([last]);
            int vocabSize = VocabSize;
            var logits = new float[vocabSize];
            Array.Fill(logits, float.MinValue);
            logits[token] = float.MaxValue;
            constrainedDecoder.ProcessLogits(logits, 1, vocabSize);
            int best = 0;
            for (int j = 1; j < vocabSize; ++j)
                if (logits[best] < logits[j]) best = j;
            token = logits[best] > float.MinValue ? best : _stopTokenId;
        }
        _lastDecodedToken = token;
        _processedTokens.AddProcessedTokens([token]);
        _currentStep++;
        return [[token]];
    }

    public override TensorBuffer DecodeLogits(ExecutorInputs inputs) => throw LiteRtLmException.Unimplemented("DecodeLogits");

    public override int VocabSize => _tokenizer.VocabSize;

    public override LlmExecutorSettings Settings => _settings;

    public LlmExecutorSettings GetMutableExecutorSettings() => _settings;

    public override void UpdateExecutorSettings(LlmExecutorSettings executorSettings) => _settings = executorSettings;

    public override int CurrentStep => _currentStep;

    public override void SetCurrentStep(int currentStep)
    {
        ContextOps.Add($"SetCurrentStep({currentStep})");
        _processedTokens.RollBackToStep(currentStep);
        _currentStep = currentStep;
        _lastDecodedToken = null;
    }

    public override ProcessedTokens ProcessedTokens => _processedTokens;

    public override ExecutorProcessedContext CreateNewProcessedContext(uint? loraId) => new Context(0);

    public override ExecutorProcessedContext CloneProcessedContext() => new Context(_currentStep);

    public override RuntimeConfig GetRuntimeConfig() => new();

    public override RuntimeState GetRuntimeState() => new() { CurrentStep = _currentStep };

    public override void UpdateRuntimeState(RuntimeState runtimeState) { }

    public override void RestoreContext(ExecutorProcessedContext? processedContext, RuntimeConfig runtimeConfig, RuntimeState runtimeState) { }

    public override ExecutorProcessedContext SaveContext()
    {
        ContextOps.Add($"SaveContext({_currentStep})");
        return new Context(_currentStep);
    }

    public override void RestoreContext(ExecutorProcessedContext processedContext) =>
        ContextOps.Add($"RestoreContext({((Context)processedContext).Step})");

    public override void UpdateRuntimeConfig(RuntimeConfig runtimeConfig) { }

    public override void Reset()
    {
        _currentStep = 0;
        _processedTokens.RollBackToStep(0);
    }
}

/// <summary>A tokenizer that delegates to another one and fails to encode the texts <see cref="FailOn"/> picks (stands
/// for a session whose RunPrefillAsync fails synchronously).</summary>
internal sealed class FailingTokenizer(Tokenizer.Tokenizer tokenizer) : Tokenizer.Tokenizer
{
    /// <summary>The error to fail <c>TextToTokenIds(text)</c> with, or null.</summary>
    public Func<string, Exception?>? FailOn { get; set; }

    public override TokenizerType TokenizerType => tokenizer.TokenizerType;

    public override int[] TextToTokenIds(string text) => FailOn?.Invoke(text) is { } e ? throw e : tokenizer.TextToTokenIds(text);

    public override int TokenToId(string token) => tokenizer.TokenToId(token);

    public override string TokenIdsToText(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens) => tokenizer.TokenIdsToText(tokenIds, skipSpecialTokens);

    public override IReadOnlyList<string> GetTokens() => tokenizer.GetTokens();

    public override int VocabSize => tokenizer.VocabSize;
}

public class ConversationTests
{
    private static readonly Lazy<SentencePieceTokenizer> SharedTokenizer = new(() =>
        SentencePieceTokenizer.CreateFromFile(Path.Combine(TestData.Root, "runtime", "components", "testdata", "gemma3_sentencepiece.model")));

    private readonly SentencePieceTokenizer _tokenizer = SharedTokenizer.Value;

    private static readonly TimeSpan Timeout = TimeSpan.FromMinutes(2);

    private const int StopTokenId = 1;

    /// <summary>conversation_test's kTestJinjaPromptTemplate.</summary>
    private const string TestJinjaPromptTemplate = """

        {%- for message in messages -%}
          {{- '<start_of_turn>' + message.role + '\n' -}}
          {%- if message.content is string -%}
            {{- message.content + '<end_of_turn>\n' -}}
          {%- else -%}
            {{- message.content[0].text + '<end_of_turn>\n' -}}
          {%- endif -%}
        {%- endfor -%}
        """;

    /// <summary>conversation_test's kTestJinjaToolsPromptTemplate.</summary>
    private const string TestJinjaToolsPromptTemplate = """

        {%- for message in messages -%}
          {{- '<start_of_turn>' + message.role + '\n' -}}
          {%- if message.role == 'tool' -%}
            {%- for item in message.content -%}
              {{- '<tool_response>' + (item.text if item.text is defined else (item.response | string)) + '<end_of_turn>\n' -}}
            {%- endfor -%}
          {%- elif message.content is string -%}
            {{- message.content + '<end_of_turn>\n' -}}
          {%- else -%}
            {{- message.content[0].text + '<end_of_turn>\n' -}}
          {%- endif -%}
        {%- endfor -%}
        """;

    /// <summary>The prompt template of the thinking cases: a system turn that says whether thinking is enabled.</summary>
    private const string ThinkingPromptTemplate = """

        {%- if enable_thinking -%}
        <start_of_turn>system
        Thinking enabled.<end_of_turn>
        {% else %}
        <start_of_turn>system
        Thinking disabled.<end_of_turn>
        {%- endif -%}
        {%- for message in messages -%}
          {{- '<start_of_turn>' + message.role + '\n' -}}
          {%- if message.content is string -%}
            {{- message.content + '<end_of_turn>\n' -}}
          {%- else -%}
            {{- message.content[0].text + '<end_of_turn>\n' -}}
          {%- endif -%}
        {%- endfor -%}
        """;

    /// <summary>kTestJinjaPromptTemplate with the assistant generation prompt.</summary>
    private const string PromptTemplateWithGenerationPrompt = """

        {%- for message in messages -%}
          {{- '<start_of_turn>' + message.role + '\n' -}}
          {%- if message.content is string -%}
            {{- message.content + '<end_of_turn>\n' -}}
          {%- else -%}
            {{- message.content[0].text + '<end_of_turn>\n' -}}
          {%- endif -%}
        {%- endfor -%}
        {%- if add_generation_prompt -%}
          {{- '<start_of_turn>assistant\n' -}}
        {%- endif -%}
        """;

    private static readonly Channel ChannelThought = new("thought", "<|channel>thought\n", "<channel|>");

    private static string ReadTestdata(string name) => File.ReadAllText(Path.Combine(TestData.Root, "runtime", "components", "testdata", name));

    public static TheoryData<bool, bool> TestParams() => new() { { true, true }, { true, false }, { false, true }, { false, false } };

    /// <summary>The fixture's session_config_: start token 0, stop token 1.</summary>
    private static SessionConfig CreateSessionConfig()
    {
        var config = SessionConfig.CreateDefault();
        config.StartTokenId = 0;
        config.StopTokenIds.Add([StopTokenId]);
        return config;
    }

    private ScriptedLlmExecutor CreateExecutor() => new(_tokenizer, StopTokenId);

    /// <summary>The fixture's mock conversation config: session_config_ with a Gemma 3 model type (here: the Gemma 3
    /// data processor) and <paramref name="template"/>.</summary>
    private static ConversationConfig CreateConfig(string template = TestJinjaPromptTemplate) => new()
    {
        SessionConfig = CreateSessionConfig(),
        OverwriteProcessorConfig = new Gemma3DataProcessorConfig(),
        OverwritePromptTemplate = new PromptTemplate(template),
    };

    private Engine.Engine CreateFakeEngine(ScriptedLlmExecutor executor, EngineSettings? settings = null, Tokenizer.Tokenizer? tokenizer = null) =>
        Engine.Engine.CreateForTesting(tokenizer ?? _tokenizer, executor, settings);

    private ConversationT CreateConversation(ScriptedLlmExecutor executor, ConversationConfig? config = null, EngineSettings? settings = null,
        Tokenizer.Tokenizer? tokenizer = null) =>
        ConversationT.Create(CreateFakeEngine(executor, settings, tokenizer), config ?? CreateConfig());

    /// <summary>An engine on test_lm.litertlm (upstream's kTestLlmPath) with <paramref name="maxNumTokens"/>.</summary>
    private static Engine.Engine CreateTestLmEngine(int maxNumTokens, BenchmarkParams? benchmarkParams = null) =>
        Engine.Engine.Create(new EngineSettings { ModelPath = TestData.Runtime("test_lm.litertlm"), MaxNumTokens = maxNumTokens, BenchmarkParams = benchmarkParams });

    private static JsonObject User(string content) => new() { ["role"] = "user", ["content"] = content };

    private static JsonObject Message(string role, string content) => new() { ["role"] = role, ["content"] = content };

    private static JsonObject AssistantText(string text) => new()
    {
        ["role"] = "assistant",
        ["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = text }),
    };

    private static JsonObject Parse(string json) => (JsonObject)JsonNode.Parse(json)!;

    private static JsonObject WithoutEndOfTurnFields(JsonObject message)
    {
        var copy = (JsonObject)message.DeepClone();
        copy.Remove(EndOfTurn.FinishReasonKey);
        copy.Remove(EndOfTurn.ExecutorStatsKey);
        return copy;
    }

    private static string Text(JsonObject reply) => string.Concat(((JsonArray)reply["content"]!).Select(i => (string?)i!["text"] ?? ""));

    private static void AssertJson(JsonNode? expected, JsonNode? actual) =>
        Assert.True(JsonNode.DeepEquals(expected, actual), $"Expected: {expected?.ToJsonString()}\nActual:   {actual?.ToJsonString()}");

    private static void AssertHistory(ConversationT conversation, params JsonObject[] expected)
    {
        Assert.Equal(expected.Length, conversation.History.Count);
        for (int i = 0; i < expected.Length; i++) AssertJson(expected[i], conversation.History[i]);
    }

    private static void AssertStatus(Exception e, StatusCode code, string? substring = null)
    {
        var l = Assert.IsAssignableFrom<LiteRtLmException>(e);
        Assert.Equal(code, l.Code);
        if (substring is not null) Assert.Contains(substring, l.Message);
    }

    /// <summary>The tokens of a prefill without the session's BOS token.</summary>
    private static int[] WithoutBos(int[] tokens) => tokens.Length > 0 && tokens[0] == 0 ? tokens[1..] : tokens;

    /// <summary>Asserts that the executor's prefills are, in order, the tokens of <paramref name="expected"/> (upstream's
    /// RunPrefillAsync / RunPrefill expectations on the raw text).</summary>
    private void AssertPrefills(ScriptedLlmExecutor executor, params string[] expected)
    {
        var actual = executor.Prefills.Select(p => _tokenizer.TokenIdsToText(WithoutBos(p), skipSpecialTokens: false)).ToList();
        Assert.True(expected.Length == executor.Prefills.Count, $"Expected {expected.Length} prefills, got {executor.Prefills.Count}: {string.Join(" | ", actual)}");
        for (int i = 0; i < expected.Length; i++)
            Assert.True(_tokenizer.TextToTokenIds(expected[i]).SequenceEqual(WithoutBos(executor.Prefills[i])),
                $"Prefill {i}: expected {expected[i]}\nactual   {actual[i]}");
    }

    /// <summary>The prefilled text of prefill <paramref name="index"/>.</summary>
    private string PrefilledText(ScriptedLlmExecutor executor, int index) =>
        _tokenizer.TokenIdsToText(WithoutBos(executor.Prefills[index]), skipSpecialTokens: false);

    /// <summary>The streamed chunks with consecutive chunks of the same kind (text content, or one channel) merged.</summary>
    private static List<JsonObject> Coalesce(IEnumerable<JsonObject> chunks)
    {
        var merged = new List<JsonObject>();
        foreach (var chunk in chunks)
        {
            var last = merged.Count > 0 ? merged[^1] : null;
            if (chunk["channels"] is JsonObject channels && channels.Count == 1 && last?["channels"] is JsonObject lastChannels &&
                lastChannels.Count == 1 && lastChannels.First().Key == channels.First().Key)
            {
                string name = channels.First().Key;
                string text = (string)lastChannels[name]! + (string)channels[name]!;
                lastChannels[name] = text;
                if (last.ContainsKey("reasoning_content")) last["reasoning_content"] = text;
                continue;
            }
            if (chunk["content"] is JsonArray content && content.Count == 1 && !chunk.ContainsKey("tool_calls") &&
                last?["content"] is JsonArray lastContent && lastContent.Count == 1 && !last.ContainsKey("tool_calls"))
            {
                lastContent[0]!["text"] = (string)lastContent[0]!["text"]! + (string)content[0]!["text"]!;
                continue;
            }
            merged.Add((JsonObject)chunk.DeepClone());
        }
        return merged;
    }

    // ---- ConversationConfigTest ----

    [Fact]
    public void ConfigCreateDefault()
    {
        using var engine = CreateTestLmEngine(10);
        var config = ConversationConfig.CreateDefault(engine);
        Assert.NotNull(ConversationT.Create(engine, config));
    }

    [Fact]
    public void ConfigStressCreateDelete()
    {
        using var engine = CreateTestLmEngine(10);
        var config = ConversationConfig.CreateDefault(engine);
        for (int i = 0; i < 50; ++i)
        {
            var conversation = ConversationT.Create(engine, config);
            var message = conversation.SendMessage(User("Hello world!"));
            Assert.Equal("assistant", (string?)message["role"]);
            var content = Assert.IsType<JsonArray>(message["content"]);
            Assert.NotEmpty(content);
            Assert.Equal("text", (string?)content[0]!["type"]);
            Assert.False(string.IsNullOrEmpty((string?)content[0]!["text"]));
            conversation.Dispose();
        }
    }

    [Fact]
    public void ConfigCreateDefaultWithOverwritePromptTemplate()
    {
        using var engine = CreateTestLmEngine(10);
        var config = new ConversationConfig { OverwritePromptTemplate = new PromptTemplate("Hello world!") }.Build(engine);
        Assert.Equal("Hello world!", config.ResolvedPromptTemplate.TemplateSource);
        Assert.True(string.IsNullOrEmpty(config.ResolvedSessionConfig.PromptTemplates?.User?.Prefix));
    }

    [Fact]
    public void ConfigCreateWithBuilder()
    {
        // Port note: the port's SessionConfig has no LlmModelType (upstream's Gemma 3n model type selects the data
        // processor, OverwriteProcessorConfig in the port).
        using var engine = CreateTestLmEngine(10);
        var config = new ConversationConfig
        {
            OverwriteProcessorConfig = new Gemma3DataProcessorConfig(),
            Preface = new JsonPreface { Messages = new JsonArray(Message("system", "You are a helpful assistant.")) },
        }.Build(engine);
        AssertJson(new JsonArray(Message("system", "You are a helpful assistant.")), config.ResolvedPreface.Messages);
        Assert.IsType<Gemma3DataProcessorConfig>(config.ResolvedProcessorConfig);
        Assert.True(string.IsNullOrEmpty(config.ResolvedSessionConfig.PromptTemplates?.User?.Prefix));
        Assert.NotNull(ConversationT.Create(engine, config));
    }

    [Fact]
    public void ConfigRejectsInvalidJsonPrefaceFields()
    {
        using var engine = CreateTestLmEngine(10);
        void Rejects(JsonPreface preface, string field) =>
            AssertStatus(Assert.Throws<LiteRtLmException>(() => new ConversationConfig { Preface = preface }.Build(engine)), StatusCode.InvalidArgument, field);
        // An object instead of an array of message objects.
        Rejects(new JsonPreface { Messages = Message("system", "Be concise.") }, "JsonPreface.messages");
        Rejects(new JsonPreface { Messages = new JsonArray("bad") }, "JsonPreface.messages");
        Rejects(new JsonPreface { Tools = new JsonObject { ["a"] = 1 } }, "JsonPreface.tools");
        Rejects(new JsonPreface { ExtraContext = new JsonArray("bad") }, "JsonPreface.extra_context");
    }

    [Fact]
    public void ConfigFilterChannelContentFromKvCache()
    {
        using var engine = CreateTestLmEngine(10);
        var config = new ConversationConfig { FilterChannelContentFromKvCache = true }.Build(engine);
        Assert.True(config.ResolvedFilterChannelContentFromKvCache);
        Assert.False(config.WaitForChannelContentRefill);
        var waitConfig = new ConversationConfig { FilterChannelContentFromKvCache = true, WaitForChannelContentRefill = true }.Build(engine);
        Assert.True(waitConfig.WaitForChannelContentRefill);
    }

    [Fact]
    public void ConfigFilterChannelContentFromKvCacheOnNpu()
    {
        // The NPU executor restores its ring buffer KV cache from a context saved with SaveContext (the NPU default), so
        // channel content is filtered from the KV cache on NPU too. An NPU engine can't be created on host: the fake
        // engine has the NPU backend instead.
        var engine = CreateFakeEngine(CreateExecutor(), new EngineSettings { Backend = Backend.Npu });
        var config = new ConversationConfig
        {
            SessionConfig = CreateSessionConfig(),
            OverwriteProcessorConfig = new Gemma3DataProcessorConfig(),
            OverwritePromptTemplate = new PromptTemplate(TestJinjaPromptTemplate),
            FilterChannelContentFromKvCache = true,
        }.Build(engine);
        Assert.True(config.ResolvedFilterChannelContentFromKvCache);
        Assert.False(config.ResolvedEnableRewinding);
    }

    [Fact]
    public void ConfigOverwritePromptTemplate()
    {
        using var engine = CreateTestLmEngine(10);
        var config = new ConversationConfig { OverwritePromptTemplate = new PromptTemplate("overwrite template") }.Build(engine);
        Assert.Equal("overwrite template", config.ResolvedPromptTemplate.TemplateSource);
    }

    [Fact]
    public void ConfigDefaultEnableRewindingByBackend()
    {
        // CPU, GPU and NPU default to enable_rewinding = false (SaveContext / RestoreContext), while respecting an explicit
        // EnableRewinding = true.
        foreach (var backend in new[] { Backend.Cpu, Backend.Gpu, Backend.Npu })
        {
            var engine = CreateFakeEngine(CreateExecutor(), new EngineSettings { Backend = backend });
            var defaultConfig = CreateConfig().Build(engine);
            Assert.False(defaultConfig.ResolvedEnableRewinding);
            var overridden = CreateConfig();
            overridden.EnableRewinding = true;
            Assert.True(overridden.Build(engine).ResolvedEnableRewinding);
        }
    }

    // ---- ConversationTest on test_lm ----

    private static ConversationConfig TestLmConfig(bool constrained, bool prefillOnInit, JsonPreface? preface = null) => new()
    {
        EnableConstrainedDecoding = constrained,
        PrefillPrefaceOnInit = prefillOnInit,
        Preface = preface,
    };

    private static JsonPreface SystemPreface() => new() { Messages = new JsonArray(Message("system", "You are a helpful assistant.")) };

    /// <summary>The reply of test_lm (random weights) to "Hello world!" with 10 tokens.</summary>
    private static readonly JsonObject GibberishReply = AssistantText(" spectrophot spectrophot<unused178><unused178><unused178><unused178>");

    [Theory]
    [MemberData(nameof(TestParams))]
    public void SendMessage(bool constrained, bool prefillOnInit)
    {
        using var engine = CreateTestLmEngine(10);
        var conversation = ConversationT.Create(engine, TestLmConfig(constrained, prefillOnInit));
        Assert.Empty(conversation.History);
        var userMessage = User("Hello world!");
        var message = conversation.SendMessage(userMessage);
        // The expected message is just some gibberish text, because the test LLM has random weights.
        AssertJson(GibberishReply, WithoutEndOfTurnFields(message));
        AssertHistory(conversation, userMessage, GibberishReply);
    }

    [Fact]
    public void CountTokens()
    {
        using var engine = CreateTestLmEngine(50);
        var conversation = ConversationT.Create(engine, TestLmConfig(false, false));
        // An empty list counts 0 tokens.
        Assert.Equal(0, conversation.CountTokens([]));
        var userMessage = User("Hello");
        int tokens = conversation.CountTokens([userMessage]);
        Assert.True(tokens > 0);
        // A multi-message list counts more tokens than a single message.
        JsonObject[] multiMessages = [User("Hello"), Message("model", "Hi"), User("How are you?")];
        int multiTokens = conversation.CountTokens(multiMessages);
        Assert.True(multiTokens > tokens);
        // CountTokens did not change the conversation or prefill the session.
        Assert.Equal(0, conversation.GetTokenCount());
        Assert.Empty(conversation.History);
        // Multi-turn history: count prospective next turns after a first turn.
        conversation.SendMessage(userMessage);
        int nextTokens = conversation.CountTokens([User("Next question")]);
        Assert.True(nextTokens > 0);
        Assert.True(conversation.CountTokens(multiMessages) > nextTokens);
    }

    [Theory]
    [MemberData(nameof(TestParams))]
    public void CountTokensWithPreface(bool constrained, bool prefillOnInit)
    {
        using var engine = CreateTestLmEngine(50);
        var conversation = ConversationT.Create(engine, TestLmConfig(constrained, prefillOnInit, SystemPreface()));
        Assert.True(conversation.CountTokens([User("Hello")]) > 0);
        // With prefill_preface_on_init, the preface was prefilled on init, so CountTokens only counts the user turn;
        // without it, CountTokens includes the preface on turn 1.
        if (prefillOnInit) Assert.True(conversation.GetTokenCount() > 0);
        else Assert.Equal(0, conversation.GetTokenCount());
    }

    [Fact]
    public void CountTokensVisualTokenBudgetExceedingEngineSettingFails()
    {
        var conversation = CreateConversation(CreateExecutor(), CreateConfig("{{ prompt }}"), new EngineSettings { MaxVisionTokensPerImage = 200 });
        var e = Assert.Throws<LiteRtLmException>(() =>
            conversation.CountTokens([User("Hello")], new OptionalArgs { Args = new DataProcessorArguments { VisualTokenBudget = 300 } }));
        AssertStatus(e, StatusCode.InvalidArgument, "Visual token budget (300) cannot be larger than the engine's max vision tokens per image (200).");
    }

    [Fact]
    public void SendMessageVisualTokenBudgetExceedingEngineSettingFails()
    {
        var conversation = CreateConversation(CreateExecutor(), CreateConfig("{{ prompt }}"), new EngineSettings { MaxVisionTokensPerImage = 200 });
        var e = Assert.Throws<LiteRtLmException>(() =>
            conversation.SendMessage(User("Hello"), new OptionalArgs { Args = new DataProcessorArguments { VisualTokenBudget = 300 } }));
        AssertStatus(e, StatusCode.InvalidArgument, "Visual token budget (300) cannot be larger than the engine's max vision tokens per image (200).");
    }

    [Fact]
    public void GetTokenCount()
    {
        using var engine = CreateTestLmEngine(20);
        var conversation = ConversationT.Create(engine, TestLmConfig(false, false));
        Assert.Equal(0, conversation.GetTokenCount());
        conversation.SendMessage(User("Hello"));
        Assert.Equal(20, conversation.GetTokenCount());
    }

    [Theory]
    [MemberData(nameof(TestParams))]
    public void GetTokenCountWithPreface(bool constrained, bool prefillOnInit)
    {
        using var engine = CreateTestLmEngine(50);
        var conversation = ConversationT.Create(engine, TestLmConfig(constrained, prefillOnInit, SystemPreface()));
        Assert.Equal(prefillOnInit ? 7 : 0, conversation.GetTokenCount());
        conversation.SendMessage(User("Hello"));
        Assert.Equal(50, conversation.GetTokenCount());
    }

    [Fact]
    public void SendMessageWhenContextIsFullFails()
    {
        using var engine = CreateTestLmEngine(20);
        var conversation = ConversationT.Create(engine, TestLmConfig(false, false));
        // The first turn decodes until the context window is full.
        var userMessage = User("Hello");
        conversation.SendMessage(userMessage);
        Assert.Equal(20, conversation.GetTokenCount());
        Assert.Equal(2, conversation.History.Count);
        // The next turn does not fit anymore. It must fail instead of returning an empty response, and must not be added
        // to the history.
        var e = Assert.Throws<ContextLimitReachedException>(() => conversation.SendMessage(userMessage));
        Assert.Equal(StatusCode.ResourceExhausted, e.Code);
        Assert.True(ExecutorUtils.IsContextLimitReachedError(e));
        Assert.Equal(20, conversation.GetTokenCount());
        Assert.Equal(2, conversation.History.Count);
    }

    [Fact]
    public void SendMessageNotFittingInContextFails()
    {
        const int maxNumTokens = 30;
        using var engine = CreateTestLmEngine(maxNumTokens);
        var conversation = ConversationT.Create(engine, TestLmConfig(false, false));
        // The first turn ends before the context window is full.
        var userMessage = User("Hello");
        conversation.SendMessage(userMessage, new OptionalArgs { MaxOutputTokens = 2 });
        int tokensAfterFirstTurn = conversation.GetTokenCount();
        Assert.True(tokensAfterFirstTurn < maxNumTokens);
        Assert.Equal(2, conversation.History.Count);
        // The next message fits in an empty context window, but not in the space left.
        string longText = "Hello";
        var longMessage = User(longText);
        int longMessageTokens = conversation.CountTokens([longMessage]);
        while (tokensAfterFirstTurn + longMessageTokens <= maxNumTokens)
        {
            longText += " Hello";
            longMessage = User(longText);
            longMessageTokens = conversation.CountTokens([longMessage]);
        }
        Assert.True(longMessageTokens < maxNumTokens);
        // The message must be rejected instead of being written past the context window, and must not be added to the
        // history.
        var e = Assert.Throws<ContextLimitReachedException>(() => conversation.SendMessage(longMessage));
        Assert.Equal(StatusCode.ResourceExhausted, e.Code);
        Assert.Equal(tokensAfterFirstTurn, conversation.GetTokenCount());
        Assert.Equal(2, conversation.History.Count);
        // The rejected message must not keep the next message from running.
        conversation.SendMessage(userMessage, new OptionalArgs { MaxOutputTokens = 2 });
        Assert.Equal(4, conversation.History.Count);
    }

    [Fact]
    public void SendMessageGemma3Template()
    {
        using var engine = CreateTestLmEngine(20);
        var config = TestLmConfig(false, false);
        config.OverwritePromptTemplate = new PromptTemplate(ReadTestdata("google-gemma-3-1b-it.jinja"));
        var conversation = ConversationT.Create(engine, config);
        Assert.Empty(conversation.History);
        Assert.NotNull(conversation.SendMessage(User("Hello world!")));
    }

    [Theory]
    [MemberData(nameof(TestParams))]
    public void SendMessageWithPreface(bool constrained, bool prefillOnInit)
    {
        using var engine = CreateTestLmEngine(15);
        var conversation = ConversationT.Create(engine, TestLmConfig(constrained, prefillOnInit, SystemPreface()));
        var message = conversation.SendMessage(User("Hello world!"));
        // The expected message is just some gibberish text, because the test LLM has random weights.
        AssertJson(AssistantText("debugElementdebugElementdebugElementdebugElementdebugElement"), WithoutEndOfTurnFields(message));
    }

    [Fact]
    public async Task SendMessageAsync()
    {
        using var engine = CreateTestLmEngine(10);
        var conversation = ConversationT.Create(engine, TestLmConfig(false, false));
        var userMessage = User("Hello world!");
        var chunks = new List<JsonObject>();
        await foreach (var m in conversation.SendMessageStreamAsync(userMessage)) chunks.Add(m);
        Assert.True(EndOfTurn.IsEndOfTurnMessage(chunks[^1]));
        Assert.Equal(Text(GibberishReply), string.Concat(chunks.SkipLast(1).Select(Text)));
        AssertHistory(conversation, userMessage, GibberishReply);
    }

    [Fact]
    public async Task SendMessageAsyncGettersInsideCallbackDoNotDeadlock()
    {
        // Clients call GetBenchmarkInfo() on the first streamed token and GetTokenCount() / GetBenchmarkInfo() on the
        // end of the turn, from inside the stream: those getters must not wait for the session to become idle.
        using var engine = CreateTestLmEngine(10, new BenchmarkParams());
        var conversation = ConversationT.Create(engine, TestLmConfig(false, false));
        int numStreamedMessages = 0;
        await foreach (var m in conversation.SendMessageStreamAsync(User("Hello world!")).WithCancellation(new CancellationTokenSource(Timeout).Token))
        {
            if (EndOfTurn.IsEndOfTurnMessage(m))
            {
                _ = conversation.GetTokenCount();
                _ = conversation.GetBenchmarkInfo();
                continue;
            }
            ++numStreamedMessages;
            _ = conversation.GetBenchmarkInfo();
        }
        Assert.True(numStreamedMessages > 0);
        engine.WaitUntilDone(Timeout);
        Assert.True(conversation.GetTokenCount() > 0);
    }

    [Fact]
    public void AccessHistory()
    {
        using var engine = CreateTestLmEngine(10);
        var conversation = ConversationT.Create(engine);
        conversation.SendMessage(User("Hello world!"));
        var history = conversation.History.ToList();
        Assert.Equal(2, history.Count);
        AssertJson(GibberishReply, history[^1]);
        // Access the history with a visitor, and copy the last message only.
        JsonObject? lastMessage = null;
        conversation.AccessHistory(historyView => lastMessage = historyView[^1]);
        AssertJson(GibberishReply, lastMessage);
    }

    [Fact]
    public void RunTextScoring()
    {
        // Upstream checks that the conversation scores on a clone of its session (a mock): here the scores match the
        // session's own scoring after the same turn, and the conversation is left as it was.
        using var engine = CreateTestLmEngine(64);
        var conversation = ConversationT.Create(engine, TestLmConfig(false, false));
        conversation.SendMessage(User("Hello world!"), new OptionalArgs { MaxOutputTokens = 4 });
        int tokens = conversation.GetTokenCount();
        var response = conversation.RunTextScoring(["I am good."]);
        Assert.Single(response.Scores);
        Assert.Equal(tokens, conversation.GetTokenCount());
        Assert.Equal(2, conversation.History.Count);
        var expected = conversation.Session.Clone().RunTextScoring(["I am good."], storeTokenLengths: true);
        Assert.Equal(expected.Scores[0], response.Scores[0]);
        // Async scoring.
        StatusOr<Responses>? result = null;
        conversation.RunTextScoringAsync(["I am good."], r =>
        {
            if (!r.Ok || TaskStates.IsTaskEndState(r.Value.TaskState)) result = r;
        });
        Assert.NotNull(result);
        Assert.Equal(response.Scores[0], result.Value.Value.Scores[0]);
        Assert.Equal(tokens, conversation.GetTokenCount());
    }

    [Theory]
    [MemberData(nameof(TestParams))]
    public void Clone(bool constrained, bool prefillOnInit)
    {
        using var engine = CreateTestLmEngine(64);
        var conversation = ConversationT.Create(engine, TestLmConfig(constrained, prefillOnInit));
        var userMessage = User("Hello");
        conversation.SendMessage(userMessage, new OptionalArgs { MaxOutputTokens = 4 });
        var cloned = conversation.Clone();
        Assert.Equal(2, cloned.History.Count);
        AssertJson(userMessage, cloned.History[0]);
        // A message sent in the clone uses the cloned session and leaves the original conversation as it was.
        int tokens = conversation.GetTokenCount();
        cloned.SendMessage(User("How are you?"), new OptionalArgs { MaxOutputTokens = 4 });
        Assert.Equal(2, conversation.History.Count);
        Assert.Equal(4, cloned.History.Count);
        Assert.Equal(tokens, conversation.GetTokenCount());
        Assert.True(cloned.GetTokenCount() > tokens);
    }

    [Fact]
    public void CloneWithThinkingConfig()
    {
        // The clone keeps the thinking config, the thought channel parsing and its filtering from the KV cache.
        const int thinkingBudget = 64;
        var channels = new List<Channel> { new("thought", "<|thought_start|>", "<|thought_end|>") };
        using var engine = CreateTestLmEngine(64);
        var conversation = ConversationT.Create(engine, new ConversationConfig
        {
            OverwritePromptTemplate = new PromptTemplate(ThinkingPromptTemplate),
            Channels = channels,
            ThinkingConfig = new ThinkingConfig(true, thinkingBudget),
        });
        var decodeConfigs = new List<DecodeConfig>();
        conversation.OnDecodeConfigForTesting = decodeConfigs.Add;
        conversation.SendMessage(User("Hello"), new OptionalArgs { MaxOutputTokens = 4 });
        var cloned = conversation.Clone();
        cloned.OnDecodeConfigForTesting = decodeConfigs.Add;
        Assert.Equal(2, cloned.History.Count);
        cloned.SendMessage(User("Follow up"), new OptionalArgs { MaxOutputTokens = 4 });
        Assert.Equal(2, decodeConfigs.Count);
        foreach (var decodeConfig in decodeConfigs)
        {
            Assert.Equal(thinkingBudget, decodeConfig.ThinkingTokenBudget);
            Assert.Equal(engine.Tokenizer.TextToTokenIds("<|thought_start|>"), decodeConfig.ThinkingStartTokenIds);
            Assert.Equal(engine.Tokenizer.TextToTokenIds("<|thought_end|>"), decodeConfig.ThinkingEndTokenIds);
        }
        Assert.Equal(2, conversation.History.Count);
        Assert.Equal(4, cloned.History.Count);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task CancelProcessWithBenchmarkInfo(bool useBenchmarkInfo)
    {
        using var engine = CreateTestLmEngine(0, useBenchmarkInfo ? new BenchmarkParams() : null);
        var conversation = ConversationT.Create(engine);
        // Cancels on the first streamed chunk: the stream's backpressure holds the decoder until the chunk is read.
        var e = await Assert.ThrowsAnyAsync<LiteRtLmException>(async () =>
        {
            await foreach (var _ in conversation.SendMessageStreamAsync(User("Hello world!"), new OptionalArgs { MaxOutputTokens = 128 }))
                conversation.CancelProcess();
        });
        Assert.Equal(StatusCode.Cancelled, e.Code);
        // The history is empty after the cancellation.
        Assert.Empty(conversation.History);
    }

    [Fact]
    public async Task WaitForChannelContentRefillGetTokenCountAndCancelGroup()
    {
        // ConversationAsyncLifecycleTest: with wait_for_channel_content_refill, the token count at the end of the turn
        // includes the refill, and cancelling the turn's group from there neither cancels the refill nor the next turn.
        const string openThoughtTemplate = "{%- for m in messages -%}<start_of_turn>{{ m.role }}\n" +
            "{%- if m.content is string -%}{{ m.content }}{%- else -%}{%- for i in m.content -%}{{ i.text }}{%- endfor -%}" +
            "{%- endif -%}<end_of_turn>\n{%- endfor -%}{%- if add_generation_prompt -%}<start_of_turn>assistant\n<|channel>thought\n{% endif %}";
        using var engine = CreateTestLmEngine(128);
        var conversation = ConversationT.Create(engine, new ConversationConfig
        {
            OverwritePromptTemplate = new PromptTemplate(openThoughtTemplate),
            FilterChannelContentFromKvCache = true,
            WaitForChannelContentRefill = true,
            Channels = [ChannelThought],
        });
        var userMessage = User("Hello world!");
        using var done = new ManualResetEventSlim();
        int? callbackTokens = null;
        Exception? error = null;
        conversation.SendMessageAsync(userMessage, m =>
        {
            if (!m.Ok) error ??= m.Error;
            if ((!m.Ok || EndOfTurn.IsEndOfTurnMessage(m.Value)) && !done.IsSet)
            {
                callbackTokens = conversation.GetTokenCount();
                conversation.CancelGroup("turn1");
                done.Set();
            }
        }, new OptionalArgs { MaxOutputTokens = 8, TaskGroupId = "turn1" });
        Assert.True(done.Wait(Timeout));
        Assert.Null(error);
        conversation.WaitUntilDone();
        var history = conversation.History;
        Assert.True(history.Count >= 2);
        Assert.True(history[^1].ContainsKey("channels"));
        int settledTokens = conversation.GetTokenCount();
        Assert.True(settledTokens > 0);
        Assert.Equal(settledTokens, callbackTokens);
        conversation.SendMessage(userMessage, new OptionalArgs { MaxOutputTokens = 8 });
    }

    /// <summary>A turn on <paramref name="conversation"/> that must end with an end-of-turn message.</summary>
    private static void AssertTurnCompletes(ConversationT conversation, JsonObject userMessage)
    {
        bool done = false;
        conversation.SendMessageStream(userMessage, m =>
        {
            if (EndOfTurn.IsEndOfTurnMessage(m)) done = true;
        });
        Assert.True(done);
    }

    /// <summary>A conversation on <paramref name="engine"/> whose turn disposes it in its terminal callback (the
    /// end-of-turn message or an error).</summary>
    private static ConversationT SendAndCloseInTerminalCallback(Engine.Engine engine, ConversationConfig config, JsonObject userMessage)
    {
        var conversation = ConversationT.Create(engine, config);
        using var done = new ManualResetEventSlim();
        Exception? error = null;
        conversation.SendMessageAsync(userMessage, m =>
        {
            if (!m.Ok) error ??= m.Error;
            if (!m.Ok || EndOfTurn.IsEndOfTurnMessage(m.Value))
            {
                conversation.Dispose();
                done.Set();
            }
        });
        Assert.True(done.Wait(Timeout));
        Assert.Null(error);
        Assert.True(conversation.Session.IsClosed);
        return conversation;
    }

    /// <summary>ConversationAsyncLifecycleTest's Close*InTerminalCallback cases: the conversation is disposed in its
    /// terminal callback, and the next conversation on the engine completes its turn. Port additions: the same in the
    /// end-of-turn chunk of a synchronous stream and by the consumer of an asynchronous one.</summary>
    private static async Task CloseConversationInTerminalCallback(Engine.Engine engine, ConversationConfig config)
    {
        var userMessage = User("Hello world!");

        // Turn 1: a single-use conversation destroyed inside its terminal callback.
        SendAndCloseInTerminalCallback(engine, config, userMessage);

        // Port additions: the end-of-turn chunk of a synchronous stream (whose wait ends when the session is closed), and
        // the consumer of an asynchronous stream when it sees the end-of-turn message.
        var syncConversation = ConversationT.Create(engine, config);
        bool syncDone = false;
        syncConversation.SendMessageStream(userMessage, m =>
        {
            if (!EndOfTurn.IsEndOfTurnMessage(m)) return;
            syncConversation.Dispose();
            syncDone = true;
        });
        Assert.True(syncDone);
        Assert.True(syncConversation.Session.IsClosed);
        var asyncConversation = ConversationT.Create(engine, config);
        bool asyncDone = false;
        await foreach (var m in asyncConversation.SendMessageStreamAsync(userMessage))
        {
            if (!EndOfTurn.IsEndOfTurnMessage(m)) continue;
            asyncConversation.Dispose();
            asyncDone = true;
        }
        Assert.True(asyncDone);
        Assert.True(asyncConversation.Session.IsClosed);

        // Turn 2: a later conversation on the same engine completes normally.
        using var conv2 = ConversationT.Create(engine, config);
        AssertTurnCompletes(conv2, userMessage);
    }

    [Fact]
    public async Task CloseConversationInTerminalCallbackDoesNotBlockNextTurn()
    {
        using var engine = CreateTestLmEngine(10);
        await CloseConversationInTerminalCallback(engine, ConversationConfig.CreateDefault(engine));
    }

    [Fact]
    public async Task CloseConversationInTerminalCallbackWithChannelFilteringDoesNotDeadlock()
    {
        const string promptTemplateWithOpenChannel = """

            {%- for message in messages -%}
              {{- '<start_of_turn>' + message.role + '\n' -}}
              {%- if message.content is string -%}
                {{- message.content -}}
              {%- else -%}
                {%- for item in message.content -%}
                  {{- item.text -}}
                {%- endfor -%}
              {%- endif -%}
              {{- '<end_of_turn>\n' -}}
            {%- endfor -%}
            {%- if add_generation_prompt -%}
              {{- '<start_of_turn>assistant\n<|channel>thought\n' -}}
            {%- endif -%}
            """;
        using var engine = CreateTestLmEngine(32);
        // Closing the conversation inside the terminal callback with filter_channel_content_from_kv_cache (whose refill
        // runs right before the end-of-turn message) must not deadlock.
        var config = new ConversationConfig
        {
            OverwritePromptTemplate = new PromptTemplate(promptTemplateWithOpenChannel),
            FilterChannelContentFromKvCache = true,
            Channels = [ChannelThought],
        }.Build(engine);
        await CloseConversationInTerminalCallback(engine, config);
    }

    [Fact]
    public void CloseConversationInDependentCancelledCallbackDoesNotDeadlock()
    {
        using var engine = CreateTestLmEngine(15);
        var config = ConversationConfig.CreateDefault(engine);
        var conv1 = ConversationT.Create(engine, config);
        using var firstChunkReceived = new ManualResetEventSlim();
        using var dependentTurnQueuedAndCancelled = new ManualResetEventSlim();
        using var conv1Closed = new ManualResetEventSlim();
        var userMessage = User("Hello world!");

        conv1.SendMessageAsync(userMessage, m =>
        {
            if (m.Ok && !EndOfTurn.IsEndOfTurnMessage(m.Value) && !firstChunkReceived.IsSet)
            {
                firstChunkReceived.Set();
                Assert.True(dependentTurnQueuedAndCancelled.Wait(Timeout));
            }
        });

        // Wait until the first turn's decode task is actively running, then queue a dependent turn and cancel the session
        // from this thread so that FinishTask cascades TaskState kDependentTaskCancelled to it.
        Assert.True(firstChunkReceived.Wait(Timeout));
        Exception? dependentError = null;
        conv1.SendMessageAsync(userMessage, m =>
        {
            if (m.Ok) return;
            dependentError = m.Error;
            conv1.Dispose();
            conv1Closed.Set();
        });
        conv1.CancelProcess();
        dependentTurnQueuedAndCancelled.Set();
        Assert.True(conv1Closed.Wait(Timeout));
        AssertStatus(dependentError!, StatusCode.Cancelled);
        Assert.True(conv1.Session.IsClosed);

        // A later conversation on the same engine completes normally.
        using var conv2 = ConversationT.Create(engine, config);
        AssertTurnCompletes(conv2, userMessage);
    }

    [Fact]
    public void ClosingAppendedTurnWithNonStringContentItemTypeDoesNotCrash()
    {
        // ConversationBenchmarkTest: an appended turn closed by a message whose content item type is not a string.
        using var engine = CreateTestLmEngine(128, new BenchmarkParams { NumPrefillTokens = 8, NumDecodeTokens = 4 });
        var conversation = ConversationT.Create(engine, new ConversationConfig
        {
            SessionConfig = SessionConfig.CreateDefault(),
            OverwriteProcessorConfig = new GenericDataProcessorConfig(),
            OverwritePromptTemplate = new PromptTemplate(ReadTestdata("google-gemma-3n-e2b-it-tools-multi-prefill.jinja")),
        });
        var firstChunkResponse = conversation.SendMessage(User("Hello world!"), new OptionalArgs { HasPendingMessage = true });
        AssertJson(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Appended, null), firstChunkResponse);
        var closingResponse = conversation.SendMessage(
            new JsonObject { ["role"] = "user", ["content"] = new JsonArray(new JsonObject { ["type"] = 123 }) },
            new OptionalArgs { HasPendingMessage = false });
        Assert.Equal("assistant", (string?)closingResponse["role"]);
    }

    // ---- ConversationTest on the scripted executor (upstream's MockSession) ----

    [Fact]
    public void SendSingleMessage()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var conversation = CreateConversation(executor);
        var userMessage = User("How are you?");

        var response = conversation.SendMessage(userMessage);

        AssertPrefills(executor, "<start_of_turn>user\nHow are you?<end_of_turn>\n");
        var assistantMessage = AssistantText("I am good.");
        AssertJson(assistantMessage, WithoutEndOfTurnFields(response));
        AssertHistory(conversation, userMessage, assistantMessage);
        // The decode reported no executor stats, so the turn ends with null stats.
        Assert.Equal("stop", (string?)response[EndOfTurn.FinishReasonKey]);
        Assert.True(response.ContainsKey(EndOfTurn.ExecutorStatsKey));
        Assert.Null(response[EndOfTurn.ExecutorStatsKey]);
    }

    [Fact]
    public void SendSingleMessageWithExtraContext()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var conversation = CreateConversation(executor, CreateConfig(ThinkingPromptTemplate));
        var userMessage = User("How are you?");
        var response = conversation.SendMessage(userMessage, new OptionalArgs { ExtraContext = new JsonObject { ["enable_thinking"] = "true" } });
        AssertPrefills(executor, "<start_of_turn>system\nThinking enabled.<end_of_turn>\n<start_of_turn>user\nHow are you?<end_of_turn>\n");
        AssertJson(AssistantText("I am good."), WithoutEndOfTurnFields(response));
        AssertHistory(conversation, userMessage, AssistantText("I am good."));
    }

    [Fact]
    public void SendSingleMessageWithEnableThinkingFromConfig()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var config = CreateConfig(ThinkingPromptTemplate);
        config.ThinkingConfig = new ThinkingConfig(true, -1);
        var conversation = CreateConversation(executor, config);
        var userMessage = User("How are you?");
        var response = conversation.SendMessage(userMessage);
        AssertPrefills(executor, "<start_of_turn>system\nThinking enabled.<end_of_turn>\n<start_of_turn>user\nHow are you?<end_of_turn>\n");
        AssertJson(AssistantText("I am good."), WithoutEndOfTurnFields(response));
        AssertHistory(conversation, userMessage, AssistantText("I am good."));
    }

    [Fact]
    public void SendSingleMessageWithEnableThinkingOverriddenToFalse()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var config = CreateConfig(ThinkingPromptTemplate);
        config.ThinkingConfig = new ThinkingConfig(true, -1);
        var conversation = CreateConversation(executor, config);
        var userMessage = User("How are you?");
        var response = conversation.SendMessage(userMessage, new OptionalArgs { ThinkingConfig = new ThinkingConfig(false, -1) });
        AssertPrefills(executor, "<start_of_turn>system\nThinking disabled.<end_of_turn><start_of_turn>user\nHow are you?<end_of_turn>\n");
        AssertJson(AssistantText("I am good."), WithoutEndOfTurnFields(response));
        AssertHistory(conversation, userMessage, AssistantText("I am good."));
    }

    [Fact]
    public void SendSingleMessageWithThinkingTokenBudgetOneAndLeakingTokens()
    {
        // The model returns the channel start and end, then the content, when the budget is 1.
        var executor = CreateExecutor().AddReply("<|thought_start|><|thought_end|>I am good.");
        // Like upstream's mock session, which ignores the decode config, the executor doesn't apply the thinking budget.
        executor.IgnoreConstraints = true;
        var config = CreateConfig();
        config.Channels = [new Channel("thought", "<|thought_start|>", "<|thought_end|>")];
        var conversation = CreateConversation(executor, config);
        var decodeConfigs = new List<DecodeConfig>();
        conversation.OnDecodeConfigForTesting = decodeConfigs.Add;
        var response = conversation.SendMessage(User("How are you?"), new OptionalArgs { ThinkingConfig = new ThinkingConfig(true, 1) });
        Assert.Equal(1, Assert.Single(decodeConfigs).ThinkingTokenBudget);
        AssertJson(Parse("""
            {
              "role": "assistant",
              "content": [{ "type": "text", "text": "I am good." }],
              "channels": { "thought": "" },
              "reasoning_content": ""
            }
            """), WithoutEndOfTurnFields(response));
        // The prompt, then the reply prefilled again without its channel content.
        Assert.Equal(2, executor.Prefills.Count);
    }

    [Fact]
    public void SendSingleMessageWithEnableThinkingOverriddenToTrue()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var config = CreateConfig(ThinkingPromptTemplate);
        config.ThinkingConfig = new ThinkingConfig(false, 0);
        var conversation = CreateConversation(executor, config);
        var userMessage = User("How are you?");
        var response = conversation.SendMessage(userMessage, new OptionalArgs { ThinkingConfig = new ThinkingConfig(true, -1) });
        AssertPrefills(executor, "<start_of_turn>system\nThinking enabled.<end_of_turn>\n<start_of_turn>user\nHow are you?<end_of_turn>\n");
        AssertJson(AssistantText("I am good."), WithoutEndOfTurnFields(response));
        AssertHistory(conversation, userMessage, AssistantText("I am good."));
    }

    [Fact]
    public void SendSingleMessageWithEnableThinkingFromPreface()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var config = CreateConfig(ThinkingPromptTemplate);
        config.Preface = new JsonPreface { ExtraContext = new JsonObject { ["enable_thinking"] = true } };
        var conversation = CreateConversation(executor, config);
        conversation.SendMessage(User("How are you?"));
        AssertPrefills(executor, "<start_of_turn>system\nThinking enabled.<end_of_turn>\n<start_of_turn>user\nHow are you?<end_of_turn>\n");
    }

    [Fact]
    public void SendSingleMessageWithEnableThinkingFromPrefaceOverriddenToFalse()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var config = CreateConfig(ThinkingPromptTemplate);
        config.Preface = new JsonPreface { ExtraContext = new JsonObject { ["enable_thinking"] = true } };
        config.ThinkingConfig = new ThinkingConfig(false, -1);
        var conversation = CreateConversation(executor, config);
        conversation.SendMessage(User("How are you?"));
        AssertPrefills(executor, "<start_of_turn>system\nThinking disabled.<end_of_turn><start_of_turn>user\nHow are you?<end_of_turn>\n");
    }

    [Fact]
    public void SendSingleMessageWithExtraContextOverwritingPreface()
    {
        const string template = """

            {%- if key1 -%}
            Key1: {{ key1 + "\n"}}
            {%- endif -%}
            {%- if key2 -%}
            Key2: {{ key2 + "\n"}}
            {%- endif -%}
            {%- if key3 -%}
            Key3: {{ key3 + "\n"}}
            {%- endif -%}
            {%- for message in messages -%}
              {{- '<start_of_turn>' + message.role + '\n' -}}
              {%- if message.content is string -%}
                {{- message.content + '<end_of_turn>\n' -}}
              {%- else -%}
                {{- message.content[0].text + '<end_of_turn>\n' -}}
              {%- endif -%}
            {%- endfor -%}
            """;
        var executor = CreateExecutor().AddReply("I am good.");
        var config = CreateConfig(template);
        // This extra context is set at the conversation level.
        config.Preface = new JsonPreface { ExtraContext = new JsonObject { ["key1"] = "val1", ["key2"] = "val2" } };
        var conversation = CreateConversation(executor, config);
        // The message's extra context overwrites key1 and adds key3; key2 stays.
        var response = conversation.SendMessage(User("How are you?"),
            new OptionalArgs { ExtraContext = new JsonObject { ["key1"] = "val1_new", ["key3"] = "val3" } });
        AssertPrefills(executor, "Key1: val1_new\nKey2: val2\nKey3: val3\n<start_of_turn>user\nHow are you?<end_of_turn>\n");
        AssertJson(AssistantText("I am good."), WithoutEndOfTurnFields(response));
    }

    private static JsonPreface TestToolPreface() => new() { Tools = new JsonArray(new JsonObject { ["name"] = "test_tool" }) };

    [Fact]
    public void SendMessageWithParserErrorFailFast()
    {
        var executor = CreateExecutor().AddReply("```tool_code\ninvalid_code\n```");
        var config = CreateConfig();
        config.Preface = TestToolPreface();
        var conversation = CreateConversation(executor, config);
        Assert.Throws<LiteRtLmException>(() => conversation.SendMessage(User("Call tool")));
    }

    [Fact]
    public void SendMessageWithParserErrorSoftError()
    {
        var executor = CreateExecutor().AddReply("```tool_code\ninvalid_code\n```");
        var config = CreateConfig();
        config.Preface = TestToolPreface();
        config.ReturnErrorOnParseFailure = false;
        var conversation = CreateConversation(executor, config);
        var response = conversation.SendMessage(User("Call tool"));
        Assert.True(response.ContainsKey("content"));
        Assert.True(((JsonObject)response["content"]![0]!).ContainsKey("error"));
    }

    [Fact]
    public void WaitUntilDoneForwardsToSession()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var conversation = CreateConversation(executor);
        conversation.WaitUntilDone();
        conversation.SendMessage(User("How are you?"));
        conversation.WaitUntilDone();
    }

    [Fact]
    public void SendSingleMessageWithChannel()
    {
        var executor = CreateExecutor().AddReply("<|channel>thought\nhmm<channel|>I am good.");
        var config = CreateConfig();
        config.Channels = [ChannelThought];
        var conversation = CreateConversation(executor, config);
        var userMessage = User("How are you?");
        var response = conversation.SendMessage(userMessage);
        // The prompt, then the reply prefilled again without its channel content.
        AssertPrefills(executor, "<start_of_turn>user\nHow are you?<end_of_turn>\n", "<start_of_turn>assistant\nI am good.<end_of_turn>\n");
        var assistantMessage = Parse("""
            {
              "role": "assistant",
              "content": [{ "type": "text", "text": "I am good." }],
              "channels": { "thought": "hmm" },
              "reasoning_content": "hmm"
            }
            """);
        AssertJson(assistantMessage, WithoutEndOfTurnFields(response));
        AssertHistory(conversation, userMessage, assistantMessage);
    }

    [Fact]
    public void RenderMessageIntoString()
    {
        var conversation = CreateConversation(CreateExecutor());
        Assert.Equal("<start_of_turn>user\nHello world!<end_of_turn>\n", conversation.RenderMessageIntoString(User("Hello world!"), new OptionalArgs()));
    }

    [Fact]
    public void RenderPrefaceIntoString()
    {
        // A template that renders the tools.
        const string templateWithTools = """

            {%- for message in messages -%}
              {{- '<start_of_turn>' + message.role + '\n' -}}
              {%- if message.content is string -%}
                {{- message.content -}}
              {%- else -%}
                {{- message.content[0].text -}}
              {%- endif -%}
              {%- if message.role == 'system' and tools -%}
            {{ '\n' -}}
            {% for tool in tools -%}
            {{ tool }}
            {%- endfor -%}
            {% endif -%}
              {{ '<end_of_turn>\n' }}
            {%- endfor -%}
            """;
        var config = CreateConfig(templateWithTools);
        config.Preface = new JsonPreface
        {
            Messages = new JsonArray(Message("system", "You are a helpful assistant.")),
            Tools = JsonNode.Parse("""
                [{
                  "name": "test_tool",
                  "description": "This is a test tool.",
                  "parameters": { "properties": { "test_param_1": { "type": "string", "description": "First parameter." } } }
                }]
                """),
        };
        var conversation = CreateConversation(CreateExecutor(), config);
        const string expectedTools = "def test_tool(\n    test_param_1: str | None = None,\n) -> dict:\n  \"\"\"This is a test tool.\n\n  Args:\n" +
            "    test_param_1: First parameter.\n  \"\"\"\n";
        Assert.Equal("<start_of_turn>system\nYou are a helpful assistant.\n" + expectedTools + "<end_of_turn>\n", conversation.RenderPrefaceIntoString(new OptionalArgs()));
    }

    [Fact]
    public void SendSingleMessageWithChannelQwenThink()
    {
        var executor = CreateExecutor().AddReply("<think>\nhmm\n</think>I am good.");
        var config = CreateConfig();
        config.Channels = [new Channel("thought", "<think>\n", "\n</think>")];
        var conversation = CreateConversation(executor, config);
        var userMessage = User("How are you?");
        var response = conversation.SendMessage(userMessage);
        AssertPrefills(executor, "<start_of_turn>user\nHow are you?<end_of_turn>\n", "<start_of_turn>assistant\nI am good.<end_of_turn>\n");
        var assistantMessage = Parse("""
            {
              "role": "assistant",
              "content": [{ "type": "text", "text": "I am good." }],
              "channels": { "thought": "hmm" },
              "reasoning_content": "hmm"
            }
            """);
        AssertJson(assistantMessage, WithoutEndOfTurnFields(response));
        AssertHistory(conversation, userMessage, assistantMessage);
    }

    /// <summary>A config with the thought channel filtered from the KV cache.</summary>
    private static ConversationConfig ChannelFilteringConfig(string template, bool? enableRewinding)
    {
        var config = CreateConfig(template);
        config.FilterChannelContentFromKvCache = true;
        config.EnableRewinding = enableRewinding;
        config.Channels = [ChannelThought];
        return config;
    }

    [Fact]
    public void SendMessageWithChannelContentFiltering()
    {
        var executor = CreateExecutor().AddReply("<|channel>thought\nhmm<channel|>I am good.").AddReply("Thank you.");
        var conversation = CreateConversation(executor, ChannelFilteringConfig(TestJinjaPromptTemplate, enableRewinding: true));
        conversation.SendMessage(User("How are you?"));
        // The checkpoint is saved after the user message's prefill; the reply rewinds to it and prefills the stripped
        // assistant message before SendMessage returns.
        int afterUserPrefill = executor.Prefills[0].Length;
        Assert.Equal([$"SetCurrentStep({afterUserPrefill})"], executor.ContextOps);
        Assert.Equal(2, executor.Prefills.Count);
        Assert.Contains("How are you?", PrefilledText(executor, 0));
        string refill = PrefilledText(executor, 1);
        Assert.Contains("I am good.", refill);
        Assert.DoesNotContain("hmm", refill);
        Assert.DoesNotContain("How are you?", refill);
        // The second message saves a new checkpoint after its prefill; its reply has no channel content, so there is no
        // rewind.
        conversation.SendMessage(User("That's great."));
        Assert.Equal(3, executor.Prefills.Count);
        Assert.Contains("That's great.", PrefilledText(executor, 2));
        Assert.Single(executor.ContextOps);
    }

    [Fact]
    public async Task SendMessageAsyncWithChannelContentFiltering()
    {
        var executor = CreateExecutor().AddReply("<|channel>thought\nhmm<channel|>I am good.").AddReply("Thank you.");
        var conversation = CreateConversation(executor, ChannelFilteringConfig(TestJinjaPromptTemplate, enableRewinding: true));
        await foreach (var _ in conversation.SendMessageStreamAsync(User("How are you?"))) { }
        // The refill is detached from the turn: it is done once the session is.
        conversation.WaitUntilDone();
        int afterUserPrefill = executor.Prefills[0].Length;
        Assert.Equal([$"SetCurrentStep({afterUserPrefill})"], executor.ContextOps);
        string refill = PrefilledText(executor, 1);
        Assert.Contains("I am good.", refill);
        Assert.DoesNotContain("hmm", refill);
        await foreach (var _ in conversation.SendMessageStreamAsync(User("That's great."))) { }
        Assert.Equal(3, executor.Prefills.Count);
        Assert.Contains("That's great.", PrefilledText(executor, 2));
        // The getters don't wait for the session.
        Assert.Equal(executor.CurrentStep, conversation.GetTokenCount());
    }

    [Fact]
    public void SendMessageWithChannelContentFilteringAndGenerationPrompt()
    {
        var executor = CreateExecutor().AddReply("<|channel>thought\nhmm<channel|>I am good.").AddReply("Thank you.");
        var conversation = CreateConversation(executor, ChannelFilteringConfig(PromptTemplateWithGenerationPrompt, enableRewinding: true));
        conversation.SendMessage(User("How are you?"));
        // The refill doesn't repeat the generation prompt, which is before the checkpoint.
        AssertPrefills(executor,
            "<start_of_turn>user\nHow are you?<end_of_turn>\n<start_of_turn>assistant\n",
            "I am good.<end_of_turn>\n");
        Assert.Equal([$"SetCurrentStep({executor.Prefills[0].Length})"], executor.ContextOps);
        conversation.SendMessage(User("That's great."));
        AssertPrefills(executor,
            "<start_of_turn>user\nHow are you?<end_of_turn>\n<start_of_turn>assistant\n",
            "I am good.<end_of_turn>\n",
            "<start_of_turn>user\nThat's great.<end_of_turn>\n<start_of_turn>assistant\n");
    }

    [Fact]
    public void SendMessageWithChannelContentFilteringOpenChannelInPrompt()
    {
        const string templateWithOpenChannel = """

            {%- for message in messages -%}
              {{- '<start_of_turn>' + message.role + '\n' -}}
              {%- if message.content is string -%}
                {{- message.content + '<end_of_turn>\n' -}}
              {%- else -%}
                {{- message.content[0].text + '<end_of_turn>\n' -}}
              {%- endif -%}
            {%- endfor -%}
            {%- if add_generation_prompt -%}
              {{- '<start_of_turn>assistant\n<|channel>thought\n' -}}
            {%- endif -%}
            """;
        var executor = CreateExecutor().AddReply("hmm<channel|>I am good.");
        var conversation = CreateConversation(executor, ChannelFilteringConfig(templateWithOpenChannel, enableRewinding: true));
        conversation.SendMessage(User("How are you?"));
        // The prompt opens a channel, so the checkpoint is saved before the user message's prefill; the rewind goes back
        // to before the user turn and prefills both the user turn and the stripped assistant turn, without the open
        // channel's start tag.
        AssertPrefills(executor,
            "<start_of_turn>user\nHow are you?<end_of_turn>\n<start_of_turn>assistant\n<|channel>thought\n",
            "<start_of_turn>user\nHow are you?<end_of_turn>\n<start_of_turn>assistant\nI am good.<end_of_turn>\n");
        Assert.Equal(["SetCurrentStep(0)"], executor.ContextOps);
    }

    [Fact]
    public void SendMessageSkipsChannelCheckpointWhenNoChannelsConfigured()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var config = CreateConfig();
        config.FilterChannelContentFromKvCache = true;
        config.Channels = [];
        var conversation = CreateConversation(executor, config);
        Assert.Empty(config.ResolvedChannels);
        Assert.False(config.ResolvedEnableRewinding);
        conversation.SendMessage(User("How are you?"));
        AssertPrefills(executor, "<start_of_turn>user\nHow are you?<end_of_turn>\n");
        // Neither a checkpoint nor a context was saved.
        Assert.Empty(executor.ContextOps);
    }

    [Fact]
    public void SendMessageWithChannelContentFilteringRewindToStart()
    {
        var executor = CreateExecutor()
            .AddReply("<|channel>thought\nhmm<channel|>I am good.")
            .AddReply("<|channel>thought\nthinking again<channel|>Thank you.");
        var config = ChannelFilteringConfig(PromptTemplateWithGenerationPrompt, enableRewinding: null);
        var conversation = CreateConversation(executor, config);
        Assert.False(config.ResolvedEnableRewinding);
        conversation.SendMessage(User("How are you?"));
        // When rewinding is disabled, the context is saved after the user turn's prefill, and restored for the refill of
        // the stripped assistant message.
        int step1 = executor.Prefills[0].Length;
        Assert.Equal([$"SaveContext({step1})", $"SetCurrentStep({step1})", $"RestoreContext({step1})"], executor.ContextOps);
        conversation.SendMessage(User("That's great."));
        AssertPrefills(executor,
            "<start_of_turn>user\nHow are you?<end_of_turn>\n<start_of_turn>assistant\n",
            "I am good.<end_of_turn>\n",
            "<start_of_turn>user\nThat's great.<end_of_turn>\n<start_of_turn>assistant\n",
            "Thank you.<end_of_turn>\n");
        int step2 = executor.Prefills.Take(3).Sum(p => p.Length);
        Assert.Equal([$"SaveContext({step1})", $"SetCurrentStep({step1})", $"RestoreContext({step1})",
            $"SaveContext({step2})", $"SetCurrentStep({step2})", $"RestoreContext({step2})"], executor.ContextOps);
    }

    private static readonly JsonObject MultipleToolResponses = Parse("""
        {
          "role": "tool",
          "content": [
            { "type": "tool_response", "name": "get_weather", "response": "sunny" },
            { "type": "tool_response", "name": "get_time", "response": "12:00" }
          ]
        }
        """);

    [Fact]
    public void SendMessageWithMultipleToolResponses()
    {
        var executor = CreateExecutor().AddReply("Processed tools.");
        var conversation = CreateConversation(executor, CreateConfig(TestJinjaToolsPromptTemplate));
        var response = conversation.SendMessage(MultipleToolResponses);
        AssertPrefills(executor, "<start_of_turn>tool\n<tool_response>\"sunny\"<end_of_turn>\n<tool_response>\"12:00\"<end_of_turn>\n");
        AssertJson(AssistantText("Processed tools."), WithoutEndOfTurnFields(response));
        AssertHistory(conversation, MultipleToolResponses, AssistantText("Processed tools."));
    }

    [Fact]
    public async Task SendMessageAsyncWithMultipleToolResponses()
    {
        var executor = CreateExecutor().AddReply("Processed tools.");
        var conversation = CreateConversation(executor, CreateConfig(TestJinjaToolsPromptTemplate));
        var chunks = new List<JsonObject>();
        await foreach (var m in conversation.SendMessageStreamAsync(MultipleToolResponses)) chunks.Add(m);
        AssertPrefills(executor, "<start_of_turn>tool\n<tool_response>\"sunny\"<end_of_turn>\n<tool_response>\"12:00\"<end_of_turn>\n");
        Assert.True(EndOfTurn.IsEndOfTurnMessage(chunks[^1]));
        AssertJson(AssistantText("Processed tools."), Assert.Single(Coalesce(chunks.SkipLast(1))));
        AssertHistory(conversation, MultipleToolResponses, AssistantText("Processed tools."));
    }

    [Fact]
    public async Task SendSingleMessageAsync()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var conversation = CreateConversation(executor);
        var userMessage = User("How are you?");
        var chunks = new List<JsonObject>();
        await foreach (var m in conversation.SendMessageStreamAsync(userMessage)) chunks.Add(m);
        AssertPrefills(executor, "<start_of_turn>user\nHow are you?<end_of_turn>\n");
        Assert.True(EndOfTurn.IsEndOfTurnMessage(chunks[^1]));
        Assert.Equal("I am good.", string.Concat(chunks.SkipLast(1).Select(Text)));
        AssertHistory(conversation, userMessage, AssistantText("I am good."));
    }

    [Fact]
    public async Task SendMessageAsyncWithChannelContent()
    {
        var executor = CreateExecutor().AddReply("Hello <think>hmm</think> World!");
        var config = CreateConfig();
        config.Channels = [new Channel("thought", "<think>", "</think>")];
        var conversation = CreateConversation(executor, config);
        var userMessage = User("How are you?");
        var chunks = new List<JsonObject>();
        await foreach (var m in conversation.SendMessageStreamAsync(userMessage)) chunks.Add(m);
        // The refill of the reply without its channel content is detached from the turn: it is done once the session is.
        conversation.WaitUntilDone();
        AssertPrefills(executor, "<start_of_turn>user\nHow are you?<end_of_turn>\n", "<start_of_turn>assistant\nHello  World!<end_of_turn>\n");
        Assert.True(EndOfTurn.IsEndOfTurnMessage(chunks[^1]));
        var merged = Coalesce(chunks.SkipLast(1));
        Assert.Equal(3, merged.Count);
        AssertJson(AssistantText("Hello "), merged[0]);
        AssertJson(Parse("""{"role": "assistant", "channels": {"thought": "hmm"}, "reasoning_content": "hmm"}"""), merged[1]);
        AssertJson(AssistantText(" World!"), merged[2]);
        AssertHistory(conversation, userMessage, Parse("""
            {
              "role": "assistant",
              "content": [{ "type": "text", "text": "Hello  World!" }],
              "channels": { "thought": "hmm" },
              "reasoning_content": "hmm"
            }
            """));
    }

    [Fact]
    public async Task SendSingleMessageAsyncWithExtraContext()
    {
        var executor = CreateExecutor().AddReply("I am good async.");
        var conversation = CreateConversation(executor, CreateConfig(ThinkingPromptTemplate));
        var userMessage = User("How are you?");
        var chunks = new List<JsonObject>();
        await foreach (var m in conversation.SendMessageStreamAsync(userMessage, new OptionalArgs { ExtraContext = new JsonObject { ["enable_thinking"] = "true" } }))
            chunks.Add(m);
        AssertPrefills(executor, "<start_of_turn>system\nThinking enabled.<end_of_turn>\n<start_of_turn>user\nHow are you?<end_of_turn>\n");
        Assert.Equal("I am good async.", string.Concat(chunks.SkipLast(1).Select(Text)));
        AssertHistory(conversation, userMessage, AssistantText("I am good async."));
    }

    /// <summary>conversation_test's CreateRefillHarness: a thought channel filtered from the KV cache with rewinding, a
    /// reply with channel content, and <paramref name="onRefill"/> run at the refill's prefill.</summary>
    private (ScriptedLlmExecutor Executor, ConversationT Conversation) CreateRefillHarness(bool waitForRefill, Action? onRefill = null,
        Tokenizer.Tokenizer? tokenizer = null)
    {
        var executor = CreateExecutor().AddReply("<|channel>thought\nplan<channel|>Hello");
        executor.OnPrefill = i =>
        {
            if (i == 1) onRefill?.Invoke();
        };
        var config = ChannelFilteringConfig(TestJinjaPromptTemplate, enableRewinding: true);
        config.WaitForChannelContentRefill = waitForRefill;
        return (executor, CreateConversation(executor, config, tokenizer: tokenizer));
    }

    /// <summary>A tokenizer that fails with <paramref name="error"/> to tokenize the refill of an assistant message (the
    /// texts that start with the assistant turn of kTestJinjaPromptTemplate).</summary>
    private FailingTokenizer RefillFailingTokenizer(Exception error) =>
        new(_tokenizer) { FailOn = text => text.StartsWith("<start_of_turn>assistant", StringComparison.Ordinal) ? error : null };

    [Fact]
    public void SendMessageAsyncWithChannelContentFilteringRefillError()
    {
        // The refill's RunPrefillAsync fails at once: the turn ends with its error and no end-of-turn message.
        var executor = CreateExecutor().AddReply("<|channel>thought\nhmm<channel|>I am good.");
        var conversation = CreateConversation(executor, ChannelFilteringConfig(TestJinjaPromptTemplate, enableRewinding: true),
            tokenizer: RefillFailingTokenizer(LiteRtLmException.Internal("Refill queue failed")));
        Exception? receivedError = null;
        bool receivedEndOfTurn = false;
        conversation.SendMessageAsync(User("How are you?"), m =>
        {
            if (!m.Ok)
            {
                receivedError = m.Error;
                return;
            }
            if (EndOfTurn.IsEndOfTurnMessage(m.Value)) receivedEndOfTurn = true;
        });
        conversation.WaitUntilDone();
        AssertStatus(receivedError!, StatusCode.Internal, "Refill queue failed");
        Assert.False(receivedEndOfTurn);
        // The session was rewound to the checkpoint after the user prefill, and the refill was not prefilled.
        Assert.Equal([$"SetCurrentStep({executor.Prefills[0].Length})"], executor.ContextOps);
        Assert.Single(executor.Prefills);
    }

    [Fact]
    public void WaitForChannelContentRefillDefersEndOfTurnUntilRefillDone()
    {
        // Default (false): the end-of-turn message comes at once while the detached refill runs (here: before it is
        // prefilled), and cancelling the turn's group from there does not cancel the refill.
        {
            var (executor, conversation) = CreateRefillHarness(waitForRefill: false);
            int endOfTurnCount = 0;
            int prefillsAtEndOfTurn = -1;
            conversation.SendMessageStream(User("Hi"), m =>
            {
                if (!EndOfTurn.IsEndOfTurnMessage(m)) return;
                ++endOfTurnCount;
                prefillsAtEndOfTurn = executor.Prefills.Count;
                conversation.CancelGroup("group1");
            }, new OptionalArgs { TaskGroupId = "group1" });
            Assert.Equal(1, endOfTurnCount);
            Assert.Equal(1, prefillsAtEndOfTurn);
            Assert.Equal(2, executor.Prefills.Count);
            Assert.Contains("Hello", PrefilledText(executor, 1));
        }

        // Wait mode (true): the end-of-turn message waits until the refill is done, and cancelling the turn's group while
        // the refill runs does not cancel it.
        {
            ConversationT? conversationRef = null;
            var (executor, conversation) = CreateRefillHarness(waitForRefill: true, () => conversationRef!.CancelGroup("group1"));
            conversationRef = conversation;
            int endOfTurnCount = 0;
            int tokenCount = -1;
            int prefillsAtEndOfTurn = -1;
            string? finishReason = null;
            Exception? error = null;
            using var done = new ManualResetEventSlim();
            conversation.SendMessageAsync(User("Hi"), m =>
            {
                if (!m.Ok)
                {
                    error = m.Error;
                    done.Set();
                    return;
                }
                if (!EndOfTurn.IsEndOfTurnMessage(m.Value)) return;
                ++endOfTurnCount;
                finishReason = (string?)m.Value[EndOfTurn.FinishReasonKey];
                tokenCount = conversation.GetTokenCount();
                prefillsAtEndOfTurn = executor.Prefills.Count;
                done.Set();
            }, new OptionalArgs { TaskGroupId = "group1" });
            Assert.True(done.Wait(Timeout));
            conversation.WaitUntilDone();
            Assert.Null(error);
            Assert.Equal(1, endOfTurnCount);
            Assert.Equal("stop", finishReason);
            Assert.Equal(2, prefillsAtEndOfTurn);
            Assert.Equal(executor.CurrentStep, tokenCount);
        }
    }

    [Fact]
    public void WaitForChannelContentRefillPropagatesRefillErrors()
    {
        // A refill that fails ends the turn with its error instead of the end-of-turn message.
        {
            var (_, conversation) = CreateRefillHarness(waitForRefill: true, () => throw LiteRtLmException.Internal("boom"));
            int endOfTurnCount = 0;
            var e = Assert.Throws<LiteRtLmException>(() =>
                conversation.SendMessageStream(User("Hi"), m => endOfTurnCount += EndOfTurn.IsEndOfTurnMessage(m) ? 1 : 0));
            AssertStatus(e, StatusCode.Internal, "boom");
            Assert.Equal(0, endOfTurnCount);
        }
        // A cancelled refill.
        {
            ConversationT? conversationRef = null;
            var (_, conversation) = CreateRefillHarness(waitForRefill: true, () => conversationRef!.Session.CancelProcess());
            conversationRef = conversation;
            int endOfTurnCount = 0;
            var e = Assert.Throws<LiteRtLmException>(() =>
                conversation.SendMessageStream(User("Hi"), m => endOfTurnCount += EndOfTurn.IsEndOfTurnMessage(m) ? 1 : 0));
            AssertStatus(e, StatusCode.Cancelled, "KV-cache refill cancelled");
            Assert.Equal(0, endOfTurnCount);
        }
        // A refill that doesn't fit in the context window: the template renders assistant turns with a long suffix, so
        // that the refill is longer than the reply.
        {
            const string paddedTemplate = """

                {%- for message in messages -%}
                  {{- '<start_of_turn>' + message.role + '\n' + message.content[0].text if message.content is not string else '<start_of_turn>' + message.role + '\n' + message.content -}}
                  {%- if message.role == 'assistant' -%}{{- ' and a suffix that makes the refill longer than the reply' -}}{%- endif -%}
                  {{- '<end_of_turn>\n' -}}
                {%- endfor -%}
                """;
            var executor = CreateExecutor().AddReply("<|channel>thought\nplan<channel|>Hello");
            var config = ChannelFilteringConfig(paddedTemplate, enableRewinding: true);
            config.WaitForChannelContentRefill = true;
            var conversation = CreateConversation(executor, config);
            int prompt = 1 + _tokenizer.TextToTokenIds("<start_of_turn>user\nHi<end_of_turn>\n").Length;
            int reply = _tokenizer.TextToTokenIds("<|channel>thought\nplan<channel|>Hello").Length + 1;
            executor.GetMutableExecutorSettings().MaxNumTokens = prompt + reply + 1;
            int endOfTurnCount = 0;
            var e = Assert.Throws<ContextLimitReachedException>(() =>
                conversation.SendMessageStream(User("Hi"), m => endOfTurnCount += EndOfTurn.IsEndOfTurnMessage(m) ? 1 : 0));
            Assert.Equal(StatusCode.ResourceExhausted, e.Code);
            Assert.Equal(0, endOfTurnCount);
        }
        // A RunPrefillAsync of the refill that fails at once (here its tokenization) suppresses the end-of-turn message,
        // with or without waiting for the refill.
        foreach (bool waitForRefill in new[] { true, false })
        {
            var (_, conversation) = CreateRefillHarness(waitForRefill, tokenizer: RefillFailingTokenizer(new LiteRtLmException(StatusCode.Unavailable, "refill failed")));
            int endOfTurnCount = 0;
            var e = Assert.Throws<LiteRtLmException>(() =>
                conversation.SendMessageStream(User("Hi"), m => endOfTurnCount += EndOfTurn.IsEndOfTurnMessage(m) ? 1 : 0));
            AssertStatus(e, StatusCode.Unavailable, "refill failed");
            Assert.Equal(0, endOfTurnCount);
        }
        // Without waiting for the refill, its failure is only logged: the turn ends normally.
        {
            var (_, conversation) = CreateRefillHarness(waitForRefill: false, () => throw LiteRtLmException.Internal("boom"));
            int endOfTurnCount = 0;
            conversation.SendMessageStream(User("Hi"), m => endOfTurnCount += EndOfTurn.IsEndOfTurnMessage(m) ? 1 : 0);
            Assert.Equal(1, endOfTurnCount);
            Assert.Equal(2, conversation.History.Count);
        }
    }

    /// <summary>An executor whose prefill <paramref name="index"/> waits until the test releases it.</summary>
    private static (ManualResetEventSlim Started, ManualResetEventSlim Release) GatePrefill(ScriptedLlmExecutor executor, int index)
    {
        var started = new ManualResetEventSlim();
        var release = new ManualResetEventSlim();
        executor.OnPrefill = i =>
        {
            if (i != index) return;
            started.Set();
            Assert.True(release.Wait(Timeout));
        };
        return (started, release);
    }

    [Fact]
    public async Task CancelProcessDuringSendMessageAsync()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var (started, release) = GatePrefill(executor, 0);
        var conversation = CreateConversation(executor);
        var turn = conversation.SendMessageAsync(User("How are you?"));
        Assert.True(started.Wait(Timeout));
        conversation.CancelProcess();
        release.Set();
        var e = await Assert.ThrowsAnyAsync<LiteRtLmException>(() => turn);
        Assert.Equal(StatusCode.Cancelled, e.Code);
        Assert.Empty(conversation.History);
    }

    [Fact]
    public async Task CancelGroupWithSendMessageAsync()
    {
        // The group's prefill and decode are cancelled: the turn fails with Cancelled.
        var executor = CreateExecutor().AddReply("I am good.");
        var (started, release) = GatePrefill(executor, 0);
        var conversation = CreateConversation(executor);
        var turn = conversation.SendMessageAsync(User("How are you?"), new OptionalArgs { TaskGroupId = "group1" });
        Assert.True(started.Wait(Timeout));
        conversation.CancelGroup("group1");
        release.Set();
        var e = await Assert.ThrowsAnyAsync<LiteRtLmException>(() => turn);
        Assert.Equal(StatusCode.Cancelled, e.Code);
        Assert.Empty(conversation.History);
        // Like upstream, the next turn depends on the cancelled prefill, so it is cancelled too (DependentTaskCancelled).
        executor.OnPrefill = null;
        AssertStatus(Assert.ThrowsAny<LiteRtLmException>(() => conversation.SendMessage(User("How are you?"))), StatusCode.Cancelled);
        Assert.Empty(conversation.History);
        Assert.Single(executor.Prefills);
    }

    [Fact]
    public async Task CancelGroupWithRunTextScoringAsync()
    {
        // The scoring's task controller is added to the group: CancelGroup cancels the scoring while it waits for the
        // conversation's decode (held by the executor), so it ends cancelled.
        var executor = CreateExecutor().AddReply("I am good.");
        using var decodeStarted = new ManualResetEventSlim();
        using var releaseDecode = new ManualResetEventSlim();
        executor.OnDecode = step =>
        {
            if (step != 0) return;
            decodeStarted.Set();
            Assert.True(releaseDecode.Wait(Timeout));
        };
        var conversation = CreateConversation(executor);
        var turn = conversation.SendMessageAsync(User("How are you?"));
        Assert.True(decodeStarted.Wait(Timeout));
        conversation.OnAddTaskControllerForTesting = group =>
        {
            conversation.CancelGroup(group);
            releaseDecode.Set();
        };
        var states = new List<TaskState>();
        Exception? error = null;
        conversation.RunTextScoringAsync(["I am good."], r =>
        {
            if (r.Ok) states.Add(r.Value.TaskState);
            else error = r.Error;
        }, new OptionalArgs { TaskGroupId = "group1" });
        Assert.Null(error);
        Assert.Equal("I am good.", Text(await turn));
        Assert.Equal(TaskState.Cancelled, states[^1]);
        conversation.WaitUntilDone();
        Assert.Equal(2, conversation.History.Count);
    }

    // ---- Decode configs (upstream's RunDecodeAsync matchers) ----

    private DecodeConfig SendAndGetDecodeConfig(ConversationConfig config, OptionalArgs args)
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var conversation = CreateConversation(executor, config);
        DecodeConfig? decodeConfig = null;
        conversation.OnDecodeConfigForTesting = c => decodeConfig = c;
        conversation.SendMessage(User("How are you?"), args);
        return Assert.IsType<DecodeConfig>(decodeConfig);
    }

    [Fact]
    public void SendMessageWithRepetitionPenalty()
    {
        var decodeConfig = SendAndGetDecodeConfig(CreateConfig(), new OptionalArgs { RepetitionPenaltyConfig = new RepetitionPenaltyConfig(1.2f, 0.5f, 0.2f, 10) });
        var c = Assert.IsType<RepetitionPenaltyConfig>(decodeConfig.RepetitionPenaltyConfig);
        Assert.Equal(1.2f, c.RepetitionPenalty);
        Assert.Equal(0.5f, c.PresencePenalty);
        Assert.Equal(0.2f, c.FrequencyPenalty);
        Assert.Equal(10, c.WindowSize);
    }

    [Fact]
    public void SendMessageWithNoRepeatNgramConfig()
    {
        var decodeConfig = SendAndGetDecodeConfig(CreateConfig(), new OptionalArgs { NoRepeatNgramConfig = new NoRepeatNgramConfig(3, 10) });
        var c = Assert.IsType<NoRepeatNgramConfig>(decodeConfig.NoRepeatNgramConfig);
        Assert.Equal(3, c.NoRepeatNgramSize);
        Assert.Equal(10, c.WindowSize);
    }

    [Fact]
    public void SendMessageWithSuppressTokens()
    {
        var decodeConfig = SendAndGetDecodeConfig(CreateConfig(), new OptionalArgs { SuppressTokensConfig = new SuppressTokensConfig([5678, 9012]) });
        var c = Assert.IsType<SuppressTokensConfig>(decodeConfig.SuppressTokensConfig);
        Assert.Equal(new HashSet<int> { 5678, 9012 }, c.SuppressTokens.ToHashSet());
    }

    /// <summary>A constraint that allows every token and never ends (upstream's MockConstraint, unused by the mock
    /// session).</summary>
    private sealed class AllowAllConstraint(int vocabularySize) : IConstraint
    {
        public object Start() => 0;
        public bool IsEnded(object state) => false;
        public int VocabularySize => vocabularySize;
        public object ComputeNext(object state, int token) => state;
        public IBitmap? ComputeBitmap(object state) => null;
    }

    [Fact]
    public void SendMessageWithConstraint()
    {
        var config = CreateConfig();
        config.ConstraintProviderConfig = new ExternalConstraintConfig();
        var constraint = new AllowAllConstraint(_tokenizer.VocabSize);
        var decodeConfig = SendAndGetDecodeConfig(config, new OptionalArgs { DecodingConstraint = new ExternalConstraintArg(constraint) });
        Assert.Same(constraint, decodeConfig.Constraint);
    }

    /// <summary>A preface with one tool, so that constrained decoding creates a tool call constraint.</summary>
    private static JsonPreface WeatherToolPreface() => new()
    {
        Tools = JsonNode.Parse("""
            [{
              "type": "function",
              "function": {
                "name": "get_weather",
                "parameters": { "type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"] }
              }
            }]
            """),
    };

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SendMessageWithToolChoiceOnlyAffectsThatMessage(bool enableConstrainedDecoding)
    {
        // A tool choice only applies to the message it is sent with. The next message without one gets the default tool
        // call constraint again.
        var executor = CreateExecutor().AddReply("It is sunny.").AddReply("It is sunny.");
        var config = CreateConfig(TestJinjaToolsPromptTemplate);
        config.EnableConstrainedDecoding = enableConstrainedDecoding;
        config.Preface = WeatherToolPreface();
        var conversation = CreateConversation(executor, config);
        var constraints = new List<IConstraint?>();
        conversation.OnDecodeConfigForTesting = c => constraints.Add(c.Constraint);
        var userMessage = User("How is the weather?");
        // Every tool call constraint implementation supports "auto".
        conversation.SendMessage(userMessage, new OptionalArgs { ToolChoice = new ToolChoice.Auto() });
        conversation.SendMessage(userMessage);
        Assert.Equal(2, constraints.Count);
        if (enableConstrainedDecoding)
        {
            Assert.NotNull(constraints[0]);
            Assert.NotNull(constraints[1]);
            Assert.NotSame(constraints[0], constraints[1]);
        }
        else
        {
            Assert.All(constraints, Assert.Null);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SendMessageWithInvalidToolChoiceFails(bool enableConstrainedDecoding)
    {
        var executor = CreateExecutor().AddReply("It is sunny.");
        var config = CreateConfig(TestJinjaToolsPromptTemplate);
        config.EnableConstrainedDecoding = enableConstrainedDecoding;
        config.Preface = WeatherToolPreface();
        var conversation = CreateConversation(executor, config);
        // The forced function isn't one of the tools.
        var args = new OptionalArgs { ToolChoice = new ToolChoice.ForcedFunction("unknown_function") };
        if (!enableConstrainedDecoding)
        {
            // Without constrained decoding, the tool choice isn't used.
            conversation.SendMessage(User("How is the weather?"), args);
            return;
        }
        var e = Assert.Throws<LiteRtLmException>(() => conversation.SendMessage(User("How is the weather?"), args));
        AssertStatus(e, StatusCode.InvalidArgument, "unknown_function");
    }

    [Fact]
    public void SendMessageWithMaxOutputTokens()
    {
        Assert.Equal(42, SendAndGetDecodeConfig(CreateConfig(), new OptionalArgs { MaxOutputTokens = 42 }).MaxOutputTokens);
    }

    [Fact]
    public void SendMessageWithMaxOutputTokensStopsTheDecode()
    {
        // Port addition: the decode stops after max_output_tokens.
        var executor = CreateExecutor().AddTokens([.. _tokenizer.TextToTokenIds(" a b c d e f g h i j")]);
        var conversation = CreateConversation(executor);
        conversation.SendMessage(User("How are you?"), new OptionalArgs { MaxOutputTokens = 3 });
        Assert.Equal(_tokenizer.TextToTokenIds(" a b c d e f g h i j").Length - 3, executor.RemainingDecodeTokens);
    }

    [Fact]
    public void SendMessageWithThinkingTokenBudget()
    {
        var config = CreateConfig();
        config.Channels = [new Channel("thought", "<|thought_start|>", "<|thought_end|>")];
        var decodeConfig = SendAndGetDecodeConfig(config, new OptionalArgs { ThinkingConfig = new ThinkingConfig(true, 100) });
        Assert.Equal(100, decodeConfig.ThinkingTokenBudget);
        Assert.Equal(_tokenizer.TextToTokenIds("<|thought_start|>"), decodeConfig.ThinkingStartTokenIds);
        Assert.Equal(_tokenizer.TextToTokenIds("<|thought_end|>"), decodeConfig.ThinkingEndTokenIds);
    }

    [Fact]
    public void SendMessageWithReasoningContentChannelAndThinkingBudget()
    {
        // The prompt template prefills the channel's start, so the start token ids are empty, while the end token ids
        // are set.
        var config = CreateConfig(TestJinjaPromptTemplate + "<think>\n");
        config.Channels = [new Channel("reasoning_content", "<think>\n", "\n</think>")];
        var decodeConfig = SendAndGetDecodeConfig(config, new OptionalArgs { ThinkingConfig = new ThinkingConfig(true, 100) });
        Assert.Equal(100, decodeConfig.ThinkingTokenBudget);
        Assert.Empty(decodeConfig.ThinkingStartTokenIds);
        Assert.Equal(_tokenizer.TextToTokenIds("\n</think>"), decodeConfig.ThinkingEndTokenIds);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SendMessageClosesChannelOpenedByPromptFirst(bool enableConstrainedDecoding)
    {
        // The prompt template opens a channel and no ThinkingConfig is set. With constrained decoding, the constraint
        // applies only after the model closes the channel, as when thinking is enabled; without it, nothing changes.
        var config = CreateConfig(TestJinjaPromptTemplate + "<think>\n");
        config.Channels = [new Channel("thought", "<think>\n", "\n</think>")];
        config.EnableConstrainedDecoding = enableConstrainedDecoding;
        var decodeConfig = SendAndGetDecodeConfig(config, new OptionalArgs());
        if (!enableConstrainedDecoding)
        {
            Assert.Equal(0, decodeConfig.ThinkingTokenBudget);
            return;
        }
        Assert.Equal(-1, decodeConfig.ThinkingTokenBudget);
        Assert.Empty(decodeConfig.ThinkingStartTokenIds);
        Assert.Equal(_tokenizer.TextToTokenIds("\n</think>"), decodeConfig.ThinkingEndTokenIds);
        Assert.Equal(_tokenizer.TextToTokenIds("</think>"), decodeConfig.ThinkingEmptyBodyEndTokenIds);
    }

    // ---- AppendMessageTest ----

    /// <summary>The append cases' session config: start token 0, stop token 1, no prompt templates in the session.</summary>
    private static ConversationConfig AppendConfig(DataProcessorConfig processorConfig, string templateFile, JsonPreface? preface = null,
        bool prefillPrefaceOnInit = false)
    {
        var sessionConfig = CreateSessionConfig();
        sessionConfig.ApplyPromptTemplateInSession = false;
        return new ConversationConfig
        {
            SessionConfig = sessionConfig,
            OverwriteProcessorConfig = processorConfig,
            OverwritePromptTemplate = new PromptTemplate(ReadTestdata(templateFile)),
            Preface = preface,
            PrefillPrefaceOnInit = prefillPrefaceOnInit,
        };
    }

    private static readonly OptionalArgs Pending = new() { HasPendingMessage = true };

    [Fact]
    public void AppendMessageGemma3Sync()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var conversation = CreateConversation(executor, AppendConfig(new Gemma3DataProcessorConfig(), "google-gemma-3n-e2b-it-tools-multi-prefill.jinja",
            SystemPreface()));
        conversation.SendMessage(User("Hello world!"), Pending);
        conversation.SendMessage(User(" This is a long message."), Pending);
        conversation.SendMessage(User(" continuing..."), Pending);
        // Finish appending the message.
        var response = conversation.SendMessage(User(" The message is ended."));
        AssertPrefills(executor,
            "<start_of_turn>user\nYou are a helpful assistant.\n\n<end_of_turn>\n<start_of_turn>user\nHello world!",
            " This is a long message.",
            " continuing...",
            " The message is ended.<end_of_turn>\n<start_of_turn>model\n");
        AssertJson(AssistantText("I am good."), WithoutEndOfTurnFields(response));
    }

    /// <summary>SendMessageAsync with a callback (AppendMessageTest's *Async cases): waits for the end-of-turn message,
    /// which it returns, and collects the streamed chunks into <paramref name="chunks"/>.</summary>
    private static JsonObject SendAsyncAndWait(ConversationT conversation, JsonObject message, OptionalArgs args, List<JsonObject>? chunks = null)
    {
        using var done = new ManualResetEventSlim();
        JsonObject? endOfTurn = null;
        Exception? error = null;
        conversation.SendMessageAsync(message, m =>
        {
            if (!m.Ok) error = m.Error;
            else if (EndOfTurn.IsEndOfTurnMessage(m.Value)) endOfTurn = m.Value;
            else
            {
                chunks?.Add(m.Value);
                return;
            }
            done.Set();
        }, args);
        Assert.True(done.Wait(Timeout));
        Assert.Null(error);
        return endOfTurn!;
    }

    /// <summary>AppendMessageTest's Gemma3Async / Gemma4Async: four appended messages, then an empty message that closes
    /// the turn and triggers the decode.</summary>
    private void AppendMessagesAsync(DataProcessorConfig processorConfig, string templateFile, string[] expectedPrefills)
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var conversation = CreateConversation(executor, AppendConfig(processorConfig, templateFile));
        var endOfTurn1 = SendAsyncAndWait(conversation, User("Hello world!"), Pending);
        // An appended message ends its turn without a response or stats.
        AssertJson(EndOfTurn.CreateEndOfTurnMessage(FinishReason.Appended, null), endOfTurn1);
        SendAsyncAndWait(conversation, User(" This is a long message."), Pending);
        SendAsyncAndWait(conversation, User(" continuing..."), Pending);
        SendAsyncAndWait(conversation, User(" The message is ended."), Pending);
        // The 5th message (empty) triggers the decode.
        var chunks = new List<JsonObject>();
        SendAsyncAndWait(conversation, User(""), new OptionalArgs { HasPendingMessage = false }, chunks);
        AssertPrefills(executor, expectedPrefills);
        AssertJson(AssistantText("I am good."), Assert.Single(Coalesce(chunks)));
    }

    [Fact]
    public void AppendMessageGemma3Async() =>
        AppendMessagesAsync(new Gemma3DataProcessorConfig(), "google-gemma-3n-e2b-it-tools-multi-prefill.jinja",
        [
            "<start_of_turn>user\nHello world!",
            " This is a long message.",
            " continuing...",
            " The message is ended.",
            "<end_of_turn>\n<start_of_turn>model\n",
        ]);

    [Fact]
    public void AppendMessageGemma4Async() =>
        AppendMessagesAsync(new Gemma4DataProcessorConfig(), "google-gemma-4-multi-prefill.jinja",
        [
            "<|turn>user\nHello world!",
            " This is a long message.",
            " continuing...",
            " The message is ended.",
            "<turn|>\n<|turn>model\n",
        ]);

    private static JsonObject ToolResponse(string location, int temperature, string weather, bool gemma4) => gemma4
        ? Parse($$"""
            {
              "role": "tool",
              "content": [{ "name": "tool_name", "response": { "location": "{{location}}", "temperature": {{temperature}}, "unit": "C", "weather": "{{weather}}" } }]
            }
            """)
        : Parse($$"""
            {
              "role": "tool",
              "content": { "type": "tool_response", "tool_response": { "location": "{{location}}", "temperature": {{temperature}}, "unit": "C", "weather": "{{weather}}" } }
            }
            """);

    [Fact]
    public void AppendMessageGemma3SyncPrefillPrefaceOnInitAndAlternateRoles()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var preface = new JsonPreface
        {
            Messages = new JsonArray(Message("system", "You are a helpful assistant.")),
            Tools = JsonNode.Parse("""[{ "name": "tool_name", "parameters": { "properties": { "x": { "type": "integer" } } } }]"""),
        };
        var conversation = CreateConversation(executor, AppendConfig(new Gemma3DataProcessorConfig(), "google-gemma-3n-e2b-it-tools-multi-prefill.jinja",
            preface, prefillPrefaceOnInit: true));
        // The preface is prefilled on init.
        AssertPrefills(executor,
            "<start_of_turn>system\ndef tool_name(\n    x: int | None = None,\n) -> dict:\n  \"\"\"\n  Args:\n    x  \"\"\"\n\n<end_of_turn>\n" +
            "<start_of_turn>user\nYou are a helpful assistant.\n\n<end_of_turn>\n");
        conversation.SendMessage(User("Hello world!"), Pending);
        conversation.SendMessage(Message("model", "Nice to meet you."), Pending);
        conversation.SendMessage(Message("model", " How can I help you today?"), Pending);
        conversation.SendMessage(Message("model", " The message is ended."), Pending);
        conversation.SendMessage(ToolResponse("Paris", 20, "Sunny", gemma4: false), Pending);
        var response = conversation.SendMessage(ToolResponse("London", 15, "Cloudy", gemma4: false));
        AssertPrefills(executor,
            "<start_of_turn>system\ndef tool_name(\n    x: int | None = None,\n) -> dict:\n  \"\"\"\n  Args:\n    x  \"\"\"\n\n<end_of_turn>\n" +
            "<start_of_turn>user\nYou are a helpful assistant.\n\n<end_of_turn>\n",
            "<start_of_turn>user\nHello world!",
            "<end_of_turn>\n<start_of_turn>model\nNice to meet you.",
            " How can I help you today?",
            " The message is ended.",
            "<end_of_turn>\n<start_of_turn>user\n```tool_outputs\n{\"location\": \"Paris\", \"temperature\": 20, \"unit\": \"C\", \"weather\": \"Sunny\"}\n",
            "{\"location\": \"London\", \"temperature\": 15, \"unit\": \"C\", \"weather\": \"Cloudy\"}\n\n```<end_of_turn>\n<start_of_turn>model\n");
        AssertJson(AssistantText("I am good."), WithoutEndOfTurnFields(response));
    }

    [Fact]
    public void AppendMessageGemma4Sync()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var conversation = CreateConversation(executor, AppendConfig(new Gemma4DataProcessorConfig(), "google-gemma-4-multi-prefill.jinja", SystemPreface()));
        conversation.SendMessage(User("Hello world!"), Pending);
        conversation.SendMessage(User(" This is a long message."), Pending);
        conversation.SendMessage(User(" continuing..."), Pending);
        var response = conversation.SendMessage(User(" The message is ended."));
        AssertPrefills(executor,
            "<|turn>system\nYou are a helpful assistant.<turn|>\n<|turn>user\nHello world!",
            " This is a long message.",
            " continuing...",
            " The message is ended.<turn|>\n<|turn>model\n");
        Assert.Equal("I am good.", Text(response));
    }

    /// <summary>The Gemma 4 tool declaration of tool_name(x: integer, required).</summary>
    private const string Gemma4ToolDeclaration =
        "<|tool>declaration:tool_name{description:<|\"|><|\"|>,parameters:{properties:{x:{type:<|\"|>INTEGER<|\"|>}}," +
        "required:[<|\"|>x<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>";

    private static JsonNode Gemma4Tools() => JsonNode.Parse("""
        [{
          "type": "function",
          "function": {
            "name": "tool_name",
            "description": "",
            "parameters": { "type": "object", "properties": { "x": { "type": "integer" } }, "required": ["x"] }
          }
        }]
        """)!;

    [Fact]
    public void AppendMessageGemma4SyncPrefillPrefaceOnInitAndAlternateRoles()
    {
        var executor = CreateExecutor().AddReply("I am good.");
        var preface = new JsonPreface { Messages = new JsonArray(Message("system", "You are a helpful assistant.")), Tools = Gemma4Tools() };
        var conversation = CreateConversation(executor, AppendConfig(new Gemma4DataProcessorConfig(), "google-gemma-4-multi-prefill.jinja", preface,
            prefillPrefaceOnInit: true));
        conversation.SendMessage(User("Hello world!"), Pending);
        conversation.SendMessage(Message("model", "Nice to meet you."), Pending);
        conversation.SendMessage(Message("model", " How can I help you today?"), Pending);
        conversation.SendMessage(Message("model", " The message is ended."), Pending);
        // When appending, the template cannot see the previous message, so it assumes that a new tool message follows a
        // model message with tool calls, which already ends with <|tool_response>.
        conversation.SendMessage(ToolResponse("Paris", 20, "Sunny", gemma4: true), Pending);
        conversation.SendMessage(ToolResponse("London", 15, "Cloudy", gemma4: true));
        AssertPrefills(executor,
            "<|turn>system\nYou are a helpful assistant.\n" + Gemma4ToolDeclaration + "<turn|>\n",
            "<|turn>user\nHello world!",
            "<turn|>\n<|turn>model\nNice to meet you.",
            " How can I help you today?",
            " The message is ended.",
            "<turn|>\nresponse:tool_name{location:<|\"|>Paris<|\"|>,temperature:20,unit:<|\"|>C<|\"|>,weather:<|\"|>Sunny<|\"|>}<tool_response|>",
            "<|tool_response>response:tool_name{location:<|\"|>London<|\"|>,temperature:15,unit:<|\"|>C<|\"|>,weather:<|\"|>Cloudy<|\"|>}<tool_response|>");
    }

    [Fact]
    public void AppendMessageGemma4ToolsPrefaceWithoutSystemMessage()
    {
        var toolsOnlyPreface = new JsonPreface { Tools = Gemma4Tools() };
        string expectedToolsPreface = "<|turn>system\n" + Gemma4ToolDeclaration + "<turn|>\n";
        // With prefill_preface_on_init: the tool-only preface is rendered on Create.
        {
            var executor = CreateExecutor();
            CreateConversation(executor, AppendConfig(new Gemma4DataProcessorConfig(), "google-gemma-4-multi-prefill.jinja", toolsOnlyPreface,
                prefillPrefaceOnInit: true));
            AssertPrefills(executor, expectedToolsPreface);
        }
        // Without it: the tool-only preface is rendered with the first message.
        {
            var executor = CreateExecutor();
            var conversation = CreateConversation(executor, AppendConfig(new Gemma4DataProcessorConfig(), "google-gemma-4-multi-prefill.jinja",
                toolsOnlyPreface));
            conversation.SendMessage(User("Hello world!"), Pending);
            AssertPrefills(executor, expectedToolsPreface + "<|turn>user\nHello world!");
        }
    }

    [Fact]
    public async Task AppendMessageCancelProcessDuringSendMessageAsyncWithPendingMessage()
    {
        var executor = CreateExecutor();
        var (started, release) = GatePrefill(executor, 0);
        var conversation = CreateConversation(executor, AppendConfig(new GenericDataProcessorConfig(), "google-gemma-3n-e2b-it-tools-multi-prefill.jinja"));
        var turn = conversation.SendMessageAsync(User("Hello world!"), new OptionalArgs { HasPendingMessage = true });
        Assert.True(started.Wait(Timeout));
        conversation.CancelProcess();
        release.Set();
        var e = await Assert.ThrowsAnyAsync<LiteRtLmException>(() => turn);
        Assert.Equal(StatusCode.Cancelled, e.Code);
        Assert.Empty(conversation.History);
    }

    [Fact]
    public async Task AppendMessageCancelGroupWithSendMessageAsyncWithPendingMessage()
    {
        var executor = CreateExecutor();
        var (started, release) = GatePrefill(executor, 0);
        var conversation = CreateConversation(executor, AppendConfig(new GenericDataProcessorConfig(), "google-gemma-3n-e2b-it-tools-multi-prefill.jinja"));
        var turn = conversation.SendMessageAsync(User("Hello world!"), new OptionalArgs { HasPendingMessage = true, TaskGroupId = "group1" });
        Assert.True(started.Wait(Timeout));
        conversation.CancelGroup("group1");
        release.Set();
        var e = await Assert.ThrowsAnyAsync<LiteRtLmException>(() => turn);
        Assert.Equal(StatusCode.Cancelled, e.Code);
        Assert.Empty(conversation.History);
    }

    [Fact]
    public async Task AppendMessageCancelProcessDuringSendMessageAsync()
    {
        var executor = CreateExecutor();
        var (started, release) = GatePrefill(executor, 0);
        var conversation = CreateConversation(executor, AppendConfig(new GenericDataProcessorConfig(), "google-gemma-3n-e2b-it-tools-multi-prefill.jinja",
            SystemPreface()));
        var turn = conversation.SendMessageAsync(User("Message 1"), new OptionalArgs { HasPendingMessage = true });
        Assert.True(started.Wait(Timeout));
        conversation.CancelProcess();
        release.Set();
        var e = await Assert.ThrowsAnyAsync<LiteRtLmException>(() => turn);
        Assert.Equal(StatusCode.Cancelled, e.Code);
        Assert.Empty(conversation.History);
    }

    // ---- ~Conversation and the session's wait failures (upstream's MockSession WaitUntilDone expectations) ----
    //
    // Upstream's mock session returns the status of WaitUntilDone and counts CancelProcess. Here the session is real and
    // its engine's ExecutionManager.TimeoutForTesting seam gives the waits that status (without running or waiting for
    // tasks) and records the waits ("WaitedSessions"), the cancellations and the release. The conversation's
    // CancelProcess is the session's (one "cancel"); unlike upstream's mock, the session itself also cancels and releases
    // when the conversation closes it (~SessionAdvanced), without waiting again once a wait timed out.

    /// <summary>A conversation on the scripted engine whose waits fail with "Session stalled".</summary>
    private (Engine.Engine Engine, ConversationT Conversation, ExecutionManager.TimeoutForTesting Em) CreateStalledConversation(
        ConversationConfig? config = null, ScriptedLlmExecutor? executor = null)
    {
        var engine = CreateFakeEngine(executor ?? CreateExecutor());
        var em = new ExecutionManager.TimeoutForTesting { WaitStatus = new LiteRtLmException(StatusCode.DeadlineExceeded, "Session stalled") };
        engine.ExecutionManager.Timeout = em;
        return (engine, ConversationT.Create(engine, config ?? CreateConfig()), em);
    }

    [Fact]
    public void WaitUntilDonePropagatesSessionError()
    {
        var (engine, conversation, em) = CreateStalledConversation();
        em.WaitStatus = LiteRtLmException.Internal("session failed");
        AssertStatus(Assert.ThrowsAny<LiteRtLmException>(conversation.WaitUntilDone), StatusCode.Internal, "session failed");
        Assert.Equal([conversation.Session.SessionId], em.WaitedSessions);
        engine.ExecutionManager.Timeout = null;
        conversation.Dispose();
    }

    [Fact]
    public void SendMessageTimeoutCancelsAndAvoidsStackUseAfterFree()
    {
        var executor = CreateExecutor().AddReply("Hi");
        var (engine, conversation, em) = CreateStalledConversation(executor: executor);
        int sessionId = conversation.Session.SessionId;
        AssertStatus(Assert.ThrowsAny<LiteRtLmException>(() => conversation.SendMessage(User("Hello"))), StatusCode.DeadlineExceeded);
        // The wait of the prefill timed out: the conversation cancelled the session.
        Assert.Equal([sessionId], em.WaitedSessions);
        Assert.Equal(["cancel"], em.Events);

        // SendMessage has returned; the late callback of the cancelled prefill (the held task, run once the seam is
        // removed) must not touch its state, and removes the turn from the history.
        engine.ExecutionManager.Timeout = null;
        engine.WaitUntilDone(Timeout);
        Assert.Empty(executor.Prefills);
        Assert.Empty(conversation.History);

        // ~Conversation cancels again without waiting (the wait timed out), and so does ~SessionAdvanced.
        var em2 = new ExecutionManager.TimeoutForTesting();
        engine.ExecutionManager.Timeout = em2;
        conversation.Dispose();
        Assert.Empty(em2.WaitedSessions);
        Assert.Equal(["cancel", "cancel", "release"], em2.Events);
    }

    [Fact]
    public async Task DestroyWhileDecodeInFlightWithChannelFilteringDoesNotCrash()
    {
        var executor = CreateExecutor().AddReply("<|channel>thought\nhmm<channel|>Beijing");
        using var decodeStarted = new ManualResetEventSlim();
        using var releaseDecode = new ManualResetEventSlim();
        executor.OnDecode = step =>
        {
            if (step != 0) return;
            decodeStarted.Set();
            Assert.True(releaseDecode.Wait(Timeout));
        };
        var conversation = CreateConversation(executor, ChannelFilteringConfig(TestJinjaPromptTemplate, enableRewinding: true));
        var turn = conversation.SendMessageAsync(User("How about China?"));
        Assert.True(decodeStarted.Wait(Timeout));
        // Disposing while the decode is in flight waits, so that the completion (the checkpoint rewind and the KV-cache
        // refill) finishes while the session is alive.
        conversation.OnDisposeWaitForTesting = releaseDecode.Set;
        conversation.Dispose();
        Assert.True(conversation.Session.IsClosed);
        Assert.Equal(2, conversation.History.Count);
        Assert.Equal("hmm", (string?)conversation.History[1]["channels"]?["thought"]);
        Assert.Equal([$"SetCurrentStep({executor.Prefills[0].Length})"], executor.ContextOps);
        Assert.Equal(2, executor.Prefills.Count);
        Assert.Contains("Beijing", PrefilledText(executor, 1));
        Assert.Equal("Beijing", Text(await turn));
        // A turn after the conversation was closed fails.
        AssertStatus(Assert.ThrowsAny<LiteRtLmException>(() => conversation.SendMessage(User("Hello"))), StatusCode.FailedPrecondition);
    }

    [Fact]
    public void DestroyCancelsWhenWaitUntilDoneFails()
    {
        var (_, conversation, em) = CreateStalledConversation();
        conversation.Dispose();
        // One wait (~Conversation's), which failed: cancelled (CancelProcess), then ~SessionAdvanced cancels and releases
        // without waiting again.
        Assert.Equal([conversation.Session.SessionId], em.WaitedSessions);
        Assert.Equal(["cancel", "cancel", "release"], em.Events);
    }

    [Fact]
    public void DestroyAfterWaitTimeoutSkipsSecondWaitAndCancels()
    {
        // Case 1: WaitUntilDone times out -> Dispose skips WaitUntilDone and cancels directly.
        {
            var (_, conversation, em) = CreateStalledConversation();
            AssertStatus(Assert.ThrowsAny<LiteRtLmException>(conversation.WaitUntilDone), StatusCode.DeadlineExceeded);
            conversation.Dispose();
            Assert.Equal([conversation.Session.SessionId], em.WaitedSessions);
            Assert.Equal(["cancel", "cancel", "release"], em.Events);
        }

        // Case 2: a later WaitUntilDone succeeds -> Dispose waits normally and doesn't cancel.
        {
            var (_, conversation, em) = CreateStalledConversation();
            int sessionId = conversation.Session.SessionId;
            AssertStatus(Assert.ThrowsAny<LiteRtLmException>(conversation.WaitUntilDone), StatusCode.DeadlineExceeded);
            em.WaitStatus = null;
            conversation.WaitUntilDone();
            conversation.Dispose();
            // The two explicit waits, then ~Conversation's and ~SessionAdvanced's.
            Assert.Equal([sessionId, sessionId, sessionId, sessionId], em.WaitedSessions);
            Assert.Empty(em.CancelledSessions);
            Assert.Equal(["release"], em.Events);
        }
    }

    [Fact]
    public void CreatePrefacePrefillTimeoutSkipsSecondWaitInDestructor()
    {
        var engine = CreateFakeEngine(CreateExecutor());
        var em = new ExecutionManager.TimeoutForTesting { WaitStatus = new LiteRtLmException(StatusCode.DeadlineExceeded, "Preface prefill stalled") };
        engine.ExecutionManager.Timeout = em;
        var config = CreateConfig();
        config.Preface = new JsonPreface { Messages = new JsonArray(Message("system", "You are a helpful assistant.")) };
        config.PrefillPrefaceOnInit = true;
        AssertStatus(Assert.ThrowsAny<LiteRtLmException>(() => ConversationT.Create(engine, config)), StatusCode.DeadlineExceeded);
        // The only wait is the preface prefill's (RunPrefill, which cancels the session when it fails); the destroyed
        // conversation cancels without waiting again, and so does ~SessionAdvanced.
        int sessionId = Assert.Single(em.WaitedSessions);
        Assert.Equal(["cancel", "cancel", "cancel", "release"], em.Events);
        Assert.Equal([sessionId], em.ReleasedSessions);
    }
}
