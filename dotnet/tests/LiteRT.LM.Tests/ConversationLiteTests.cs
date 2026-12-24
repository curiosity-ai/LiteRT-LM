// Port of runtime/conversation/conversation_lite_test.cc.
//
// Upstream builds this test against `:conversation_lite`, whose PromptTemplate is the noop template
// (prompt_template_noop.cc), so the conversation renders its prompts with the fallback of conversation.cc
// (ApplyFallbackPromptTemplate). The port links one build only: its conversations get the noop template through
// ConversationConfig.OverwritePromptTemplate = PromptTemplate.CreateNoop(...), which takes the same fallback.
//
// Not ported (build variants the port does not have; it always links the full build):
// - HuggingFaceTokenizerIsNoopInLiteTarget, ModelWithHuggingFaceTokenizerReportsDisabledErrorInLiteTarget
//   (huggingface_tokenizer_noop), ToolUseParserLiteReturnsErrorWithoutParsers (parser_utils_lite),
//   OnlyGemmaAndGenericProcessorsAreLinkedInLiteTarget and the Unimplemented parts of
//   CreateDataProcessorConfigFromLlmModelTypeInLiteTarget (model_data_processor_factory_lite: the full factory supports
//   Qwen3, FastVLM, LFM2 and FunctionGemma). The parts of that case that hold in both builds are ported.
using System.Text.Json.Nodes;
using LiteRT.LM.Components;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;
using Litert.Lm.Proto;
using Xunit;
using ConversationT = LiteRT.LM.Conversation.Conversation;

namespace LiteRT.LM.Tests;

public sealed class ConversationLiteTests
{
    private static Engine.Engine CreateEngine(int maxNumTokens) =>
        Engine.Engine.Create(new EngineSettings { ModelPath = TestData.Runtime("test_lm.litertlm"), MaxNumTokens = maxNumTokens });

    /// <summary>The lite build's template: the noop template over the model's source.</summary>
    private static PromptTemplate NoopTemplate(Engine.Engine engine) =>
        PromptTemplate.CreateNoop(engine.LlmMetadata?.JinjaPromptTemplate ?? "");

    [Fact]
    public void PromptTemplateIsNoopInLiteTarget()
    {
        var tmpl = PromptTemplate.CreateNoop("{{ message }}");
        Assert.Equal(StatusCode.Unimplemented, Assert.Throws<LiteRtLmException>(() => tmpl.Apply(new PromptTemplateInput())).Code);
    }

    [Fact]
    public void CreateDataProcessorConfigFromLlmModelTypeInLiteTarget()
    {
        var gemma3Type = new LlmModelType { Gemma3 = new Gemma3() };
        ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(gemma3Type, null, [], null);
        ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(new LlmModelType { Gemma3N = new Gemma3N() }, null, [], null);
        ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(new LlmModelType { Gemma4 = new Gemma4() }, null, [], null);
        var genericType = new LlmModelType { GenericModel = new GenericModel() };
        ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(genericType, null, [], null);

        var textContentConfig = new TextContentConfig { Start = "<|message_model|><|content_text|>", End = "<|end_message|>" };
        ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(genericType, null, [], textContentConfig);
        Assert.Equal(StatusCode.InvalidArgument, Assert.Throws<LiteRtLmException>(() =>
            ModelDataProcessorFactory.CreateDataProcessorConfigFromLlmModelType(gemma3Type, null, [], textContentConfig)).Code);
    }

    [Fact]
    public void PositiveGemmaDataProcessorAndEngineSessionRoundTripSucceeds()
    {
        var processor = ModelDataProcessorFactory.CreateModelDataProcessor(new Gemma3DataProcessorConfig(), null);
        var userMessage = new JsonObject { ["role"] = "user", ["content"] = "Hello world!" };
        var inputData = processor.ToInputDataVector("<start_of_turn>user\nHello world!<end_of_turn>\n",
            [userMessage], new DataProcessorArguments());
        Assert.NotEmpty(inputData);

        using var engine = CreateEngine(10);
        var config = ConversationConfig.CreateDefault(engine);
        using (ConversationT.Create(engine, config)) { }

        using var session = engine.CreateSession(config.ResolvedSessionConfig);
        session.RunPrefill(inputData);
        var responses = session.RunDecode();
        Assert.NotEmpty(responses.Texts);

        var assistantMessage = processor.ToMessage(responses, new DataProcessorArguments());
        Assert.Equal("assistant", (string?)assistantMessage["role"]);
        var content = Assert.IsType<JsonArray>(assistantMessage["content"]);
        Assert.NotEmpty(content);
    }

    [Fact]
    public void ConversationSendMessageEndToEndSucceedsInLiteTarget()
    {
        using var engine = CreateEngine(32);
        var config = new ConversationConfig { OverwritePromptTemplate = NoopTemplate(engine) }.Build(engine);
        using var conversation = ConversationT.Create(engine, config);

        var response1 = conversation.SendMessage(new JsonObject { ["role"] = "user", ["content"] = "Hello!" },
            new OptionalArgs { MaxOutputTokens = 3 });
        Assert.Equal("assistant", (string?)response1["role"]);
        Assert.NotEmpty(Assert.IsType<JsonArray>(response1["content"]));

        var response2 = conversation.SendMessage(new JsonObject { ["role"] = "user", ["content"] = "Follow up" },
            new OptionalArgs { MaxOutputTokens = 3 });
        Assert.Equal("assistant", (string?)response2["role"]);
        Assert.Equal(4, conversation.History.Count);
    }

    [Fact]
    public void FallbackPromptTemplateRendersGemma3AndMultimodalMessages()
    {
        using var engine = CreateEngine(15);
        var preface = new JsonPreface
        {
            Messages = new JsonArray { new JsonObject { ["role"] = "system", ["content"] = "You are a translator." } },
        };
        var config = new ConversationConfig
        {
            Preface = preface,
            OverwriteProcessorConfig = new Gemma3DataProcessorConfig(),
            OverwritePromptTemplate = NoopTemplate(engine),
        }.Build(engine);
        using var conversation = ConversationT.Create(engine, config);

        Assert.Equal("<start_of_turn>system\nYou are a translator.<end_of_turn>\n", conversation.RenderPrefaceIntoString(new OptionalArgs()));

        var multimodalMessage = new JsonObject
        {
            ["role"] = "user",
            ["content"] = new JsonArray
            {
                new JsonObject { ["type"] = "text", ["text"] = "Translate: " },
                new JsonObject { ["type"] = "audio", ["blob"] = "dummy_audio" },
                new JsonObject { ["type"] = "image", ["blob"] = "dummy_image" },
            },
        };
        Assert.Equal(
            "<start_of_turn>system\nYou are a translator.<end_of_turn>\n" +
            "<start_of_turn>user\nTranslate: <start_of_audio><start_of_image><end_of_turn>\n" +
            "<start_of_turn>model\n",
            conversation.RenderMessageIntoString(multimodalMessage, new OptionalArgs()));
    }

    [Fact]
    public void FallbackPromptTemplateRendersGemma4AndCustomPromptTemplates()
    {
        using var engine = CreateEngine(15);
        var gemma4Config = new ConversationConfig
        {
            OverwriteProcessorConfig = new Gemma4DataProcessorConfig(),
            OverwritePromptTemplate = NoopTemplate(engine),
        }.Build(engine);
        using (var gemma4Conversation = ConversationT.Create(engine, gemma4Config))
        {
            var rendered = gemma4Conversation.RenderMessageIntoString(new JsonObject
            {
                ["role"] = "user",
                ["content"] = new JsonArray
                {
                    new JsonObject { ["type"] = "text", ["text"] = "Transcribe: " },
                    new JsonObject { ["type"] = "audio", ["blob"] = "dummy_audio" },
                },
            }, new OptionalArgs());
            Assert.Equal("<|turn>user\nTranscribe: <start_of_audio><turn|>\n<|turn>model\n", rendered);
        }

        var customSessionConfig = SessionConfig.CreateDefault();
        customSessionConfig.PromptTemplates = new PromptTemplates
        {
            User = new PromptAffixes { Prefix = "<u_start>", Suffix = "<u_end>" },
            Model = new PromptAffixes { Prefix = "<m_start>", Suffix = "<m_end>" },
        };
        var customConfig = new ConversationConfig
        {
            SessionConfig = customSessionConfig,
            OverwritePromptTemplate = NoopTemplate(engine),
        }.Build(engine);
        using var customConversation = ConversationT.Create(engine, customConfig);
        Assert.Equal("<u_start>Ping<u_end><m_start>",
            customConversation.RenderMessageIntoString(new JsonObject { ["role"] = "user", ["content"] = "Ping" }, new OptionalArgs()));
    }

    [Fact]
    public void FallbackPromptTemplateHandlesNonStringRoleAndType()
    {
        using var engine = CreateEngine(15);
        var config = new ConversationConfig
        {
            OverwriteProcessorConfig = new Gemma3DataProcessorConfig(),
            OverwritePromptTemplate = NoopTemplate(engine),
        }.Build(engine);
        using var conversation = ConversationT.Create(engine, config);

        var malformedMessage = new JsonObject
        {
            ["role"] = 123,
            ["content"] = new JsonArray
            {
                new JsonObject { ["type"] = 123 },
                new JsonObject { ["type"] = "text", ["text"] = 456 },
            },
        };
        Assert.Equal("<start_of_turn>model\n", conversation.RenderMessageIntoString(malformedMessage, new OptionalArgs()));
    }
}
