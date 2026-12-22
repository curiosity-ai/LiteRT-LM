// Port of runtime/conversation/prompt_utils.{h,cc}.
using System.Text.Json.Nodes;
using LiteRT.LM.Components;

namespace LiteRT.LM.Conversation;

/// <summary>SingleTurnTemplateRenderResult.</summary>
public readonly record struct SingleTurnTemplateRenderResult(string Text, bool IsAppendingMessage);

public static class PromptUtils
{
    private static bool IsEmptyJson(JsonNode? n) => n switch
    {
        null => true,
        JsonArray a => a.Count == 0,
        JsonObject o => o.Count == 0,
        _ => false,
    };

    /// <summary>Sets <paramref name="key"/> in the input's extra context (a null context becomes an object, like nlohmann's operator[]).</summary>
    internal static void SetExtra(PromptTemplateInput input, string key, JsonNode? value)
    {
        if (input.ExtraContext is not JsonObject o)
        {
            o = new JsonObject();
            input.ExtraContext = o;
        }
        o[key] = value;
    }

    internal static void AddMessage(PromptTemplateInput input, JsonNode message)
    {
        if (input.Messages is not JsonArray a)
        {
            a = new JsonArray();
            input.Messages = a;
        }
        a.Add(message);
    }

    /// <summary>ValidatePreface.</summary>
    public static void ValidatePreface(JsonPreface preface)
    {
        if (preface.Messages is not null)
        {
            if (preface.Messages is not JsonArray arr)
                throw LiteRtLmException.InvalidArgument("JsonPreface.messages must be a JSON array of message objects.");
            foreach (var m in arr)
                if (m is not JsonObject) throw LiteRtLmException.InvalidArgument("Each element in JsonPreface.messages must be a JSON object.");
        }
        if (preface.Tools is not null && preface.Tools is not JsonArray) throw LiteRtLmException.InvalidArgument("JsonPreface.tools must be a JSON array.");
        if (preface.ExtraContext is not null && preface.ExtraContext is not JsonObject)
            throw LiteRtLmException.InvalidArgument("JsonPreface.extra_context must be a JSON object.");
    }

    /// <summary>FillPrefaceForPromptTemplateInput.</summary>
    public static void FillPrefaceForPromptTemplateInput(JsonPreface preface, ModelDataProcessor processor, PromptTemplateInput input)
    {
        ValidatePreface(preface);
        if (preface.Messages is JsonArray msgs)
            foreach (var m in msgs) AddMessage(input, processor.MessageToTemplateInput((JsonObject)m!));
        input.Tools = preface.Tools is null ? null : processor.FormatTools(preface.Tools);
        input.ExtraContext = preface.ExtraContext?.DeepClone();
    }

    /// <summary>RenderSingleTurnTemplate: renders one message with a template that supports single turns.</summary>
    public static SingleTurnTemplateRenderResult RenderSingleTurnTemplate(ModelDataProcessor processor, List<JsonObject> history, JsonPreface preface,
        JsonObject? message, PromptTemplate promptTemplate, bool currentIsAppendingMessage, bool appendMessage, JsonObject? extraContext)
    {
        if (message is not null && (message["role"] is not JsonValue rv || !rv.TryGetValue(out string? role) || role.Length == 0))
            throw LiteRtLmException.InvalidArgument("Message must contain a non-empty string \"role\" field.");
        string prefillText = "";
        bool isFirstPart = !currentIsAppendingMessage;
        bool isLastPart = !appendMessage;
        bool newIsAppending = currentIsAppendingMessage;
        if (isFirstPart) newIsAppending = true;
        if (isLastPart) newIsAppending = false;
        bool isRoleChanged = false;
        if (history.Count > 0)
        {
            var last = history[^1];
            string? lastRole = last["role"] is JsonValue lv && lv.TryGetValue(out string? lr) ? lr : null;
            string? curRole = message?["role"] is JsonValue cv && cv.TryGetValue(out string? cr) ? cr : null;
            if (currentIsAppendingMessage && lastRole is not null && lastRole != "system" && (curRole is null || lastRole != curRole))
            {
                isRoleChanged = true;
                var closing = new PromptTemplateInput();
                var closingMessage = new JsonObject { ["role"] = lastRole, ["content"] = "" };
                SetExtra(closing, "message", processor.MessageToTemplateInput(closingMessage));
                SetExtra(closing, "is_appending_to_prefill", true);
                SetExtra(closing, "is_first_part", false);
                SetExtra(closing, "is_last_part", true);
                closing.AddGenerationPrompt = false;
                StripBlobsFromTemplateInput(closing);
                prefillText += promptTemplate.Apply(closing);
            }
        }
        else
        {
            var prefaceInput = new PromptTemplateInput();
            FillPrefaceForPromptTemplateInput(preface, processor, prefaceInput);
            if (!IsEmptyJson(preface.Messages) || !IsEmptyJson(preface.Tools) || preface.ExtraContext is not null)
            {
                if (processor.PushDummyUserMessageToPreface())
                    AddMessage(prefaceInput, processor.MessageToTemplateInput(new JsonObject { ["role"] = "user", ["content"] = "" }));
                prefaceInput.AddGenerationPrompt = false;
                if (extraContext is not null)
                    foreach (var (k, v) in extraContext) SetExtra(prefaceInput, k, v?.DeepClone());
                StripBlobsFromTemplateInput(prefaceInput);
                prefillText += promptTemplate.Apply(prefaceInput);
            }
        }
        if (message is not null)
        {
            var input = new PromptTemplateInput();
            SetExtra(input, "message", processor.MessageToTemplateInput(message));
            SetExtra(input, "is_appending_to_prefill", true);
            SetExtra(input, "is_first_part", isFirstPart || isRoleChanged);
            SetExtra(input, "is_last_part", isLastPart);
            input.AddGenerationPrompt = !newIsAppending;
            if (extraContext is not null)
                foreach (var (k, v) in extraContext) SetExtra(input, k, v?.DeepClone());
            StripBlobsFromTemplateInput(input);
            prefillText += promptTemplate.Apply(input);
        }
        return new SingleTurnTemplateRenderResult(prefillText, newIsAppending);
    }

    private static void StripBlobs(JsonNode? json)
    {
        if (json is JsonArray a)
        {
            foreach (var item in a) StripBlobs(item);
        }
        else if (json is JsonObject o)
        {
            if (o["type"] is JsonValue t && t.TryGetValue(out string? type) && type is "image" or "audio") o.Remove("blob");
            foreach (var (_, v) in o) StripBlobs(v);
        }
    }

    /// <summary>StripBlobsFromTemplateInput: media blobs never reach the template.</summary>
    public static void StripBlobsFromTemplateInput(PromptTemplateInput input)
    {
        StripBlobs(input.Messages);
        if (input.ExtraContext is JsonObject o && o.ContainsKey("message")) StripBlobs(o["message"]);
    }
}
