// Port of InferLlmModelType / CreateModelType (runtime/util/model_type_utils.cc) and the model type / default Jinja
// template steps of EngineSettings::MaybeUpdateAndValidate (runtime/engine/engine_settings.cc).
using Litert.Lm.Proto;

namespace LiteRT.LM.Conversation;

internal static class ModelTypeUtils
{
    // kStartTurnTokenIdsToCheck: 105 is the Gemma family's start-of-turn token.
    private static readonly int[] StartTurnTokenIdsToCheck = [105];

    private static LlmModelType Generic() => new() { GenericModel = new GenericModel() };

    private static LlmModelType CreateModelType(string startTurnText, Tokenizer.Tokenizer tokenizer)
    {
        int[] audio = tokenizer.TextToTokenIds("<start_of_audio>");
        bool isAudio = audio.Length == 1 && audio[0] == 256000;
        if (isAudio && startTurnText == "<start_of_turn>")
        {
            return new LlmModelType
            {
                Gemma3N = new Gemma3N
                {
                    StartOfImageToken = new TokenUnion { TokenStr = "<start_of_image>" },
                    EndOfImageToken = new TokenUnion { TokenStr = "<end_of_image>" },
                    ImageTensorHeight = 768,
                    ImageTensorWidth = 768,
                    StartOfAudioToken = new TokenUnion { TokenStr = "<start_of_audio>" },
                    EndOfAudioToken = new TokenUnion { TokenStr = "<end_of_audio>" },
                },
            };
        }
        if (!isAudio && startTurnText == "<start_of_turn>") return new LlmModelType { Gemma3 = new Gemma3() };
        return Generic();
    }

    /// <summary>InferLlmModelType.</summary>
    public static LlmModelType InferLlmModelType(LlmMetadata metadata, Tokenizer.Tokenizer tokenizer)
    {
        if (metadata.LlmModelType is not null) return metadata.LlmModelType;
        var modelType = Generic();
        foreach (int id in StartTurnTokenIdsToCheck)
        {
            string text;
            try
            {
                text = tokenizer.TokenIdsToText([id]);
            }
            catch (LiteRtLmException e) when (e.Code == StatusCode.DataLoss)
            {
                continue; // The id is inside an incomplete BPE sequence of a HuggingFace tokenizer.
            }
            catch (LiteRtLmException)
            {
                return modelType; // Out of range: a fake test model.
            }
            catch (ArgumentOutOfRangeException)
            {
                return modelType;
            }
            catch (IndexOutOfRangeException)
            {
                return modelType;
            }
            modelType = CreateModelType(text, tokenizer);
            if (modelType.ModelTypeCase != LlmModelType.ModelTypeOneofCase.GenericModel) break;
        }
        return modelType;
    }

    /// <summary>Fills a missing llm_model_type (inferred from the tokenizer) and jinja_prompt_template (the default one).</summary>
    public static void FillMetadataDefaults(LlmMetadata metadata, Tokenizer.Tokenizer tokenizer)
    {
        metadata.LlmModelType ??= InferLlmModelType(metadata, tokenizer);
        if (!metadata.HasJinjaPromptTemplate)
            metadata.JinjaPromptTemplate = DefaultPromptTemplates.Get(metadata.PromptTemplates ?? new PromptTemplates(), metadata.LlmModelType);
    }
}
