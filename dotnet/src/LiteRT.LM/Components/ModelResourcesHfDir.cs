// Port of runtime/components/model_resources_hf_dir.{h,cc}: the ModelResources of an unconverted Hugging Face
// checkpoint directory (config.json plus tokenizer.json / tokenizer.model, tokenizer_config.json,
// generation_config.json and chat_template.jinja, with tokenizer-compat/ fallbacks). Only the metadata and the
// tokenizer are loaded; the executor backends load the weights.
// Port note: upstream parses JSON with nlohmann::json; the port uses System.Text.Json (an integer is a JSON number
// without fraction or exponent, like nlohmann's is_number_integer).
using System.Text.Json;
using Litert.Lm.Proto;
using LiteRT.LM.Executor;
using LiteRT.LM.Tokenizer;

namespace LiteRT.LM.Components;

/// <summary>Port of <c>ModelResourcesHfDir</c>.</summary>
public sealed class ModelResourcesHfDir : ModelResources
{
    /// <summary>Port of <c>kFormatName</c>.</summary>
    public const string FormatName = "hf_dir";

    // Upper bound of the default context length (LlmMetadata::max_num_tokens).
    private const int DefaultMaxNumTokens = 4096;
    // Maximum size of the text metadata files read into memory.
    private const long MaxMetadataFileBytes = 16L * 1024 * 1024;
    // Subdirectory where some checkpoints (e.g. Qwen4) place compatibility tokenizer and chat-template files.
    private const string TokenizerCompatDir = "tokenizer-compat";

    private readonly LlmMetadata _llmMetadata;

    private ModelResourcesHfDir(string modelDir, string modelType, LlmMetadata llmMetadata)
    {
        ModelDir = modelDir;
        ModelType = modelType;
        _llmMetadata = llmMetadata;
    }

    /// <summary>Port of <c>model_dir</c>.</summary>
    public string ModelDir { get; }

    /// <summary>Port of <c>model_type</c>: <c>model_type</c> of config.json (or <c>text_config.model_type</c>), or "".</summary>
    public string ModelType { get; }

    public override LlmMetadata GetLlmMetadata() => _llmMetadata;

    private static bool IsQwen4ModelType(string modelType) => modelType is "qwen4" or "qwen4_text" or "qwen4_moe" or "qwen4_moe_text"
        or "qwen4moe" or "qwen4_exp" or "qwen4_exp_text" or "qwen4exp";

    // ---------------------------------------------------------------- file helpers (file_util)

    /// <summary>Port of <c>JoinPath</c>.</summary>
    private static string JoinPath(string path1, string path2)
    {
        if (path1.Length == 0) throw LiteRtLmException.InvalidArgument("Empty path1.");
        if (path2.Length == 0) throw LiteRtLmException.InvalidArgument("Empty path2.");
        char sep = System.IO.Path.DirectorySeparatorChar;
        if (path1[^1] == sep) return path2[0] == sep ? path1 + path2[1..] : path1 + path2;
        return path2[0] != sep ? path1 + sep + path2 : path1 + path2;
    }

    /// <summary>Port of <c>StripTrailingPathSeparators</c>.</summary>
    private static string StripTrailingPathSeparators(string path)
    {
        char sep = System.IO.Path.DirectorySeparatorChar;
        int len = path.Length;
        while (len > 1 && path[len - 1] == sep) len--;
        return path[..len];
    }

    private static string ReadFile(string path)
    {
        if (!File.Exists(path)) throw LiteRtLmException.NotFound($"Cannot open {path}");
        long size;
        try
        {
            size = new FileInfo(path).Length;
        }
        catch (IOException e)
        {
            throw LiteRtLmException.Internal($"Cannot stat {path}: {e.Message}");
        }
        if (size > MaxMetadataFileBytes)
            throw new LiteRtLmException(StatusCode.ResourceExhausted,
                $"{path} exceeds maximum metadata file size ({size} > {MaxMetadataFileBytes} bytes)");
        try
        {
            return File.ReadAllText(path);
        }
        catch (UnauthorizedAccessException)
        {
            throw new LiteRtLmException(StatusCode.PermissionDenied, $"Cannot open {path}");
        }
        catch (IOException)
        {
            throw LiteRtLmException.Internal($"Cannot open {path}");
        }
    }

    private static JsonElement ParseJsonObject(string path, string contents)
    {
        try
        {
            using var doc = JsonDocument.Parse(contents);
            if (doc.RootElement.ValueKind == JsonValueKind.Object) return doc.RootElement.Clone();
        }
        catch (JsonException)
        {
        }
        throw LiteRtLmException.InvalidArgument($"{path} does not hold a JSON object");
    }

    private static readonly JsonElement EmptyObject = JsonDocument.Parse("{}").RootElement.Clone();

    private static JsonElement ReadRequiredJsonObject(string modelDir, string name)
    {
        string path = JoinPath(modelDir, name);
        return ParseJsonObject(path, ReadFile(path));
    }

    /// <summary>Port of <c>ReadOptionalFile</c>: model_dir/name, or model_dir/tokenizer-compat/name when the root file
    /// does not exist and <paramref name="checkTokenizerCompat"/>; null if absent. Other errors propagate.</summary>
    private static (string Path, string Contents)? ReadOptionalFile(string modelDir, string name, bool checkTokenizerCompat)
    {
        string rootPath = JoinPath(modelDir, name);
        try
        {
            return (rootPath, ReadFile(rootPath));
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.NotFound)
        {
        }
        if (!checkTokenizerCompat) return null;
        string compatPath = JoinPath(JoinPath(modelDir, TokenizerCompatDir), name);
        try
        {
            return (compatPath, ReadFile(compatPath));
        }
        catch (LiteRtLmException e) when (e.Code == StatusCode.NotFound)
        {
            return null;
        }
    }

    private static JsonElement ReadOptionalJsonObject(string modelDir, string name, bool checkTokenizerCompat = false) =>
        ReadOptionalFile(modelDir, name, checkTokenizerCompat) is { } file ? ParseJsonObject(file.Path, file.Contents) : EmptyObject;

    private static string OptionalStringField(JsonElement obj, string key, string source)
    {
        if (!obj.TryGetProperty(key, out var v) || v.ValueKind == JsonValueKind.Null) return "";
        if (v.ValueKind != JsonValueKind.String) throw LiteRtLmException.InvalidArgument($"{source} field '{key}' must be a string");
        return v.GetString()!;
    }

    /// <summary>A token of tokenizer_config.json: a string, or an object with the string in <c>content</c>.</summary>
    private static string? TokenString(JsonElement config, string key)
    {
        if (!config.TryGetProperty(key, out var value)) return null;
        if (value.ValueKind == JsonValueKind.Object && !value.TryGetProperty("content", out value)) return null;
        return value.ValueKind == JsonValueKind.String && value.GetString() is { Length: > 0 } s ? s : null;
    }

    private static bool TryGetInteger(JsonElement e, out long value)
    {
        value = 0;
        if (e.ValueKind != JsonValueKind.Number) return false;
        string raw = e.GetRawText();
        return raw.IndexOfAny(['.', 'e', 'E']) < 0 && e.TryGetInt64(out value);
    }

    /// <summary>Appends the end-of-sequence token ids of a config (one id or a list of them).</summary>
    private static void AppendEosTokenIds(JsonElement config, List<int> ids)
    {
        if (!config.TryGetProperty("eos_token_id", out var v)) return;
        void Append(JsonElement id)
        {
            if (TryGetInteger(id, out long value) && value >= 0 && value <= int.MaxValue) ids.Add((int)value);
        }
        if (v.ValueKind == JsonValueKind.Array)
            foreach (var id in v.EnumerateArray()) Append(id);
        else Append(v);
    }

    private static int? NonNegativeInt(JsonElement config, string key)
    {
        if (!config.TryGetProperty(key, out var v) || !TryGetInteger(v, out long value)) return null;
        return value < 0 || value > int.MaxValue ? null : (int)value;
    }

    private static int PositiveInt(JsonElement config, string key) => NonNegativeInt(config, key) is int v && v > 0 ? v : 0;

    private static string? ExtractChatTemplate(JsonElement tokenizerConfig)
    {
        if (!tokenizerConfig.TryGetProperty("chat_template", out var t)) return null;
        if (t.ValueKind == JsonValueKind.String) return t.GetString();
        if (t.ValueKind == JsonValueKind.Array)
        {
            foreach (var entry in t.EnumerateArray())
            {
                if (entry.ValueKind != JsonValueKind.Object) continue;
                if (entry.TryGetProperty("name", out var name) && name.ValueKind == JsonValueKind.String && name.GetString() == "default" &&
                    entry.TryGetProperty("template", out var template) && template.ValueKind == JsonValueKind.String)
                    return template.GetString();
            }
        }
        return null;
    }

    /// <summary>Port of <c>ChatTemplate</c>: the raw Jinja chat template, preferring the checkpoint root
    /// (chat_template.jinja, then tokenizer_config.json) over tokenizer-compat/ (in the same order).</summary>
    private static string? ChatTemplate(string modelDir, JsonElement rootTokenizerConfig, JsonElement? cachedCompatTokenizerConfig)
    {
        if (ReadOptionalFile(modelDir, "chat_template.jinja", checkTokenizerCompat: false) is { } rootJinja) return rootJinja.Contents;
        if (ExtractChatTemplate(rootTokenizerConfig) is { } rootTemplate) return rootTemplate;
        string compatDir = JoinPath(modelDir, TokenizerCompatDir);
        if (ReadOptionalFile(compatDir, "chat_template.jinja", checkTokenizerCompat: false) is { } compatJinja) return compatJinja.Contents;
        if (cachedCompatTokenizerConfig is { } cached) return ExtractChatTemplate(cached);
        return ExtractChatTemplate(ReadOptionalJsonObject(compatDir, "tokenizer_config.json"));
    }

    // ---------------------------------------------------------------- creation

    /// <summary>Port of <c>CanLoad</c>: the assets are a local directory with config.json.</summary>
    public static bool CanLoad(ModelAssets modelAssets)
    {
        if (!modelAssets.IsDirectory() || modelAssets.Path is not { Length: > 0 } rawPath) return false;
        return File.Exists(JoinPath(StripTrailingPathSeparators(rawPath), "config.json"));
    }

    /// <summary>Port of <c>ModelResourcesHfDir::Create</c>.</summary>
    public static ModelResourcesHfDir Create(ModelAssets modelAssets)
    {
        string path = StripTrailingPathSeparators(modelAssets.GetPath());
        if (path.Length == 0) throw LiteRtLmException.InvalidArgument("ModelResourcesHfDir requires a non-empty model directory path.");
        if (!modelAssets.IsDirectory()) throw LiteRtLmException.InvalidArgument($"ModelResourcesHfDir requires a directory path: {path}");

        var config = ReadRequiredJsonObject(path, "config.json");
        var rootTokenizerConfigFile = ReadOptionalFile(path, "tokenizer_config.json", checkTokenizerCompat: false);
        JsonElement rootTokenizerConfig = EmptyObject;
        JsonElement? compatTokenizerConfig = null;
        if (rootTokenizerConfigFile is { } rootFile) rootTokenizerConfig = ParseJsonObject(rootFile.Path, rootFile.Contents);
        else compatTokenizerConfig = ReadOptionalJsonObject(JoinPath(path, TokenizerCompatDir), "tokenizer_config.json");
        JsonElement tokenizerConfig = rootTokenizerConfigFile is not null ? rootTokenizerConfig : compatTokenizerConfig!.Value;
        var generationConfig = ReadOptionalJsonObject(path, "generation_config.json");

        // Multimodal checkpoints keep the text decoder's settings in text_config.
        JsonElement textConfig = config.TryGetProperty("text_config", out var tc) && tc.ValueKind == JsonValueKind.Object ? tc : EmptyObject;

        string modelType = OptionalStringField(config, "model_type", "config.json");
        if (modelType.Length == 0) modelType = OptionalStringField(textConfig, "model_type", "config.json.text_config");

        var metadata = new LlmMetadata();
        bool addBosToken = !tokenizerConfig.TryGetProperty("add_bos_token", out var addBos) ||
            addBos.ValueKind is not (JsonValueKind.True or JsonValueKind.False) || addBos.GetBoolean();
        if (addBosToken)
        {
            if (TokenString(tokenizerConfig, "bos_token") is { } bos)
            {
                metadata.StartToken = new TokenUnion { TokenStr = bos };
            }
            else if (!tokenizerConfig.TryGetProperty("bos_token", out _))
            {
                // The numeric bos_token_id only when tokenizer_config.json omits bos_token (rather than setting it to null).
                int? bosId = NonNegativeInt(generationConfig, "bos_token_id") ?? NonNegativeInt(config, "bos_token_id") ??
                    NonNegativeInt(textConfig, "bos_token_id");
                if (bosId is int id)
                {
                    metadata.StartToken = new TokenUnion { TokenIds = new TokenIds() };
                    metadata.StartToken.TokenIds.Ids.Add(id);
                }
            }
        }

        var eosIds = new List<int>();
        AppendEosTokenIds(generationConfig, eosIds);
        AppendEosTokenIds(config, eosIds);
        AppendEosTokenIds(textConfig, eosIds);
        var seenEosIds = new HashSet<int>();
        foreach (int id in eosIds)
        {
            if (!seenEosIds.Add(id)) continue;
            var stop = new TokenUnion { TokenIds = new TokenIds() };
            stop.TokenIds.Ids.Add(id);
            metadata.StopTokens.Add(stop);
        }
        if (TokenString(tokenizerConfig, "eos_token") is { } eos) metadata.StopTokens.Add(new TokenUnion { TokenStr = eos });

        int maxPositions = Math.Max(PositiveInt(config, "max_position_embeddings"), PositiveInt(textConfig, "max_position_embeddings"));
        metadata.MaxNumTokens = maxPositions > 0 ? Math.Min(maxPositions, DefaultMaxNumTokens) : DefaultMaxNumTokens;

        if (ChatTemplate(path, rootTokenizerConfig, compatTokenizerConfig) is { } chatTemplate) metadata.JinjaPromptTemplate = chatTemplate;
        PopulateLlmMetadataForModelType(modelType, metadata);
        return new ModelResourcesHfDir(path, modelType, metadata);
    }

    /// <summary>Port of <c>PopulateLlmMetadataForModelType</c>: the model-family fields of <paramref name="metadata"/>
    /// from a Hugging Face / GGUF model_type (Qwen4 variants: the qwen4 type, the &lt;think&gt; reasoning channel and XML
    /// tool calls; anything else: generic_model).</summary>
    public static void PopulateLlmMetadataForModelType(string modelType, LlmMetadata metadata)
    {
        metadata.LlmModelType ??= new LlmModelType();
        if (IsQwen4ModelType(modelType))
        {
            metadata.LlmModelType.Qwen4 = new Qwen4();
            metadata.SupportsThinking = true;
            metadata.Channels.Add(new Channel { ChannelName = "thought", Start = "<think>", End = "</think>", IsReasoningChannel = true });
            metadata.SupportsFunctionCalling = true;
            metadata.ToolCallConfig = new ToolCallConfig
            {
                FenceStart = "<tool_call>",
                FenceEnd = "</tool_call>",
                RegexSyntax = new ToolCallConfig.Types.RegexSyntax
                {
                    ToolCallRegex = "(?s)<function=([^>\\n]+)>(.*?)</function>",
                    ArgumentRegex = "(?s)<parameter=([^>\\n]+)>\\n?(.*?)\\n?</parameter>",
                },
            };
            return;
        }
        metadata.LlmModelType.GenericModel = new GenericModel();
    }

    /// <summary>Port of <c>GetTokenizer</c>: tokenizer.json (Hugging Face) from the directory or tokenizer-compat/,
    /// falling back to tokenizer.model (SentencePiece) there.</summary>
    public override Tokenizer.Tokenizer GetTokenizer()
    {
        string compatDir = JoinPath(ModelDir, TokenizerCompatDir);
        foreach (string candidate in new[] { JoinPath(ModelDir, "tokenizer.json"), JoinPath(compatDir, "tokenizer.json") })
        {
            if (!File.Exists(candidate)) continue;
            return HuggingFaceTokenizer.CreateFromFile(candidate);
        }
        foreach (string candidate in new[] { JoinPath(ModelDir, "tokenizer.model"), JoinPath(compatDir, "tokenizer.model") })
        {
            if (!File.Exists(candidate)) continue;
            return SentencePieceTokenizer.CreateFromFile(candidate);
        }
        throw LiteRtLmException.NotFound($"Neither tokenizer.json nor tokenizer.model found in {ModelDir}");
    }
}
