// Port of python/litert_lm_builder/litertlm_peek.py: prints the header, system metadata and sections of a LiteRT-LM
// file (metadata protos in text format), and optionally dumps every section to a directory together with a
// model.toml that LitertLmFileBuilder.FromTomlFile packs again (the builder's unpack).
// Port note: the header is read with LiteRT.LM.Schema's LitertlmHeader, which verifies the FlatBuffer (Python's
// reader does not) and rejects a header without section metadata.
using System.Globalization;
using System.Text;
using Google.Protobuf;
using Litert.Lm.Proto;
using LiteRT.LM.Schema;

namespace LiteRT.LM.Builder;

/// <summary>Port of <c>litertlm_peek</c>.</summary>
public static class LitertlmPeek
{
    private const string AnsiBold = "\u001b[1m";
    private const string AnsiReset = "\u001b[0m";
    private const int IndentSpaces = 2;
    internal const int DumpChunkSizeBytes = 1024 * 1024;

    /// <summary>Port of <c>print_boxed_title</c>.</summary>
    public static void PrintBoxedTitle(TextWriter output, string title, int boxWidth = 50)
    {
        string topBottom = "+" + new string('-', boxWidth - 2) + "+";
        int left = (boxWidth - 2 - title.Length) / 2;
        int right = boxWidth - 2 - title.Length - left;
        output.Write($"{topBottom}\n|{new string(' ', Math.Max(left, 0))}{title}{new string(' ', Math.Max(right, 0))}|\n{topBottom}\n");
    }

    private static bool UseColor(TextWriter output) => ReferenceEquals(output, Console.Out) && !Console.IsOutputRedirected;

    /// <summary>Port of <c>print_key_value_pair</c>.</summary>
    public static void PrintKeyValuePair(LiteRT.LM.Schema.KeyValuePair kvp, TextWriter output, int indentLevel)
    {
        string indent = new(' ', indentLevel * IndentSpaces);
        if (kvp.IsNull)
        {
            output.Write($"{indent}KeyValuePair: nullptr\n");
            return;
        }
        bool color = UseColor(output);
        string bold = color ? AnsiBold : "", reset = color ? AnsiReset : "";
        output.Write($"{indent}{bold}Key{reset}: {kvp.Key ?? "None"}, ");
        var (value, dtype) = GetKvpValueAndType(kvp);
        if (dtype == "Unknown")
        {
            output.Write(kvp.ValueType == VDataType.None ? $"{bold}Value{reset}: <null>\n" : $"{bold}Value{reset} (Unknown Type)\n");
            return;
        }
        if (dtype is "Float32" or "Double")
            output.Write($"{bold}Value{reset} ({dtype}): {Convert.ToDouble(value, CultureInfo.InvariantCulture).ToString("F4", CultureInfo.InvariantCulture)}\n");
        else
            output.Write($"{bold}Value{reset} ({dtype}): {PyStr(value)}\n");
    }

    // str(value) in Python.
    private static string PyStr(object? value) => value switch
    {
        null => "None",
        bool b => b ? "True" : "False",
        float f => TextFormat.PythonFloatRepr(f),
        double d => TextFormat.PythonFloatRepr(d),
        _ => Convert.ToString(value, CultureInfo.InvariantCulture)!,
    };

    /// <summary>Port of <c>read_litertlm_header</c>: reads the header (and writes the version line).</summary>
    public static LitertlmHeader ReadLitertlmHeader(string filePath, TextWriter output)
    {
        using (var fs = File.OpenRead(filePath))
        {
            Span<byte> magic = stackalloc byte[8];
            int n = fs.ReadAtLeast(magic, 8, throwOnEndOfStream: false);
            if (n != 8 || !magic.SequenceEqual(LitertlmCore.HeaderMagicBytes))
                throw new ArgumentException($"Invalid magic number: {Encoding.Latin1.GetString(magic[..n])}");
        }
        var header = LitertlmHeader.Read(filePath);
        output.Write($"LiteRT-LM Version: {header.MajorVersion}.{header.MinorVersion}.{header.PatchVersion}\n\n");
        return header;
    }

    /// <summary>Port of <c>get_model_type</c>: the string <c>model_type</c> item of a section, if any.</summary>
    public static string? GetModelType(SectionObject section)
    {
        if (!section.HasItems) return null;
        var items = section.Items;
        for (int j = 0; j < items.Length; j++)
        {
            var item = items[j];
            if (item.IsNull || item.Key != "model_type" || item.ValueType != VDataType.StringValue) continue;
            string? v = item.ValueAsStringValue.Value;
            return string.IsNullOrEmpty(v) ? null : v;
        }
        return null;
    }

    private static string TfLiteModelFilename(SectionObject section, int index)
    {
        string name = $"Section{index}_TFLiteModel";
        if (GetModelType(section) is { } mt) name += $"_{mt}";
        return name + ".tflite";
    }

    internal static string TfLiteWeightFilename(SectionObject section, int index)
    {
        string name = $"Section{index}_TFLiteWeights";
        if (GetModelType(section) is { } mt) name += $"_{mt}";
        return name + ".weight";
    }

    private static byte[] ReadRange(FileStream file, ulong begin, ulong end)
    {
        file.Seek((long)begin, SeekOrigin.Begin);
        var data = new byte[end - begin];
        file.ReadExactly(data);
        return data;
    }

    // _dump_proto_section.
    private static string? DumpProtoSection(FileStream file, SectionObject section, string? dumpFilesDir, TextWriter output, MessageParser parser,
        Action<IMessage>? onParsed = null)
    {
        var message = parser.ParseFrom(ReadRange(file, section.BeginOffset, section.EndOffset));
        string protoName = message.Descriptor.Name;
        string pad = new(' ', IndentSpaces), pad2 = new(' ', 2 * IndentSpaces);
        output.Write($"{pad}<<<<<<<< start of {protoName}\n");
        string debug = TextFormat.MessageToString(message);
        foreach (var line in SplitLines(debug)) output.Write($"{pad2}{line}\n");
        output.Write($"{pad}>>>>>>>> end of {protoName}\n");
        onParsed?.Invoke(message);
        if (!string.IsNullOrEmpty(dumpFilesDir))
        {
            string fileName = $"{protoName}Proto.pbtext";
            string filePath = Path.Combine(dumpFilesDir, fileName);
            File.WriteAllText(filePath, debug);
            output.Write($"{pad}{fileName} dumped to: {filePath}\n");
            return fileName;
        }
        return null;
    }

    // str.splitlines() for '\n'-separated text.
    private static IEnumerable<string> SplitLines(string s)
    {
        if (s.Length == 0) yield break;
        var lines = s.Split('\n');
        int count = s.EndsWith('\n') ? lines.Length - 1 : lines.Length;
        for (int i = 0; i < count; i++) yield return lines[i];
    }

    // _dump_section_bytes.
    private static void DumpSectionBytes(FileStream file, SectionObject section, string filePath) =>
        DumpSectionBytes(file, section.BeginOffset, section.EndOffset, filePath);

    /// <summary>Port of <c>_dump_section_bytes</c>: copies the bytes [begin, end) of <paramref name="file"/> to
    /// <paramref name="filePath"/> in chunks of at most 1 MiB.</summary>
    internal static void DumpSectionBytes(Stream file, ulong begin, ulong end, string filePath, int chunkSize = DumpChunkSizeBytes)
    {
        if (end < begin) throw new ArgumentException($"Invalid section offsets: begin={begin}, end={end}");
        file.Seek((long)begin, SeekOrigin.Begin);
        long remaining = (long)(end - begin);
        using var output = File.Create(filePath);
        var buffer = new byte[(int)Math.Min(chunkSize, Math.Max(remaining, 1))];
        while (remaining > 0)
        {
            int n = file.Read(buffer, 0, (int)Math.Min(buffer.Length, remaining));
            if (n == 0) break;
            output.Write(buffer, 0, n);
            remaining -= n;
        }
    }

    private static string? DumpSectionContent(FileStream file, SectionObject section, int index, string? dumpFilesDir, TextWriter output,
        Func<SectionObject, int, string> filename)
    {
        if (string.IsNullOrEmpty(dumpFilesDir)) return null;
        string name = filename(section, index);
        string path = Path.Combine(dumpFilesDir, name);
        DumpSectionBytes(file, section, path);
        output.Write($"{new string(' ', IndentSpaces)}{name} dumped to: {path}\n");
        return name;
    }

    // _get_generic_section_file_extension.
    private static string GenericSectionFileExtension(string dataType) => dataType switch
    {
        "SP_Tokenizer" => ".spiece",
        "HF_Tokenizer_Zlib" => ".zlib",
        _ => ".bin",
    };

    // _dump_generic_section.
    private static string? DumpGenericSection(FileStream file, SectionObject section, int index, string? dumpFilesDir, TextWriter output)
    {
        if (string.IsNullOrEmpty(dumpFilesDir)) return null;
        string dataType = LitertlmCore.AnySectionDataTypeToString(section.DataType);
        string name = $"Section{index}_{dataType}{GenericSectionFileExtension(dataType)}";
        string path = Path.Combine(dumpFilesDir, name);
        DumpSectionBytes(file, section, path);
        output.Write($"{new string(' ', IndentSpaces)}Section{index}_{dataType} dumped to: {path}\n");
        return name;
    }

    /// <summary>Port of <c>_get_kvp_value_and_type</c>: the value and the name of its type.</summary>
    public static (object? Value, string Type) GetKvpValueAndType(LiteRT.LM.Schema.KeyValuePair kvp) => kvp.ValueType switch
    {
        VDataType.StringValue => (kvp.ValueAsStringValue.Value, "String"),
        VDataType.UInt8 => (kvp.ValueAsUInt8.Value, "UInt8"),
        VDataType.Int8 => (kvp.ValueAsInt8.Value, "Int8"),
        VDataType.UInt16 => (kvp.ValueAsUInt16.Value, "UInt16"),
        VDataType.Int16 => (kvp.ValueAsInt16.Value, "Int16"),
        VDataType.UInt32 => (kvp.ValueAsUInt32.Value, "UInt32"),
        VDataType.Int32 => (kvp.ValueAsInt32.Value, "Int32"),
        VDataType.UInt64 => (kvp.ValueAsUInt64.Value, "UInt64"),
        VDataType.Int64 => (kvp.ValueAsInt64.Value, "Int64"),
        VDataType.Double => (kvp.ValueAsDouble.Value, "Double"),
        VDataType.Bool => (kvp.ValueAsBool.Value, "Bool"),
        VDataType.Float32 => (kvp.ValueAsFloat32.Value, "Float32"),
        _ => (null, "Unknown"),
    };

    /// <summary>Port of <c>kvp_to_dict</c>.</summary>
    public static (string? Key, object? Value, string ValueType) KvpToDict(LiteRT.LM.Schema.KeyValuePair kvp)
    {
        var (value, type) = GetKvpValueAndType(kvp);
        return (kvp.Key, value, type);
    }

    // _format_toml_value.
    private static string FormatTomlValue(object? value) => value switch
    {
        string s => "\"" + s.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", "\\n").Replace("\r", "\\r") + "\"",
        bool b => b ? "true" : "false",
        null => "\"\"",
        _ => PyStr(value),
    };

    // A Python dict: insertion-ordered, assignment to an existing key keeps its place.
    private sealed class OrderedInfo
    {
        public readonly List<(string Key, object? Value)> Items = [];

        public object? this[string key]
        {
            set
            {
                int i = Items.FindIndex(e => e.Key == key);
                if (i >= 0) Items[i] = (key, value);
                else Items.Add((key, value));
            }
        }

        public bool ContainsKey(string key) => Items.Exists(e => e.Key == key);
    }

    // _write_model_toml.
    private static void WriteModelToml(string dumpFilesDir, List<(string? Key, object? Value, string ValueType)> systemMetadata, List<OrderedInfo> sections)
    {
        var lines = new List<string>();
        if (systemMetadata.Count > 0)
        {
            lines.Add("[system_metadata]");
            lines.Add("entries = [");
            foreach (var e in systemMetadata) lines.Add($"  {{ key = \"{e.Key}\", value_type = \"{e.ValueType}\", value = {FormatTomlValue(e.Value)} }},");
            lines.Add("]");
            lines.Add("");
        }
        foreach (var section in sections)
        {
            lines.Add("[[section]]");
            foreach (var (key, value) in section.Items)
            {
                if (key == "additional_metadata")
                {
                    var list = (List<(string? Key, object? Value, string ValueType)>)value!;
                    if (list.Count == 0) continue;
                    lines.Add("additional_metadata = [");
                    foreach (var m in list) lines.Add($"  {{ key = \"{m.Key}\", value_type = \"{m.ValueType}\", value = {FormatTomlValue(m.Value)} }},");
                    lines.Add("]");
                }
                else
                {
                    lines.Add($"{key} = {FormatTomlValue(value)}");
                }
            }
            lines.Add("");
        }
        File.WriteAllText(Path.Combine(dumpFilesDir, "model.toml"), string.Join("\n", lines));
    }

    /// <summary>Port of <c>peek_litertlm_file</c>: writes the information of a LiteRT-LM file to
    /// <paramref name="output"/>; with <paramref name="dumpFilesDir"/>, also dumps every section and a model.toml
    /// there; with <paramref name="jinjaPromptTemplatePath"/>, also extracts the LLM metadata's jinja_prompt_template.</summary>
    public static void PeekLitertlmFile(string litertlmPath, string? dumpFilesDir, TextWriter output, string? jinjaPromptTemplatePath = null)
    {
        using var header = ReadLitertlmHeader(litertlmPath, output);
        var metadata = header.Metadata;
        using var file = File.OpenRead(litertlmPath);
        var tomlSystemMetadata = new List<(string? Key, object? Value, string ValueType)>();
        var tomlSections = new List<OrderedInfo>();
        bool dump = !string.IsNullOrEmpty(dumpFilesDir);
        string pad = new(' ', IndentSpaces);

        // System metadata.
        PrintBoxedTitle(output, "System Metadata");
        var system = metadata.SystemMetadata;
        if (!system.IsNull && system.HasEntries && system.Entries.Length > 0)
        {
            var entries = system.Entries;
            for (int i = 0; i < entries.Length; i++)
            {
                PrintKeyValuePair(entries[i], output, 1);
                if (dump) tomlSystemMetadata.Add(KvpToDict(entries[i]));
            }
        }
        else
        {
            output.Write(pad + "No system metadata entries.\n");
        }
        output.Write("\n");

        // Sections.
        var sectionMetadata = metadata.SectionMetadata;
        int numSections = sectionMetadata.IsNull || !sectionMetadata.HasObjects ? 0 : sectionMetadata.Objects.Length;
        PrintBoxedTitle(output, $"Sections ({numSections})");
        if (dump) Directory.CreateDirectory(dumpFilesDir!);

        bool extractedJinja = false;
        if (numSections == 0)
        {
            output.Write(pad + "<None>\n");
        }
        else
        {
            bool color = UseColor(output);
            string bold = color ? AnsiBold : "", reset = color ? AnsiReset : "";
            var objects = sectionMetadata.Objects;
            for (int i = 0; i < numSections; i++)
            {
                var section = objects[i];
                output.Write($"\n{bold}Section {i}:{reset}\n");
                output.Write(pad + "Items:\n");
                if (section.IsNull)
                {
                    output.Write(pad + "<None>\n");
                    continue;
                }
                int numItems = section.HasItems ? section.Items.Length : 0;
                if (numItems > 0)
                    for (int j = 0; j < numItems; j++) PrintKeyValuePair(section.Items[j], output, 2);
                else
                    output.Write(new string(' ', 2 * IndentSpaces) + "<None>\n");
                output.Write($"{pad}Begin Offset: {section.BeginOffset}\n");
                output.Write($"{pad}End Offset:   {section.EndOffset}\n");
                output.Write($"{pad}Data Type:    {LitertlmCore.AnySectionDataTypeToString(section.DataType)}\n");

                var info = new OrderedInfo();
                string? modelType = null;
                if (dump)
                {
                    var items = new List<(string? Key, object? Value, string ValueType)>();
                    string? backendConstraint = null;
                    for (int j = 0; j < numItems; j++)
                    {
                        var d = KvpToDict(section.Items[j]);
                        if (d.Key == "model_type") modelType = d.Value as string;
                        else if (d.Key == "backend_constraint") backendConstraint = d.Value as string;
                        else if (d.Key == "sha256") continue;
                        else items.Add(d);
                    }
                    if (items.Count > 0) info["additional_metadata"] = items;
                    if (!string.IsNullOrEmpty(modelType))
                    {
                        if (modelType.StartsWith("tf_lite_", StringComparison.Ordinal)) modelType = modelType["tf_lite_".Length..];
                        info["model_type"] = modelType;
                    }
                    if (!string.IsNullOrEmpty(backendConstraint)) info["backend_constraint"] = backendConstraint;
                }

                string? dumped;
                switch (section.DataType)
                {
                    case AnySectionDataType.LlmMetadataProto:
                        extractedJinja = true;
                        info["section_type"] = "LlmMetadata";
                        dumped = DumpProtoSection(file, section, dumpFilesDir, output, LlmMetadata.Parser, m => ExtractJinja((LlmMetadata)m, jinjaPromptTemplatePath));
                        break;
                    case AnySectionDataType.ExecutorMetadataProto:
                        info["section_type"] = "ExecutorMetadata";
                        dumped = DumpProtoSection(file, section, dumpFilesDir, output, ExecutorMetadata.Parser);
                        break;
                    case AnySectionDataType.EmbeddingMetadataProto:
                        info["section_type"] = "EmbeddingMetadata";
                        dumped = DumpProtoSection(file, section, dumpFilesDir, output, EmbeddingMetadata.Parser);
                        break;
                    case AnySectionDataType.Speech2TextMetadataProto:
                        info["section_type"] = "Speech2TextMetadata";
                        dumped = DumpProtoSection(file, section, dumpFilesDir, output, Speech2TextMetadata.Parser);
                        break;
                    case AnySectionDataType.Text2SpeechMetadataProto:
                        info["section_type"] = "Text2SpeechMetadata";
                        dumped = DumpProtoSection(file, section, dumpFilesDir, output, Text2SpeechMetadata.Parser);
                        break;
                    case AnySectionDataType.Text2ImageMetadataProto:
                        info["section_type"] = "Text2ImageMetadata";
                        dumped = DumpProtoSection(file, section, dumpFilesDir, output, Text2ImageMetadata.Parser);
                        break;
                    case AnySectionDataType.Any2AnyMetadataProto:
                        info["section_type"] = "Any2AnyMetadata";
                        dumped = DumpProtoSection(file, section, dumpFilesDir, output, Any2AnyMetadata.Parser);
                        break;
                    case AnySectionDataType.TFLiteModel:
                        info["section_type"] = "TFLiteModel";
                        info["model_type"] = modelType;
                        dumped = DumpSectionContent(file, section, i, dumpFilesDir, output, TfLiteModelFilename);
                        break;
                    case AnySectionDataType.TFLiteWeights:
                        info["section_type"] = "TFLiteWeights";
                        dumped = DumpSectionContent(file, section, i, dumpFilesDir, output, TfLiteWeightFilename);
                        break;
                    case AnySectionDataType.SpTokenizer:
                        info["section_type"] = "SP_Tokenizer";
                        dumped = DumpGenericSection(file, section, i, dumpFilesDir, output);
                        break;
                    case AnySectionDataType.HfTokenizerZlib:
                        info["section_type"] = "HF_Tokenizer";
                        dumped = DumpGenericSection(file, section, i, dumpFilesDir, output);
                        break;
                    case AnySectionDataType.GenericBinaryData:
                        info["section_type"] = "GenericBinaryData";
                        dumped = DumpGenericSection(file, section, i, dumpFilesDir, output);
                        break;
                    default:
                        dumped = DumpGenericSection(file, section, i, dumpFilesDir, output);
                        break;
                }
                if (dump && dumped != null && info.ContainsKey("section_type"))
                {
                    info["data_path"] = dumped;
                    tomlSections.Add(info);
                }
                output.Write("\n");
            }
        }

        if (!string.IsNullOrEmpty(jinjaPromptTemplatePath) && !extractedJinja)
            throw new ArgumentException("Model does not contain an LlmMetadata section to extract jinja_prompt_template.");
        if (dump) WriteModelToml(dumpFilesDir!, tomlSystemMetadata, tomlSections);
    }

    // _extract_jinja.
    private static void ExtractJinja(LlmMetadata llmMetadata, string? jinjaPromptTemplatePath)
    {
        if (string.IsNullOrEmpty(jinjaPromptTemplatePath)) return;
        if (!llmMetadata.HasJinjaPromptTemplate || llmMetadata.JinjaPromptTemplate.Length == 0)
            throw new ArgumentException("Model LlmMetadata does not contain a jinja_prompt_template.");
        string? parent = Path.GetDirectoryName(Path.GetFullPath(jinjaPromptTemplatePath));
        if (!string.IsNullOrEmpty(parent)) Directory.CreateDirectory(parent);
        File.WriteAllText(jinjaPromptTemplatePath, llmMetadata.JinjaPromptTemplate);
    }
}
