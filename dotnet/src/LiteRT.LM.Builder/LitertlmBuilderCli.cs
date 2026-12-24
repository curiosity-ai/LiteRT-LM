// Port of python/litert_lm_builder/litertlm_builder_cli.py (the command line of the builder: components given as
// subcommands, or a TOML file; unpack) and of litertlm_peek_main.py.
// Port note: argparse has no .NET counterpart; the subcommands, flags, choices and help texts are declared below and
// parsed the way the tool uses argparse (each subcommand parsed on its own, flags as `--flag value` or
// `--flag=value`, optional-value booleans).
using System.Text;

namespace LiteRT.LM.Builder;

/// <summary>Port of <c>litertlm_builder_cli</c>.</summary>
public static class LitertlmBuilderCli
{
    private sealed record Option(string[] Names, string Dest, int Nargs = 1, bool Required = false, bool Append = false,
        string[]? Choices = null, bool Lower = false, bool OptionalBool = false, bool StoreTrue = false, object? Default = null,
        string? Metavar = null, string Help = "");

    private sealed record Command(string Name, string Description, string Help, Option[] Options);

    private static Option Path(string help) => new(["--path"], "path", Required: true, Help: help);

    private static readonly Option StrMetadata = new(["--str_metadata"], "str_metadata", Nargs: 2, Append: true, Metavar: "KEY VALUE",
        Help: "A string key-value pair for the metadata. Can be specified multiple times.");

    private static Option ModelTypeOption(bool required, string help) =>
        new(["--model_type"], "model_type", Required: required, Choices: [.. LitertLmFileBuilder.GetAllTfLiteModelTypes()], Help: help);

    private static string ProtoDescription(string what) => $"Add {what} metadata to the LiteRT-LM file. Can be a text or binary proto file.";

    private static readonly Command[] Commands =
    [
        new("toml", "Add a TOML file to the LiteRT-LM file.", "Add a TOML file.", [Path("The path to the TOML file.")]),
        new("system_metadata", "Add one or more system metadata key-value pairs to the LiteRT-LM file.", "Add system metadata.",
        [
            new(["--str"], "str", Nargs: 2, Append: true, Metavar: "KEY VALUE",
                Help: "A string key-value pair for the system metadata. Can be specified multiple times."),
            new(["--int"], "int", Nargs: 2, Append: true, Metavar: "KEY VALUE",
                Help: "An integer key-value pair for the system metadata. Can be specified multiple times."),
        ]),
        new("llm_metadata", ProtoDescription("llm"), "Add llm metadata.", [Path("The path to the llm metadata file.")]),
        new("executor_metadata", ProtoDescription("executor"), "Add executor metadata.", [Path("The path to the executor metadata file."), StrMetadata]),
        new("embedding_metadata", ProtoDescription("embedding"), "Add embedding metadata.", [Path("The path to the embedding metadata file.")]),
        new("speech2text_metadata", ProtoDescription("speech2text"), "Add speech2text metadata.",
            [Path("The path to the speech2text metadata file."), StrMetadata]),
        new("text2speech_metadata", ProtoDescription("text2speech"), "Add text2speech metadata.",
            [Path("The path to the text2speech metadata file."), StrMetadata]),
        new("text2image_metadata", ProtoDescription("text2image"), "Add text2image metadata.",
            [Path("The path to the text2image metadata file."), StrMetadata]),
        new("any2any_metadata", ProtoDescription("any2any"), "Add any2any metadata.", [Path("The path to the any2any metadata file."), StrMetadata]),
        new("tflite_model", "Add a tflite model to the LiteRT-LM file.", "Add a tflite model.",
        [
            Path("The path to the tflite model file."),
            ModelTypeOption(true, "The type of the tflite model."),
            new(["--backend_constraint"], "backend_constraint", Choices: Backend.All, Lower: true,
                Help: "A list of backend constraints for the tflite model."),
            new(["--prefer_activation_type"], "prefer_activation_type", Choices: ["fp16", "fp32", "fp32_fp16", "fp16_fp32_accum"],
                Help: "The preferred activation type for the tflite model. fp16_fp32_accum requests FP16 with FP32 accumulation on GPU."),
            StrMetadata,
        ]),
        new("tflite_weights", "Add tflite weights to the LiteRT-LM file.", "Add tflite weights.",
            [Path("The path to the tflite weights file."), ModelTypeOption(true, "The type of the tflite model these weights correspond to."), StrMetadata]),
        new("sp_tokenizer", "Add a sentencepiece tokenizer to the LiteRT-LM file.", "Add a sentencepiece tokenizer.",
            [Path("The path to the sentencepiece tokenizer file."), ModelTypeOption(false, "The type of the model this tokenizer corresponds to."), StrMetadata]),
        new("hf_tokenizer", "Add a huggingface tokenizer to the LiteRT-LM file.", "Add a huggingface tokenizer.",
        [
            Path("The path to the huggingface tokenizer `tokenizer.json` file."),
            ModelTypeOption(false, "The type of the model this tokenizer corresponds to."), StrMetadata,
        ]),
        new("output", "The path to the output LiteRT-LM file.", "The path to the output LiteRT-LM file.",
        [
            Path("The path to the output LiteRT-LM file."),
            new(["--weights-in-model-graph"], "weights_in_model_graph", OptionalBool: true, Metavar: "{true,false}",
                Help: "Whether to keep TFLite weights inside each model's FlatBuffer. If false, eligible weights are moved out of every " +
                    "TFLiteModel section into TFLiteWeights sections at the end of the output file, which the web runtime requires " +
                    $"(except with the Artisan GPU backend). Defaults to {(LitertLmFileBuilder.DefaultWeightsInModelGraph ? "true" : "false")}."),
            new(["--dedupe-shared-weights"], "dedupe_shared_weights", OptionalBool: true, Metavar: "{true,false}",
                Help: "Whether to keep weight payloads that are byte-identical across TFLiteModel sections (e.g. a tied token embedding " +
                    "table) in only one model's TFLiteWeights section; the other models reference it. Setting it to true implies " +
                    "--weights-in-model-graph=false unless that flag is also set. Defaults to true when weights are not in the model graph."),
            new(["--moe-weights-in-model-graph"], "moe_weights_in_model_graph", OptionalBool: true, Default: true, Metavar: "{true,false}",
                Help: "Whether to keep the quantized expert weights and block scales of CUSTOM \"moe\" ops inside each model's FlatBuffer. " +
                    "If false, they are moved into TFLiteWeights sections when weights are not in the model graph. Only the CPU (XNNPACK) " +
                    "backend can run such models for now; the GPU backend rejects externalized \"moe\" inputs. Defaults to true."),
            new(["--validate-metadata"], "validate_metadata", StoreTrue: true, Help: "Validate mandatory LLM and Vision metadata fields."),
        ]),
        new("unpack", "Unpack a LiteRT-LM file into an output directory.", "Unpack a LiteRT-LM file.",
        [
            new(["--input", "--path", "--litertlm_file"], "input_path", Required: true, Help: "The path to the input LiteRT-LM file to unpack."),
            new(["--output", "--output_dir"], "output_dir", Required: true, Help: "The directory where unpacked files and model.toml will be saved."),
        ]),
    ];

    /// <summary>An argument error (argparse exits with status 2).</summary>
    public sealed class UsageException(string message) : Exception(message);

    /// <summary>A parsed subcommand (argparse's Namespace).</summary>
    public sealed class ParsedCommand(string command)
    {
        public string Command { get; } = command;
        public Dictionary<string, object?> Values { get; } = [];

        public string? Str(string dest) => Values.GetValueOrDefault(dest) as string;
        public List<string[]> Pairs(string dest) => Values.GetValueOrDefault(dest) as List<string[]> ?? [];
        public bool? Bool(string dest) => Values.GetValueOrDefault(dest) as bool?;
    }

    /// <summary>Runs the tool (<c>main</c>); returns the exit status.</summary>
    public static int Run(string[] args, TextWriter? stdout = null, TextWriter? stderr = null)
    {
        stdout ??= Console.Out;
        stderr ??= Console.Error;
        try
        {
            var parsed = ParseArgs(args, stdout);
            if (parsed.Count == 0) return 0;
            BuildLitertlmFile(parsed, stdout);
            return 0;
        }
        catch (HelpShown)
        {
            return 0;
        }
        catch (UsageException e)
        {
            stderr.WriteLine("usage: litertlm_builder_cli <subcommand> [options] ...");
            stderr.WriteLine($"litertlm_builder_cli: error: {e.Message}");
            return 2;
        }
        catch (Exception e) when (e is ArgumentException or InvalidOperationException or FileNotFoundException or KeyNotFoundException
                                       or FormatException or NotSupportedException or IOException or LiteRtLmException)
        {
            stderr.WriteLine($"{e.GetType().Name}: {e.Message}");
            return 1;
        }
    }

    private sealed class HelpShown : Exception;

    /// <summary>Port of <c>_build_parser().format_help()</c>.</summary>
    public static string FormatHelp()
    {
        var sb = new StringBuilder();
        sb.Append("usage: litertlm_builder_cli [-h] {").Append(string.Join(',', Commands.Select(c => c.Name))).Append("} ...\n\n");
        sb.Append("Build a LiteRT-LM file from input files and metadata.\n\npositional arguments:\n");
        sb.Append("  {").Append(string.Join(',', Commands.Select(c => c.Name))).Append("}\n");
        foreach (var c in Commands) sb.Append("    ").Append(c.Name.PadRight(22)).Append(c.Help).Append('\n');
        sb.Append("\noptions:\n  -h, --help            show this help message and exit\n");
        return sb.ToString();
    }

    private static string FormatCommandHelp(Command c)
    {
        var sb = new StringBuilder();
        sb.Append("usage: litertlm_builder_cli ").Append(c.Name).Append(" [-h]");
        foreach (var o in c.Options) sb.Append(' ').Append(o.Required ? "" : "[").Append(o.Names[0]).Append(MetavarOf(o)).Append(o.Required ? "" : "]");
        sb.Append("\n\n").Append(c.Description).Append("\n\noptions:\n  -h, --help            show this help message and exit\n");
        foreach (var o in c.Options) sb.Append("  ").Append(string.Join(", ", o.Names.Select(n => n + MetavarOf(o)))).Append("\n                        ").Append(o.Help).Append('\n');
        return sb.ToString();
    }

    private static string MetavarOf(Option o) => o.StoreTrue ? "" : o.OptionalBool ? $" [{o.Metavar}]"
        : o.Choices != null ? " {" + string.Join(',', o.Choices) + "}" : " " + (o.Metavar ?? o.Dest.ToUpperInvariant());

    /// <summary>Port of <c>_parse_args</c>: splits the arguments into subcommands and parses each.</summary>
    public static List<ParsedCommand> ParseArgs(string[] args, TextWriter? stdout = null)
    {
        stdout ??= Console.Out;
        if (args.Length == 1 && args[0] is "--help" or "-h")
        {
            stdout.Write(FormatHelp());
            stdout.WriteLine();
            return [];
        }
        // Overlapping flags (e.g. --path) belong to the subcommand they follow.
        var groups = new List<List<string>>();
        foreach (var arg in args)
        {
            if (Commands.Any(c => c.Name == arg)) groups.Add([arg]);
            else if (groups.Count == 0)
                throw new InvalidOperationException($"No subcommand found for argument: {arg}. Use --help for a list of subcommands.");
            else groups[^1].Add(arg);
        }
        return [.. groups.Select(g => ParseCommand(g, stdout))];
    }

    private static ParsedCommand ParseCommand(List<string> argv, TextWriter stdout)
    {
        var command = Commands.Single(c => c.Name == argv[0]);
        var result = new ParsedCommand(command.Name);
        foreach (var o in command.Options) result.Values[o.Dest] = o.StoreTrue ? false : o.Default;
        var unparsed = new List<string>();
        for (int i = 1; i < argv.Count; i++)
        {
            string arg = argv[i];
            if (arg is "-h" or "--help")
            {
                stdout.Write(FormatCommandHelp(command));
                throw new HelpShown();
            }
            string name = arg, inlineValue = "";
            bool hasInline = false;
            int eq = arg.IndexOf('=');
            if (arg.StartsWith("--", StringComparison.Ordinal) && eq > 0)
            {
                name = arg[..eq];
                inlineValue = arg[(eq + 1)..];
                hasInline = true;
            }
            var option = command.Options.FirstOrDefault(o => o.Names.Contains(name));
            if (option == null)
            {
                unparsed.Add(arg);
                continue;
            }
            if (option.StoreTrue)
            {
                result.Values[option.Dest] = true;
                continue;
            }
            if (option.OptionalBool)
            {
                string? v = hasInline ? inlineValue : i + 1 < argv.Count && !argv[i + 1].StartsWith("--", StringComparison.Ordinal) ? argv[++i] : null;
                result.Values[option.Dest] = v == null ? true : ParseBool(option, v);
                continue;
            }
            var values = new List<string>();
            if (hasInline) values.Add(inlineValue);
            while (values.Count < option.Nargs)
            {
                if (++i >= argv.Count || (argv[i].StartsWith("--", StringComparison.Ordinal) && values.Count == 0 && argv[i].Length > 2 && !char.IsDigit(argv[i][2])))
                    throw new UsageException($"argument {string.Join("/", option.Names)}: expected {(option.Nargs == 1 ? "one argument" : $"{option.Nargs} arguments")}");
                values.Add(argv[i]);
            }
            if (option.Lower) values = [.. values.Select(v => v.ToLowerInvariant())];
            if (option.Choices != null && !option.Choices.Contains(values[0]))
                throw new UsageException($"argument {string.Join("/", option.Names)}: invalid choice: '{values[0]}' (choose from {string.Join(", ", option.Choices.Select(c => $"'{c}'"))})");
            if (option.Append)
            {
                if (result.Values[option.Dest] is not List<string[]> list) result.Values[option.Dest] = list = [];
                list.Add([.. values]);
            }
            else
            {
                result.Values[option.Dest] = values[0];
            }
        }
        foreach (var o in command.Options)
            if (o.Required && result.Values[o.Dest] == null)
                throw new UsageException($"the following arguments are required: {string.Join("/", o.Names)}");
        if (unparsed.Count > 0) throw new ArgumentException($"Failed to parse all arguments. Unparsed args: [{string.Join(", ", unparsed.Select(u => $"'{u}'"))}]");
        return result;
    }

    // _parse_bool.
    private static bool ParseBool(Option option, string value) => value.ToLowerInvariant() switch
    {
        "true" => true,
        "false" => false,
        _ => throw new UsageException($"argument {option.Names[0]}: invalid _parse_bool value: '{value}'"),
    };

    // _get_metadata_from_args.
    private static List<Metadata>? MetadataFromArgs(ParsedCommand args)
    {
        var metadata = args.Pairs("str_metadata").Select(p => new Metadata(p[0], p[1], DType.String)).ToList();
        return metadata.Count > 0 ? metadata : null;
    }

    private static BuildOptions OutputOptions(ParsedCommand output) => new()
    {
        WeightsInModelGraph = output.Bool("weights_in_model_graph"),
        DedupeSharedWeights = output.Bool("dedupe_shared_weights"),
        MoeWeightsInModelGraph = output.Bool("moe_weights_in_model_graph") ?? true,
        ValidateMetadata = output.Bool("validate_metadata") ?? false,
    };

    /// <summary>Port of <c>_build_litertlm_file</c>: builds or unpacks a LiteRT-LM file.</summary>
    public static void BuildLitertlmFile(List<ParsedCommand> parsedArgs, TextWriter stdout)
    {
        if (parsedArgs.Any(p => p.Command == "unpack"))
        {
            if (parsedArgs.Count != 1) throw new ArgumentException("The 'unpack' subcommand cannot be combined with other subcommands.");
            var unpack = parsedArgs[0];
            string tomlPath = LitertLmFileBuilder.UnpackFile(unpack.Str("input_path")!, unpack.Str("output_dir")!);
            stdout.WriteLine($"LiteRT-LM file successfully unpacked into {unpack.Str("output_dir")} (TOML configuration saved at {tomlPath})");
            return;
        }
        string? outputPath = null;
        var options = new BuildOptions();
        LitertLmFileBuilder builder;
        if (parsedArgs.Any(p => p.Command == "toml"))
        {
            string? tomlPath = null;
            foreach (var p in parsedArgs)
            {
                switch (p.Command)
                {
                    case "output":
                        outputPath = p.Str("path");
                        options = OutputOptions(p);
                        break;
                    case "toml":
                        tomlPath = p.Str("path");
                        break;
                    default:
                        throw new ArgumentException("When using TOML, only output and toml are supported.");
                }
            }
            if (string.IsNullOrEmpty(outputPath)) throw new InvalidOperationException("Output path is required.");
            if (string.IsNullOrEmpty(tomlPath)) throw new InvalidOperationException("TOML path is required.");
            CreateOutputDirectory(outputPath);
            builder = LitertLmFileBuilder.FromTomlFile(tomlPath);
        }
        else
        {
            builder = new LitertLmFileBuilder();
            foreach (var p in parsedArgs)
            {
                string Path() => p.Str("path")!;
                ModelType? Mt() => p.Str("model_type") is { } mt ? mt : (ModelType?)null;
                switch (p.Command)
                {
                    case "system_metadata":
                        foreach (var kv in p.Pairs("str")) builder.AddSystemMetadata(new Metadata(kv[0], kv[1], DType.String));
                        foreach (var kv in p.Pairs("int"))
                            builder.AddSystemMetadata(new Metadata(kv[0], int.TryParse(kv[1], out int v) ? v
                                : throw new ArgumentException($"invalid literal for int() with base 10: '{kv[1]}'"), DType.Int32));
                        break;
                    case "llm_metadata": builder.AddLlmMetadata(Path(), MetadataFromArgs(p)); break;
                    case "executor_metadata": builder.AddExecutorMetadata(Path(), MetadataFromArgs(p)); break;
                    case "embedding_metadata": builder.AddEmbeddingMetadata(Path(), MetadataFromArgs(p)); break;
                    case "speech2text_metadata": builder.AddSpeech2TextMetadata(Path(), MetadataFromArgs(p)); break;
                    case "text2speech_metadata": builder.AddText2SpeechMetadata(Path(), MetadataFromArgs(p)); break;
                    case "text2image_metadata": builder.AddText2ImageMetadata(Path(), MetadataFromArgs(p)); break;
                    case "any2any_metadata": builder.AddAny2AnyMetadata(Path(), MetadataFromArgs(p)); break;
                    case "tflite_model":
                        builder.AddTfLiteModel(Path(), Mt()!.Value, p.Str("backend_constraint"), p.Str("prefer_activation_type"), MetadataFromArgs(p));
                        break;
                    case "tflite_weights": builder.AddTfLiteWeights(Path(), Mt()!.Value, MetadataFromArgs(p)); break;
                    case "sp_tokenizer": builder.AddSentencePieceTokenizer(Path(), Mt(), MetadataFromArgs(p)); break;
                    case "hf_tokenizer": builder.AddHfTokenizer(Path(), Mt(), MetadataFromArgs(p)); break;
                    case "output":
                        outputPath = p.Str("path");
                        options = OutputOptions(p);
                        break;
                    default: throw new ArgumentException($"Unknown subcommand: {p.Command}");
                }
            }
            if (string.IsNullOrEmpty(outputPath)) throw new InvalidOperationException("Output path is required.");
            CreateOutputDirectory(outputPath);
        }
        // Port note: the weight placement is checked before the output file is opened, so a rejected combination
        // leaves an existing output file alone.
        LitertLmFileBuilder.ResolveWeightExternalization(options.WeightsInModelGraph, options.DedupeSharedWeights);
        using (var f = new FileStream(outputPath, FileMode.Create, FileAccess.ReadWrite)) builder.Build(f, options);
        stdout.WriteLine($"LiteRT-LM file successfully created at {outputPath}");
    }

    private static void CreateOutputDirectory(string outputPath)
    {
        string? dir = System.IO.Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
    }

    /// <summary>Port of <c>litertlm_peek_main</c>: <c>--litertlm_file FILE [--dump_files_dir DIR]</c>.</summary>
    public static int PeekMain(string[] args, TextWriter? stdout = null, TextWriter? stderr = null)
    {
        stdout ??= Console.Out;
        stderr ??= Console.Error;
        string? file = null, dumpDir = null;
        for (int i = 0; i < args.Length; i++)
        {
            string a = args[i];
            string? Value(string flag) => a.StartsWith(flag + "=", StringComparison.Ordinal) ? a[(flag.Length + 1)..]
                : a == flag && i + 1 < args.Length ? args[++i] : null;
            if (a is "-h" or "--help")
            {
                stdout.WriteLine("usage: litertlm_peek [-h] --litertlm_file LITERTLM_FILE [--dump_files_dir DUMP_FILES_DIR]\n\n" +
                    "Inspect the contents of a LiteRT-LM file.");
                return 0;
            }
            if (Value("--litertlm_file") is { } f) file = f;
            else if (Value("--dump_files_dir") is { } d) dumpDir = d;
            else
            {
                stderr.WriteLine($"litertlm_peek: error: unrecognized arguments: {a}");
                return 2;
            }
        }
        if (file == null)
        {
            stderr.WriteLine("litertlm_peek: error: the following arguments are required: --litertlm_file");
            return 2;
        }
        try
        {
            LitertlmPeek.PeekLitertlmFile(file, dumpDir, stdout);
            return 0;
        }
        catch (Exception e) when (e is ArgumentException or FileNotFoundException or LiteRT.LM.Schema.LitertlmException or EndOfStreamException)
        {
            stderr.WriteLine($"Error processing file: {e.Message}");
            return 1;
        }
    }
}
