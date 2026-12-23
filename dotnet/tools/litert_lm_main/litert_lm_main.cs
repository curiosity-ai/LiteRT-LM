#:project ../../src/LiteRT.LM/LiteRT.LM.csproj
#:property Configuration=Release
// Port of runtime/engine/litert_lm_main.cc: loads a model, sends one prompt to a conversation, streams the reply and
// prints prefill / decode timings.
//
// Usage: dotnet run --file tools/litert_lm_main/litert_lm_main.cs -- --model_path=<model.litertlm>
//            [--input_prompt=<text> | --input_prompt_file=<path>] [--backend=cpu] [--max_num_tokens=N]
//            [--num_cpu_threads=N] [--max_output_tokens=N]
//
// Port note: upstream defaults --backend to gpu; the port's executor runs on the CPU, so the default is cpu and other
// backends are rejected. Upstream prints its BenchmarkInfo; the port prints the time to first token, the prefill and
// decode token counts and the decode rate, measured around the streamed reply.
using System.Diagnostics;
using System.Text.Json.Nodes;
using LiteRT.LM.Conversation;
using LiteRT.LM.Engine;

var flags = new Dictionary<string, string>(StringComparer.Ordinal);
foreach (string a in args)
{
    if (!a.StartsWith("--", StringComparison.Ordinal)) return Fail($"Unexpected argument {a}.");
    int eq = a.IndexOf('=');
    flags[eq < 0 ? a[2..] : a[2..eq]] = eq < 0 ? "true" : a[(eq + 1)..];
}
string Flag(string name, string dflt) => flags.TryGetValue(name, out var v) ? v : dflt;
int IntFlag(string name, int dflt) => flags.TryGetValue(name, out var v) ? int.Parse(v) : dflt;

string modelPath = Flag("model_path", "");
if (modelPath.Length == 0) return Fail("Model path is empty.");
string backend = Flag("backend", "cpu");
if (!backend.Equals("cpu", StringComparison.OrdinalIgnoreCase)) return Fail($"Unsupported backend: {backend} (the port runs on the CPU).");
string prompt = Flag("input_prompt", ""), promptFile = Flag("input_prompt_file", "");
if (prompt.Length > 0 && promptFile.Length > 0) return Fail("Only one of --input_prompt and --input_prompt_file can be specified.");
if (promptFile.Length > 0)
{
    if (!File.Exists(promptFile)) return Fail($"Could not open file {promptFile}");
    prompt = File.ReadAllText(promptFile);
}
if (prompt.Length == 0) prompt = "What is the tallest building in the world?";

var settings = new EngineSettings { ModelPath = modelPath, MaxNumTokens = Math.Max(0, IntFlag("max_num_tokens", 0)) };
int threads = IntFlag("num_cpu_threads", 0);
if (threads > 0) settings.NumThreads = threads;
try
{
    using var engine = Engine.Create(settings);
    var conversation = Conversation.Create(engine);
    Console.WriteLine($"input_prompt: {prompt}");
    var optional = new OptionalArgs();
    int maxOutput = IntFlag("max_output_tokens", 0);
    if (maxOutput > 0) optional.MaxOutputTokens = maxOutput;
    var message = new JsonObject { ["role"] = "user", ["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = prompt }) };

    int before = conversation.GetTokenCount();
    // The tokens the turn prefills: the rendered message, and the start token on an empty session.
    int prefillTokens = engine.Tokenizer.TextToTokenIds(conversation.RenderMessageIntoString(message, optional)).Length
        + (before == 0 && conversation.Session.Config.StartTokenId >= 0 ? 1 : 0);
    long start = Stopwatch.GetTimestamp();
    double firstChunk = double.NaN;
    await foreach (var m in conversation.SendMessageStreamAsync(message, optional))
    {
        if (EndOfTurn.IsEndOfTurnMessage(m))
        {
            Console.WriteLine();
            break;
        }
        if (double.IsNaN(firstChunk)) firstChunk = Stopwatch.GetElapsedTime(start).TotalSeconds;
        // Port note: upstream iterates (*message)["content"] with nlohmann::json, where a missing key is an empty
        // null, so chunks without content (e.g. a thinking channel) print nothing.
        if (m["content"] is JsonArray content)
            foreach (var c in content) Console.Write((string?)c!["text"]);
        Console.Out.Flush();
    }
    double total = Stopwatch.GetElapsedTime(start).TotalSeconds;
    int after = conversation.GetTokenCount();
    int replyTokens = Math.Max(0, after - before - prefillTokens);
    Console.WriteLine();
    Console.WriteLine($"Prefill tokens: {prefillTokens}");
    Console.WriteLine($"Decode tokens: {replyTokens}");
    if (!double.IsNaN(firstChunk))
    {
        Console.WriteLine($"Time to first token: {firstChunk:F3} s");
        if (replyTokens > 1) Console.WriteLine($"Decode speed: {(replyTokens - 1) / Math.Max(1e-9, total - firstChunk):F1} tokens/s");
    }
    return 0;
}
catch (LiteRT.LM.LiteRtLmException e)
{
    return Fail($"{e.Code}: {e.Message}");
}

static int Fail(string message)
{
    Console.Error.WriteLine($"Error: {message}");
    return 1;
}
