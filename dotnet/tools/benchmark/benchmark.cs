#:project ../../src/LiteRT.LM/LiteRT.LM.csproj
#:property Configuration=Release
// Prefill / decode throughput of the LiteRT-LM executor, measured like upstream's Benchmark (litert_lm.Benchmark:
// prefill_tokens dummy tokens, then decode_tokens greedy steps). Prints the median of the runs after a warm-up.
//
// Usage: dotnet run --file tools/benchmark/benchmark.cs -- <model.litertlm> <prefill tokens> <decode tokens> [runs] [threads]
using System.Diagnostics;
using LiteRT.LM.Executor;
using LiteRT.LM.Schema;

string path = args[0];
int prefill = int.Parse(args[1]), decode = int.Parse(args[2]);
int runs = args.Length > 3 ? int.Parse(args[3]) : 20;
int threads = args.Length > 4 ? int.Parse(args[4]) : -1;
using var h = LitertlmHeader.Read(path);
var s = h.Sections.First(x => x.DataType == AnySectionDataType.TFLiteModel);
var model = LiteRT.Model.CreateFromFile(path, (long)s.BeginOffset, (long)s.Size);
using var e = LlmLiteRtCompiledModelExecutor.Create(new LlmExecutorSettings { NumThreads = threads }, LiteRT.Environment.Create(), model);
int[] prompt = [.. Enumerable.Range(0, prefill).Select(i => 2 + i % 1000)];
var pre = new List<double>();
var dec = new List<double>();
for (int r = 0; r < runs + 100 / Math.Max(1, decode) + 3; r++)
{
    e.Reset();
    long t0 = Stopwatch.GetTimestamp();
    e.Prefill(prompt);
    double tp = Stopwatch.GetElapsedTime(t0).TotalSeconds;
    long t1 = Stopwatch.GetTimestamp();
    for (int i = 0; i < decode; i++) e.Decode();
    double td = Stopwatch.GetElapsedTime(t1).TotalSeconds;
    pre.Add(prefill / tp);
    dec.Add(decode / td);
}
static double Median(List<double> v, int skip) { var x = v.Skip(skip).OrderBy(d => d).ToList(); return x[x.Count / 2]; }
int warm = pre.Count - runs;
Console.WriteLine($"{Path.GetFileName(path)} prefill={prefill} decode={decode}: prefill {Median(pre, warm):F0} tok/s, decode {Median(dec, warm):F0} tok/s");
