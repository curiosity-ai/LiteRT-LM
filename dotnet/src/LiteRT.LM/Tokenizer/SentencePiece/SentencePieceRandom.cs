// Port of SentencePiece's random generator (src/util.{h,cc}: SetRandomGeneratorSeed, GetRandomGeneratorSeed,
// random::GetRandomGenerator) and of the distributions the samplers draw from it (absl::Uniform<float>(gen, 0, 1),
// absl::Bernoulli, std::discrete_distribution), plus libstdc++'s heap algorithms behind std::priority_queue, which
// decide the order of equal elements.
// Port notes:
// - Upstream's generator is a thread-local absl::BitGen, seeded with std::seed_seq{seed} when a seed is set. absl salts
//   the seed sequence of a BitGen with per-process entropy, so even a seeded upstream run is not reproducible across
//   processes (checked with the sentencepiece 0.2.2 wheel); the port can therefore not reproduce upstream's samples, and
//   draws from System.Random instead. Seeded, the port is deterministic: each thread's generator is created from the
//   seed, and a new SetRandomGeneratorSeed recreates the generators (upstream keeps the thread's first generator).
// - The distributions draw one double each (std::discrete_distribution: the cumulative weights searched with
//   upper_bound, as libstdc++ does; absl::Uniform: a float in [0, 1); absl::Bernoulli: u < p).
namespace LiteRT.LM.Tokenizer.SentencePiece;

/// <summary>Port of SentencePiece's random generator settings.</summary>
public static class SentencePieceRandom
{
    /// <summary>Upstream <c>kDefaultSeed</c>: no seed (the generators are seeded from entropy).</summary>
    public const uint DefaultSeed = uint.MaxValue;

    private static uint _seed = DefaultSeed;
    private static int _version;

    [ThreadStatic] private static Random? _generator;
    [ThreadStatic] private static int _generatorVersion;

    /// <summary>Port of <c>SetRandomGeneratorSeed</c>.</summary>
    public static void SetRandomGeneratorSeed(uint seed)
    {
        Volatile.Write(ref _seed, seed);
        Interlocked.Increment(ref _version);
    }

    /// <summary>Port of <c>GetRandomGeneratorSeed</c>.</summary>
    public static uint GetRandomGeneratorSeed() => Volatile.Read(ref _seed);

    /// <summary>Port of <c>random::GetRandomGenerator</c>: the calling thread's generator.</summary>
    internal static Random GetRandomGenerator()
    {
        int version = Volatile.Read(ref _version);
        if (_generator == null || _generatorVersion != version)
        {
            uint seed = GetRandomGeneratorSeed();
            _generator = seed == DefaultSeed ? new Random() : new Random(unchecked((int)seed));
            _generatorVersion = version;
        }
        return _generator;
    }

    /// <summary><c>absl::Uniform(gen, 0.0f, 1.0f)</c>: a float in [0, 1).</summary>
    internal static float UniformFloat(Random gen)
    {
        float u = (float)gen.NextDouble();
        return u < 1.0f ? u : BitConverter.Int32BitsToSingle(0x3F7FFFFF);
    }

    /// <summary><c>absl::Bernoulli(gen, p)</c>.</summary>
    internal static bool Bernoulli(Random gen, double p) => gen.NextDouble() < p;

    /// <summary><c>std::discrete_distribution&lt;int&gt;(weights)(gen)</c>.</summary>
    internal static int Discrete(Random gen, ReadOnlySpan<double> weights)
    {
        if (weights.Length < 2) return 0;
        double sum = 0;
        foreach (double w in weights) sum += w;
        if (!(sum > 0)) return 0;
        double u = gen.NextDouble();
        // libstdc++: cumulative probabilities (the last forced to 1), upper_bound of the draw.
        double cumulative = 0;
        for (int i = 0; i < weights.Length - 1; i++)
        {
            cumulative += weights[i] / sum;
            if (u < cumulative) return i;
        }
        return weights.Length - 1;
    }
}

/// <summary>A <c>std::priority_queue</c> over libstdc++'s heap algorithms (push_heap / pop_heap, __adjust_heap):
/// elements that compare equal leave it in the same order as upstream's (sentencepiece's wheels are built with GCC).
/// <paramref name="less"/> is the queue's comparator (the top is a largest element).</summary>
internal sealed class LibstdcxxPriorityQueue<T>(Func<T, T, bool> less)
{
    private readonly List<T> _heap = [];

    public int Count => _heap.Count;
    public bool IsEmpty => _heap.Count == 0;
    public T Top => _heap[0];

    private void PushHeap(int hole, int top, T value)
    {
        int parent = (hole - 1) / 2;
        while (hole > top && less(_heap[parent], value))
        {
            _heap[hole] = _heap[parent];
            hole = parent;
            parent = (hole - 1) / 2;
        }
        _heap[hole] = value;
    }

    private void AdjustHeap(int hole, int len, T value)
    {
        int top = hole, second = hole;
        while (second < (len - 1) / 2)
        {
            second = 2 * (second + 1);
            if (less(_heap[second], _heap[second - 1])) second--;
            _heap[hole] = _heap[second];
            hole = second;
        }
        if ((len & 1) == 0 && second == (len - 2) / 2)
        {
            second = 2 * (second + 1);
            _heap[hole] = _heap[second - 1];
            hole = second - 1;
        }
        PushHeap(hole, top, value);
    }

    public void Push(T value)
    {
        _heap.Add(value);
        PushHeap(_heap.Count - 1, 0, _heap[^1]);
    }

    public void Pop()
    {
        int last = _heap.Count - 1;
        if (last > 0)
        {
            var value = _heap[last];
            _heap[last] = _heap[0];
            AdjustHeap(0, last, value);
        }
        _heap.RemoveAt(last);
    }
}
