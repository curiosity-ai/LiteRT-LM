// Port of runtime/components/random_state.{h,cc} and the libstdc++ engines it uses:
// std::default_random_engine (= std::minstd_rand0) and std::mt19937_64.
namespace LiteRT.LM.Components;

/// <summary>
/// <c>std::minstd_rand0</c> (libstdc++'s <c>std::default_random_engine</c>): x = 16807 * x mod (2^31 - 1).
/// Port note: upstream's sampling streams come from this engine, so it is reproduced exactly for seeded runs.
/// </summary>
public sealed class MinstdRand0
{
    public const ulong Min = 1, Max = 2147483646;
    private const ulong M = 2147483647, A = 16807;
    private ulong _x;

    /// <summary><c>linear_congruential_engine(result_type s)</c>: <c>s mod m</c>, or 1 if that is 0.</summary>
    public MinstdRand0(ulong seed) => Seed(seed);

    /// <summary>The engine built from an <c>int32_t</c> seed, which converts to the 64-bit result type.</summary>
    public static MinstdRand0 FromInt32(int seed) => new(unchecked((ulong)(long)seed));

    public void Seed(ulong s)
    {
        _x = s % M;
        if (_x == 0) _x = 1;
    }

    public ulong Next()
    {
        _x = A * _x % M;
        return _x;
    }

    public MinstdRand0 Clone() => (MinstdRand0)MemberwiseClone();

    /// <summary>
    /// libstdc++'s <c>std::generate_canonical&lt;double, 53&gt;</c> on this engine: two draws,
    /// (g1 - min) + (g2 - min) * R, divided by R², with R = max - min + 1 (results of 1 become the largest double below 1).
    /// </summary>
    public double GenerateCanonical()
    {
        const double r = Max - Min + 1.0;
        double sum = 0.0, tmp = 1.0;
        for (int k = 0; k < 2; k++)
        {
            sum += (Next() - Min) * tmp;
            tmp *= r;
        }
        double ret = sum / tmp;
        if (ret >= 1.0) ret = Math.BitDecrement(1.0);
        return ret;
    }

    /// <summary><c>std::uniform_real_distribution&lt;double&gt;(a, b)(engine)</c>.</summary>
    public double UniformReal(double a, double b) => GenerateCanonical() * (b - a) + a;
}

/// <summary><c>std::mt19937_64</c>.</summary>
public sealed class Mt19937_64
{
    private const int N = 312, Mm = 156;
    private const ulong MatrixA = 0xB5026F5AA96619E9UL, UpperMask = 0xFFFFFFFF80000000UL, LowerMask = 0x7FFFFFFFUL;
    private readonly ulong[] _mt = new ulong[N];
    private int _i;

    public Mt19937_64(ulong seed = 5489UL)
    {
        _mt[0] = seed;
        for (int i = 1; i < N; i++) _mt[i] = 6364136223846793005UL * (_mt[i - 1] ^ (_mt[i - 1] >> 62)) + (ulong)i;
        _i = N;
    }

    public Mt19937_64 Clone()
    {
        var c = (Mt19937_64)MemberwiseClone();
        Array.Copy(_mt, c._mt, N);
        return c;
    }

    public ulong Next()
    {
        if (_i >= N)
        {
            for (int k = 0; k < N; k++)
            {
                ulong y = (_mt[k] & UpperMask) | (_mt[(k + 1) % N] & LowerMask);
                _mt[k] = _mt[(k + Mm) % N] ^ (y >> 1) ^ ((y & 1) != 0 ? MatrixA : 0);
            }
            _i = 0;
        }
        ulong x = _mt[_i++];
        x ^= (x >> 29) & 0x5555555555555555UL;
        x ^= (x << 17) & 0x71D67FFFEDA60000UL;
        x ^= (x << 37) & 0xFFF7EEE000000000UL;
        x ^= x >> 43;
        return x;
    }
}

/// <summary>Port of <c>RandomState</c>: the random engines of one session.</summary>
public sealed class RandomState
{
    public MinstdRand0 Sampling { get; private init; } = new(1);
    public Mt19937_64 DrafterLenience { get; private init; } = new();
    public Mt19937_64 DraftVerifierLenience { get; private init; } = new();

    private static Mt19937_64 SaltedEngine(int seed, ulong salt) => new((ulong)(uint)seed ^ salt);

    /// <summary>Port of <c>RandomState::FromSeed</c>.</summary>
    public static RandomState FromSeed(int seed) => new()
    {
        Sampling = MinstdRand0.FromInt32(seed),
        DrafterLenience = SaltedEngine(seed, 0x4c454e49),       // "LENI"
        DraftVerifierLenience = SaltedEngine(seed, 0x44524654), // "DRFT"
    };

    public RandomState Clone() => new()
    {
        Sampling = Sampling.Clone(), DrafterLenience = DrafterLenience.Clone(), DraftVerifierLenience = DraftVerifierLenience.Clone(),
    };
}
