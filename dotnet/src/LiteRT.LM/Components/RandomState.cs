// Port of runtime/components/random_state.{h,cc} and the standard engines it uses:
// std::default_random_engine (= std::minstd_rand in libc++, which LiteRT-LM's releases are built with) and
// std::mt19937_64.
namespace LiteRT.LM.Components;

/// <summary>
/// The 31-bit Lehmer engines <c>std::minstd_rand0</c> (x = 16807·x mod (2^31 − 1)) and <c>std::minstd_rand</c>
/// (multiplier 48271), with the standard library's <c>generate_canonical&lt;double, 53&gt;</c> /
/// <c>uniform_real_distribution&lt;double&gt;</c> on top.
/// </summary>
public abstract class MinstdEngine
{
    public const ulong Min = 1, Max = 2147483646;
    private const ulong M = 2147483647;
    private readonly ulong _a;
    private ulong _x;

    /// <summary><c>linear_congruential_engine(result_type s)</c>: <c>s mod m</c>, or 1 if that is 0.</summary>
    protected MinstdEngine(ulong multiplier, ulong seed)
    {
        _a = multiplier;
        Seed(seed);
    }

    public void Seed(ulong s)
    {
        _x = s % M;
        if (_x == 0) _x = 1;
    }

    public ulong Next()
    {
        _x = _a * _x % M;
        return _x;
    }

    public MinstdEngine Clone() => (MinstdEngine)MemberwiseClone();

    /// <summary>
    /// <c>std::generate_canonical&lt;double, 53&gt;</c>: two draws, (g1 − min) + (g2 − min)·R, divided by R², with
    /// R = max − min + 1. libstdc++ and libc++ agree on it; libstdc++ also maps a result of 1 to the largest double
    /// below 1, which cannot happen for these engines (the largest sum is (R − 1)·(R + 1) &lt; R²).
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

/// <summary><c>std::minstd_rand0</c>: libstdc++'s <c>std::default_random_engine</c>.</summary>
public sealed class MinstdRand0(ulong seed) : MinstdEngine(16807, seed)
{
    /// <summary>The engine built from an <c>int32_t</c> seed, which converts to the 64-bit result type.</summary>
    public static MinstdRand0 FromInt32(int seed) => new(unchecked((ulong)(long)seed));
}

/// <summary>
/// <c>std::minstd_rand</c>: libc++'s <c>std::default_random_engine</c>.
/// Port note: upstream's sampling stream is a <c>std::default_random_engine</c>, whose type the standard leaves to the
/// library. LiteRT-LM's released binaries are built with clang and libc++ (the wheel's draws match this engine and
/// not libstdc++'s), so the port uses libc++'s choice.
/// </summary>
public sealed class MinstdRand(ulong seed) : MinstdEngine(48271, seed)
{
    /// <summary>
    /// The engine built from an <c>int32_t</c> seed. Its result type, <c>uint_fast32_t</c>, is 64-bit on LP64 Linux and
    /// Android, so a negative seed wraps modulo 2^64 before the reduction modulo 2^31 − 1.
    /// </summary>
    public static MinstdRand FromInt32(int seed) => new(unchecked((ulong)(long)seed));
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

    private Mt19937_64(ulong[] mt, int i)
    {
        _mt = mt;
        _i = i;
    }

    /// <summary>A copy with its own state (MemberwiseClone would share the state array).</summary>
    public Mt19937_64 Clone() => new((ulong[])_mt.Clone(), _i);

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
    public MinstdRand Sampling { get; private init; } = new(1);
    public Mt19937_64 DrafterLenience { get; private init; } = new();
    public Mt19937_64 DraftVerifierLenience { get; private init; } = new();

    private static Mt19937_64 SaltedEngine(int seed, ulong salt) => new((ulong)(uint)seed ^ salt);

    /// <summary>Port of <c>RandomState::FromSeed</c>.</summary>
    public static RandomState FromSeed(int seed) => new()
    {
        Sampling = MinstdRand.FromInt32(seed),
        DrafterLenience = SaltedEngine(seed, 0x4c454e49),       // "LENI"
        DraftVerifierLenience = SaltedEngine(seed, 0x44524654), // "DRFT"
    };

    public RandomState Clone() => new()
    {
        Sampling = (MinstdRand)Sampling.Clone(), DrafterLenience = DrafterLenience.Clone(), DraftVerifierLenience = DraftVerifierLenience.Clone(),
    };
}
