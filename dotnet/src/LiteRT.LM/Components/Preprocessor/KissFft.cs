// Port of kissfft 131.1.0 (https://github.com/mborgerding/kissfft, BSD-3-Clause), the float build used by
// AudioPreprocessorMiniAudio: kiss_fft.c (kiss_fft_alloc, kf_factor, kf_work and the radix 2/3/4/5/generic butterflies)
// and kiss_fftr.c (kiss_fftr_alloc, kiss_fftr), with the float macros of _kiss_fft_guts.h.
//
// Port note: upstream links the @kissfft "kissfftr" target (TensorFlow's kissfft.BUILD, patched by
// third_party/tensorflow/tensorflow.patch), which compiles without FIXED_POINT, USE_SIMD or OpenMP, so this is the
// scalar float code path; every operation is kept in the same order (no fused multiply-adds) so results are bit-exact.
using System.Runtime.CompilerServices;

namespace LiteRT.LM.Components.Preprocessor;

/// <summary>kiss_fft_cpx.</summary>
public struct KissFftCpx
{
    public float R;
    public float I;

    public KissFftCpx(float r, float i)
    {
        R = r;
        I = i;
    }
}

/// <summary>kiss_fft_state / kiss_fft_cfg: a complex FFT of nfft points.</summary>
public sealed class KissFft
{
    private const int MaxFactors = 32;

    private readonly int _nfft;
    private readonly bool _inverse;
    private readonly int[] _factors = new int[2 * MaxFactors];
    private readonly KissFftCpx[] _twiddles;

    /// <summary>kiss_fft_alloc.</summary>
    public KissFft(int nfft, bool inverse)
    {
        _nfft = nfft;
        _inverse = inverse;
        _twiddles = new KissFftCpx[nfft];
        for (int i = 0; i < nfft; ++i)
        {
            const double pi = 3.141592653589793238462643383279502884197169399375105820974944;
            double phase = -2 * pi * i / nfft;
            if (inverse) phase *= -1;
            _twiddles[i] = Cexp(phase);
        }
        Factor(nfft, _factors);
    }

    public int Nfft => _nfft;
    public bool Inverse => _inverse;

    /// <summary>kf_cexp: (cos(phase), sin(phase)) narrowed to float.</summary>
    internal static KissFftCpx Cexp(double phase) => new((float)Math.Cos(phase), (float)Math.Sin(phase));

    /// <summary>kf_factor: factors out powers of 4, powers of 2, then any remaining primes.</summary>
    private static void Factor(int n, int[] facbuf)
    {
        int p = 4;
        double floorSqrt = Math.Floor(Math.Sqrt((double)n));
        int k = 0;
        do
        {
            while (n % p != 0)
            {
                switch (p)
                {
                    case 4: p = 2; break;
                    case 2: p = 3; break;
                    default: p += 2; break;
                }
                if (p > floorSqrt) p = n; // no more factors, skip to end
            }
            n /= p;
            facbuf[k++] = p;
            facbuf[k++] = n;
        } while (n > 1);
    }

    /// <summary>kiss_fft (kiss_fft_stride with in_stride 1); fin and fout must not overlap.</summary>
    public void Transform(ReadOnlySpan<KissFftCpx> fin, Span<KissFftCpx> fout)
    {
        // Port note: upstream's in-place case (fin == fout) runs out of place through a temporary buffer; callers here
        // always pass distinct buffers.
        Work(fout, 0, fin, 0, 1, 1, 0);
    }

    // C_MUL(m, a, b): m.r = a.r*b.r - a.i*b.i; m.i = a.r*b.i + a.i*b.r.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static KissFftCpx Mul(KissFftCpx a, KissFftCpx b) => new(a.R * b.R - a.I * b.I, a.R * b.I + a.I * b.R);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static KissFftCpx Add(KissFftCpx a, KissFftCpx b) => new(a.R + b.R, a.I + b.I);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static KissFftCpx Sub(KissFftCpx a, KissFftCpx b) => new(a.R - b.R, a.I - b.I);

    private void Bfly2(Span<KissFftCpx> fout, int fo, int fstride, int m)
    {
        int fout2 = fo + m;
        int tw1 = 0;
        do
        {
            KissFftCpx t = Mul(fout[fout2], _twiddles[tw1]);
            tw1 += fstride;
            fout[fout2] = Sub(fout[fo], t);
            fout[fo] = Add(fout[fo], t);
            ++fout2;
            ++fo;
        } while (--m != 0);
    }

    private void Bfly4(Span<KissFftCpx> fout, int fo, int fstride, int m)
    {
        int tw1 = 0, tw2 = 0, tw3 = 0;
        int k = m;
        int m2 = 2 * m;
        int m3 = 3 * m;
        do
        {
            KissFftCpx s0 = Mul(fout[fo + m], _twiddles[tw1]);
            KissFftCpx s1 = Mul(fout[fo + m2], _twiddles[tw2]);
            KissFftCpx s2 = Mul(fout[fo + m3], _twiddles[tw3]);

            KissFftCpx s5 = Sub(fout[fo], s1);
            fout[fo] = Add(fout[fo], s1);
            KissFftCpx s3 = Add(s0, s2);
            KissFftCpx s4 = Sub(s0, s2);
            fout[fo + m2] = Sub(fout[fo], s3);
            tw1 += fstride;
            tw2 += fstride * 2;
            tw3 += fstride * 3;
            fout[fo] = Add(fout[fo], s3);

            if (_inverse)
            {
                fout[fo + m] = new KissFftCpx(s5.R - s4.I, s5.I + s4.R);
                fout[fo + m3] = new KissFftCpx(s5.R + s4.I, s5.I - s4.R);
            }
            else
            {
                fout[fo + m] = new KissFftCpx(s5.R + s4.I, s5.I - s4.R);
                fout[fo + m3] = new KissFftCpx(s5.R - s4.I, s5.I + s4.R);
            }
            ++fo;
        } while (--k != 0);
    }

    private void Bfly3(Span<KissFftCpx> fout, int fo, int fstride, int m)
    {
        int k = m;
        int m2 = 2 * m;
        KissFftCpx epi3 = _twiddles[fstride * m];
        int tw1 = 0, tw2 = 0;
        do
        {
            KissFftCpx s1 = Mul(fout[fo + m], _twiddles[tw1]);
            KissFftCpx s2 = Mul(fout[fo + m2], _twiddles[tw2]);

            KissFftCpx s3 = Add(s1, s2);
            KissFftCpx s0 = Sub(s1, s2);
            tw1 += fstride;
            tw2 += fstride * 2;

            KissFftCpx fm = new(fout[fo].R - s3.R * 0.5f, fout[fo].I - s3.I * 0.5f);

            s0 = new KissFftCpx(s0.R * epi3.I, s0.I * epi3.I); // C_MULBYSCALAR

            fout[fo] = Add(fout[fo], s3);

            fout[fo + m2] = new KissFftCpx(fm.R + s0.I, fm.I - s0.R);

            fm.R -= s0.I;
            fm.I += s0.R;
            fout[fo + m] = fm;

            ++fo;
        } while (--k != 0);
    }

    private void Bfly5(Span<KissFftCpx> fout, int fo, int fstride, int m)
    {
        KissFftCpx ya = _twiddles[fstride * m];
        KissFftCpx yb = _twiddles[fstride * 2 * m];
        int f0 = fo, f1 = fo + m, f2 = fo + 2 * m, f3 = fo + 3 * m, f4 = fo + 4 * m;
        for (int u = 0; u < m; ++u)
        {
            KissFftCpx s0 = fout[f0];

            KissFftCpx s1 = Mul(fout[f1], _twiddles[u * fstride]);
            KissFftCpx s2 = Mul(fout[f2], _twiddles[2 * u * fstride]);
            KissFftCpx s3 = Mul(fout[f3], _twiddles[3 * u * fstride]);
            KissFftCpx s4 = Mul(fout[f4], _twiddles[4 * u * fstride]);

            KissFftCpx s7 = Add(s1, s4);
            KissFftCpx s10 = Sub(s1, s4);
            KissFftCpx s8 = Add(s2, s3);
            KissFftCpx s9 = Sub(s2, s3);

            KissFftCpx o0 = fout[f0];
            o0.R += s7.R + s8.R;
            o0.I += s7.I + s8.I;
            fout[f0] = o0;

            KissFftCpx s5 = new(s0.R + s7.R * ya.R + s8.R * yb.R, s0.I + s7.I * ya.R + s8.I * yb.R);
            KissFftCpx s6 = new(s10.I * ya.I + s9.I * yb.I, -(s10.R * ya.I) - s9.R * yb.I);

            fout[f1] = Sub(s5, s6);
            fout[f4] = Add(s5, s6);

            KissFftCpx s11 = new(s0.R + s7.R * yb.R + s8.R * ya.R, s0.I + s7.I * yb.R + s8.I * ya.R);
            KissFftCpx s12 = new(-(s10.I * yb.I) + s9.I * ya.I, s10.R * yb.I - s9.R * ya.I);

            fout[f2] = Add(s11, s12);
            fout[f3] = Sub(s11, s12);

            ++f0; ++f1; ++f2; ++f3; ++f4;
        }
    }

    private void BflyGeneric(Span<KissFftCpx> fout, int fo, int fstride, int m, int p)
    {
        int norig = _nfft;
        var scratch = new KissFftCpx[p];
        for (int u = 0; u < m; ++u)
        {
            int k = u;
            for (int q1 = 0; q1 < p; ++q1)
            {
                scratch[q1] = fout[fo + k];
                k += m;
            }

            k = u;
            for (int q1 = 0; q1 < p; ++q1)
            {
                int twidx = 0;
                fout[fo + k] = scratch[0];
                for (int q = 1; q < p; ++q)
                {
                    twidx += fstride * k;
                    if (twidx >= norig) twidx -= norig;
                    KissFftCpx t = Mul(scratch[q], _twiddles[twidx]);
                    fout[fo + k] = Add(fout[fo + k], t);
                }
                k += m;
            }
        }
    }

    /// <summary>kf_work.</summary>
    private void Work(Span<KissFftCpx> fout, int fo, ReadOnlySpan<KissFftCpx> f, int fi, int fstride, int inStride, int factorIndex)
    {
        int foutBeg = fo;
        int p = _factors[factorIndex]; // the radix
        int m = _factors[factorIndex + 1]; // stage's fft length/p
        int foutEnd = fo + p * m;

        if (m == 1)
        {
            do
            {
                fout[fo] = f[fi];
                fi += fstride * inStride;
            } while (++fo != foutEnd);
        }
        else
        {
            do
            {
                // recursive call: DFT of size m*p performed by doing p instances of smaller DFTs of size m, each one
                // takes a decimated version of the input
                Work(fout, fo, f, fi, fstride * p, inStride, factorIndex + 2);
                fi += fstride * inStride;
            } while ((fo += m) != foutEnd);
        }

        fo = foutBeg;

        // recombine the p smaller DFTs
        switch (p)
        {
            case 2: Bfly2(fout, fo, fstride, m); break;
            case 3: Bfly3(fout, fo, fstride, m); break;
            case 4: Bfly4(fout, fo, fstride, m); break;
            case 5: Bfly5(fout, fo, fstride, m); break;
            default: BflyGeneric(fout, fo, fstride, m, p); break;
        }
    }
}

/// <summary>kiss_fftr_state / kiss_fftr_cfg: a real FFT of nfft (even) points.</summary>
public sealed class KissFftr
{
    private readonly KissFft _substate;
    private readonly KissFftCpx[] _tmpbuf;
    private readonly KissFftCpx[] _superTwiddles;

    /// <summary>kiss_fftr_alloc. Upstream returns NULL (after logging) for an odd nfft; the port throws.</summary>
    public KissFftr(int nfft, bool inverse)
    {
        if ((nfft & 1) != 0) throw LiteRtLmException.InvalidArgument("Real FFT optimization must be even.");
        nfft >>= 1;
        _substate = new KissFft(nfft, inverse);
        _tmpbuf = new KissFftCpx[nfft];
        _superTwiddles = new KissFftCpx[nfft / 2];
        for (int i = 0; i < nfft / 2; ++i)
        {
            double phase = -3.14159265358979323846264338327 * ((double)(i + 1) / nfft + .5);
            if (inverse) phase *= -1;
            _superTwiddles[i] = KissFft.Cexp(phase);
        }
    }

    /// <summary>kiss_fftr: timedata has nfft real samples, freqdata receives nfft / 2 + 1 bins.</summary>
    public void Transform(ReadOnlySpan<float> timedata, Span<KissFftCpx> freqdata)
    {
        if (_substate.Inverse) throw LiteRtLmException.Internal("kiss fft usage error: improper alloc");
        int ncfft = _substate.Nfft;

        // perform the parallel fft of two real signals packed in real,imag
        _substate.Transform(System.Runtime.InteropServices.MemoryMarshal.Cast<float, KissFftCpx>(timedata[..(2 * ncfft)]), _tmpbuf);

        KissFftCpx tdc = _tmpbuf[0];
        freqdata[0].R = tdc.R + tdc.I;
        freqdata[ncfft].R = tdc.R - tdc.I;
        freqdata[ncfft].I = freqdata[0].I = 0;

        for (int k = 1; k <= ncfft / 2; ++k)
        {
            KissFftCpx fpk = _tmpbuf[k];
            KissFftCpx fpnk = new(_tmpbuf[ncfft - k].R, -_tmpbuf[ncfft - k].I);

            KissFftCpx f1k = new(fpk.R + fpnk.R, fpk.I + fpnk.I);
            KissFftCpx f2k = new(fpk.R - fpnk.R, fpk.I - fpnk.I);
            KissFftCpx tw1 = _superTwiddles[k - 1];
            KissFftCpx tw = new(f2k.R * tw1.R - f2k.I * tw1.I, f2k.R * tw1.I + f2k.I * tw1.R);

            freqdata[k].R = (f1k.R + tw.R) * 0.5f;
            freqdata[k].I = (f1k.I + tw.I) * 0.5f;
            freqdata[ncfft - k].R = (f1k.R - tw.R) * 0.5f;
            freqdata[ncfft - k].I = (tw.I - f1k.I) * 0.5f;
        }
    }
}
