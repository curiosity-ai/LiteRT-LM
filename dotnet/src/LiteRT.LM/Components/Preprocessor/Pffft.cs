// Port of PFFFT v1.0.0 (https://bitbucket.org/jpommier/pffft, revision 02fe7715a5bf8bfd914681c53429600f94e0f536, as
// vendored in Chromium's third_party/pffft/src, BSD-like pffft license): the forward real transform that
// AudioPreprocessorPffft uses (pffft_new_setup(N, PFFFT_REAL) with rffti1_ps and decompose, and
// pffft_transform_ordered(..., PFFFT_FORWARD) with rfftf1_ps, radf2/3/4/5_ps, pffft_real_finalize and pffft_zreorder).
//
// Port note: upstream compiles pffft with its 4-lane SIMD path (SSE1 on x86, NEON on ARM: SIMD_SZ = 4), which computes
// four interleaved real FFTs of N / 4 points in the lanes of each vector and then combines them; its results differ in
// rounding from the scalar (PFFFT_SIMD_DISABLE) path. The port runs that 4-lane algorithm on a V4 struct whose lane
// operations are the IEEE single-precision operations SSE / NEON perform (no fused multiply-add: VMADD is a multiply
// then an add on both), so it reproduces upstream's output bit for bit. The backward and complex transforms are not
// ported (the preprocessor does not use them).
using System.Runtime.CompilerServices;

namespace LiteRT.LM.Components.Preprocessor;

/// <summary>v4sf: four float lanes.</summary>
internal struct V4
{
    public float A, B, C, D;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public V4(float a, float b, float c, float d)
    {
        A = a;
        B = b;
        C = c;
        D = d;
    }

    public static V4 Ld1(float f) => new(f, f, f, f); // LD_PS1
    public static V4 operator +(V4 x, V4 y) => new(x.A + y.A, x.B + y.B, x.C + y.C, x.D + y.D); // VADD
    public static V4 operator -(V4 x, V4 y) => new(x.A - y.A, x.B - y.B, x.C - y.C, x.D - y.D); // VSUB
    public static V4 operator *(V4 x, V4 y) => new(x.A * y.A, x.B * y.B, x.C * y.C, x.D * y.D); // VMUL
    public static V4 SvMul(float f, V4 v) => Ld1(f) * v; // SVMUL

    public float this[int i] => i switch { 0 => A, 1 => B, 2 => C, _ => D };

    /// <summary>INTERLEAVE2 (_mm_unpacklo_ps / _mm_unpackhi_ps).</summary>
    public static void Interleave2(V4 in1, V4 in2, out V4 out1, out V4 out2)
    {
        var tmp = new V4(in1.A, in2.A, in1.B, in2.B);
        out2 = new V4(in1.C, in2.C, in1.D, in2.D);
        out1 = tmp;
    }

    /// <summary>UNINTERLEAVE2 (_mm_shuffle_ps (2,0,2,0) / (3,1,3,1)).</summary>
    public static void Uninterleave2(V4 in1, V4 in2, out V4 out1, out V4 out2)
    {
        var tmp = new V4(in1.A, in1.C, in2.A, in2.C);
        out2 = new V4(in1.B, in1.D, in2.B, in2.D);
        out1 = tmp;
    }

    /// <summary>VSWAPHL(a, b): [b0, b1, a2, a3].</summary>
    public static V4 SwapHl(V4 a, V4 b) => new(b.A, b.B, a.C, a.D);

    /// <summary>VTRANSPOSE4 (_MM_TRANSPOSE4_PS).</summary>
    public static void Transpose4(ref V4 x0, ref V4 x1, ref V4 x2, ref V4 x3)
    {
        V4 r0 = new(x0.A, x1.A, x2.A, x3.A);
        V4 r1 = new(x0.B, x1.B, x2.B, x3.B);
        V4 r2 = new(x0.C, x1.C, x2.C, x3.C);
        V4 r3 = new(x0.D, x1.D, x2.D, x3.D);
        x0 = r0;
        x1 = r1;
        x2 = r2;
        x3 = r3;
    }

    /// <summary>VCPLXMULCONJ(ar, ai, br, bi).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void CplxMulConj(ref V4 ar, ref V4 ai, V4 br, V4 bi)
    {
        V4 tmp = ar * bi;
        ar = ar * br;
        ar = ar + ai * bi;
        ai = ai * br;
        ai = ai - tmp;
    }

    /// <summary>VCPLXMUL(ar, ai, br, bi).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void CplxMul(ref V4 ar, ref V4 ai, V4 br, V4 bi)
    {
        V4 tmp = ar * bi;
        ar = ar * br;
        ar = ar - ai * bi;
        ai = ai * br;
        ai = ai + tmp;
    }
}

/// <summary>PFFFT_Setup for PFFFT_REAL (forward transform only).</summary>
public sealed class Pffft
{
    private const int SimdSz = 4;
    private const int IfacMaxSize = 25;
    private const double MPi = 3.14159265358979323846;

    private readonly int _n;
    private readonly int _ncvec;
    private readonly int[] _ifac = new int[IfacMaxSize];
    private readonly V4[] _e; // N/4*3 elements (as vectors: 2 * (Ncvec / 4) * 3)
    private readonly float[] _twiddle;
    private readonly V4[] _buf0;
    private readonly V4[] _buf1;

    private Pffft(int n)
    {
        _n = n;
        _ncvec = n / 2 / SimdSz;
        // s->data holds 2*Ncvec vectors; e takes the first 2*Ncvec*(SIMD_SZ-1)/SIMD_SZ of them, twiddle the rest.
        int eVectors = 2 * _ncvec * (SimdSz - 1) / SimdSz;
        var e = new float[eVectors * SimdSz];
        for (int k = 0; k < _ncvec; ++k)
        {
            int i = k / SimdSz;
            int j = k % SimdSz;
            for (int m = 0; m < SimdSz - 1; ++m)
            {
                float a = (float)(-2 * MPi * (m + 1) * k / n);
                e[(2 * (i * 3 + m) + 0) * SimdSz + j] = (float)Math.Cos(a);
                e[(2 * (i * 3 + m) + 1) * SimdSz + j] = (float)Math.Sin(a);
            }
        }
        _e = new V4[eVectors];
        for (int v = 0; v < eVectors; v++) _e[v] = new V4(e[4 * v], e[4 * v + 1], e[4 * v + 2], e[4 * v + 3]);
        _twiddle = new float[(2 * _ncvec - eVectors) * SimdSz];
        Rffti1(n / SimdSz, _twiddle, _ifac);
        _buf0 = new V4[2 * _ncvec];
        _buf1 = new V4[2 * _ncvec];
    }

    /// <summary>pffft_new_setup(N, PFFFT_REAL): null when N is not a positive multiple of 32 decomposable into 2, 3 and 5.</summary>
    public static Pffft? NewSetup(int n)
    {
        if (n < 0 || n > 1 << 26) return null;
        // Port note: upstream asserts (N % 32) == 0 && N > 0 (a debug-only check); the port refuses such sizes.
        if (n % (2 * SimdSz * SimdSz) != 0 || n == 0) return null;
        var s = new Pffft(n);
        int m = 1;
        for (int k = 0; k < s._ifac[1]; ++k) m *= s._ifac[2 + k];
        return m != n / SimdSz ? null : s;
    }

    public int N => _n;

    private static int Decompose(int n, int[] ifac, int[] ntryh)
    {
        int nl = n, nf = 0;
        for (int j = 0; ntryh[j] != 0; ++j)
        {
            int ntry = ntryh[j];
            while (nl != 1)
            {
                int nq = nl / ntry;
                int nr = nl - ntry * nq;
                if (nr == 0)
                {
                    ifac[2 + nf++] = ntry;
                    nl = nq;
                    if (ntry == 2 && nf != 1)
                    {
                        for (int i = 2; i <= nf; ++i)
                        {
                            int ib = nf - i + 2;
                            ifac[ib + 1] = ifac[ib];
                        }
                        ifac[2] = 2;
                    }
                }
                else break;
            }
        }
        ifac[0] = n;
        ifac[1] = nf;
        return nf;
    }

    private static void Rffti1(int n, float[] wa, int[] ifac)
    {
        int[] ntryh = [4, 2, 3, 5, 0];
        int nf = Decompose(n, ifac, ntryh);
        float argh = (float)(2 * MPi / n);
        int @is = 0;
        int nfm1 = nf - 1;
        int l1 = 1;
        for (int k1 = 1; k1 <= nfm1; k1++)
        {
            int ip = ifac[k1 + 1];
            int ld = 0;
            int l2 = l1 * ip;
            int ido = n / l2;
            int ipm = ip - 1;
            for (int j = 1; j <= ipm; ++j)
            {
                int i = @is, fi = 0;
                ld += l1;
                float argld = ld * argh;
                for (int ii = 3; ii <= ido; ii += 2)
                {
                    i += 2;
                    fi += 1;
                    wa[i - 2] = (float)Math.Cos(fi * argld);
                    wa[i - 1] = (float)Math.Sin(fi * argld);
                }
                @is += ido;
            }
            l1 = l2;
        }
    }

    private static void Radf2(int ido, int l1, ReadOnlySpan<V4> cc, Span<V4> ch, ReadOnlySpan<float> wa1)
    {
        const float minusOne = -1.0f;
        int l1ido = l1 * ido;
        for (int k = 0; k < l1ido; k += ido)
        {
            V4 a = cc[k], b = cc[k + l1ido];
            ch[2 * k] = a + b;
            ch[2 * (k + ido) - 1] = a - b;
        }
        if (ido < 2) return;
        if (ido != 2)
        {
            for (int k = 0; k < l1ido; k += ido)
            {
                for (int i = 2; i < ido; i += 2)
                {
                    V4 tr2 = cc[i - 1 + k + l1ido], ti2 = cc[i + k + l1ido];
                    V4 br = cc[i - 1 + k], bi = cc[i + k];
                    V4.CplxMulConj(ref tr2, ref ti2, V4.Ld1(wa1[i - 2]), V4.Ld1(wa1[i - 1]));
                    ch[i + 2 * k] = bi + ti2;
                    ch[2 * (k + ido) - i] = ti2 - bi;
                    ch[i - 1 + 2 * k] = br + tr2;
                    ch[2 * (k + ido) - i - 1] = br - tr2;
                }
            }
            if (ido % 2 == 1) return;
        }
        for (int k = 0; k < l1ido; k += ido)
        {
            ch[2 * k + ido] = V4.SvMul(minusOne, cc[ido - 1 + k + l1ido]);
            ch[2 * k + ido - 1] = cc[k + ido - 1];
        }
    }

    private static void Radf3(int ido, int l1, ReadOnlySpan<V4> cc, Span<V4> ch, ReadOnlySpan<float> wa1, ReadOnlySpan<float> wa2)
    {
        const float taur = -0.5f;
        const float taui = 0.866025403784439f;
        for (int k = 0; k < l1; k++)
        {
            V4 cr2 = cc[(k + l1) * ido] + cc[(k + 2 * l1) * ido];
            ch[3 * k * ido] = cc[k * ido] + cr2;
            ch[(3 * k + 2) * ido] = V4.SvMul(taui, cc[(k + l1 * 2) * ido] - cc[(k + l1) * ido]);
            ch[ido - 1 + (3 * k + 1) * ido] = cc[k * ido] + V4.SvMul(taur, cr2);
        }
        if (ido == 1) return;
        for (int k = 0; k < l1; k++)
        {
            for (int i = 2; i < ido; i += 2)
            {
                int ic = ido - i;
                V4 wr1 = V4.Ld1(wa1[i - 2]), wi1 = V4.Ld1(wa1[i - 1]);
                V4 dr2 = cc[i - 1 + (k + l1) * ido], di2 = cc[i + (k + l1) * ido];
                V4.CplxMulConj(ref dr2, ref di2, wr1, wi1);
                V4 wr2 = V4.Ld1(wa2[i - 2]), wi2 = V4.Ld1(wa2[i - 1]);
                V4 dr3 = cc[i - 1 + (k + l1 * 2) * ido], di3 = cc[i + (k + l1 * 2) * ido];
                V4.CplxMulConj(ref dr3, ref di3, wr2, wi2);
                V4 cr2 = dr2 + dr3;
                V4 ci2 = di2 + di3;
                ch[i - 1 + 3 * k * ido] = cc[i - 1 + k * ido] + cr2;
                ch[i + 3 * k * ido] = cc[i + k * ido] + ci2;
                V4 tr2 = cc[i - 1 + k * ido] + V4.SvMul(taur, cr2);
                V4 ti2 = cc[i + k * ido] + V4.SvMul(taur, ci2);
                V4 tr3 = V4.SvMul(taui, di2 - di3);
                V4 ti3 = V4.SvMul(taui, dr3 - dr2);
                ch[i - 1 + (3 * k + 2) * ido] = tr2 + tr3;
                ch[ic - 1 + (3 * k + 1) * ido] = tr2 - tr3;
                ch[i + (3 * k + 2) * ido] = ti2 + ti3;
                ch[ic + (3 * k + 1) * ido] = ti3 - ti2;
            }
        }
    }

    private static void Radf4(int ido, int l1, ReadOnlySpan<V4> cc, Span<V4> ch, ReadOnlySpan<float> wa1, ReadOnlySpan<float> wa2,
        ReadOnlySpan<float> wa3)
    {
        const float minusHsqt2 = (float)-0.7071067811865475;
        int l1ido = l1 * ido;
        {
            int c = 0, h = 0;
            while (c < l1ido)
            {
                V4 a0 = cc[c], a1 = cc[c + l1ido];
                V4 a2 = cc[c + 2 * l1ido], a3 = cc[c + 3 * l1ido];
                V4 tr1 = a1 + a3;
                V4 tr2 = a0 + a2;
                ch[h + 2 * ido - 1] = a0 - a2;
                ch[h + 2 * ido] = a3 - a1;
                ch[h] = tr1 + tr2;
                ch[h + 4 * ido - 1] = tr2 - tr1;
                c += ido;
                h += 4 * ido;
            }
        }
        if (ido < 2) return;
        if (ido != 2)
        {
            for (int k = 0; k < l1ido; k += ido)
            {
                int pc = 1 + k;
                for (int i = 2; i < ido; i += 2, pc += 2)
                {
                    int ic = ido - i;
                    V4 cr2 = cc[pc + 1 * l1ido + 0];
                    V4 ci2 = cc[pc + 1 * l1ido + 1];
                    V4 wr = V4.Ld1(wa1[i - 2]);
                    V4 wi = V4.Ld1(wa1[i - 1]);
                    V4.CplxMulConj(ref cr2, ref ci2, wr, wi);

                    V4 cr3 = cc[pc + 2 * l1ido + 0];
                    V4 ci3 = cc[pc + 2 * l1ido + 1];
                    wr = V4.Ld1(wa2[i - 2]);
                    wi = V4.Ld1(wa2[i - 1]);
                    V4.CplxMulConj(ref cr3, ref ci3, wr, wi);

                    V4 cr4 = cc[pc + 3 * l1ido];
                    V4 ci4 = cc[pc + 3 * l1ido + 1];
                    wr = V4.Ld1(wa3[i - 2]);
                    wi = V4.Ld1(wa3[i - 1]);
                    V4.CplxMulConj(ref cr4, ref ci4, wr, wi);

                    V4 tr1 = cr2 + cr4;
                    V4 tr4 = cr4 - cr2;
                    V4 tr2 = cc[pc] + cr3;
                    V4 tr3 = cc[pc] - cr3;
                    ch[i - 1 + 4 * k] = tr1 + tr2;
                    ch[ic - 1 + 4 * k + 3 * ido] = tr2 - tr1;
                    V4 ti1 = ci2 + ci4;
                    V4 ti4 = ci2 - ci4;
                    ch[i - 1 + 4 * k + 2 * ido] = ti4 + tr3;
                    ch[ic - 1 + 4 * k + 1 * ido] = tr3 - ti4;
                    V4 ti2 = cc[pc + 1] + ci3;
                    V4 ti3 = cc[pc + 1] - ci3;
                    ch[i + 4 * k] = ti1 + ti2;
                    ch[ic + 4 * k + 3 * ido] = ti1 - ti2;
                    ch[i + 4 * k + 2 * ido] = tr4 + ti3;
                    ch[ic + 4 * k + 1 * ido] = tr4 - ti3;
                }
            }
            if (ido % 2 == 1) return;
        }
        for (int k = 0; k < l1ido; k += ido)
        {
            V4 a = cc[ido - 1 + k + l1ido], b = cc[ido - 1 + k + 3 * l1ido];
            V4 c = cc[ido - 1 + k], d = cc[ido - 1 + k + 2 * l1ido];
            V4 ti1 = V4.SvMul(minusHsqt2, a + b);
            V4 tr1 = V4.SvMul(minusHsqt2, b - a);
            ch[ido - 1 + 4 * k] = tr1 + c;
            ch[ido - 1 + 4 * k + 2 * ido] = c - tr1;
            ch[4 * k + 1 * ido] = ti1 - d;
            ch[4 * k + 3 * ido] = ti1 + d;
        }
    }

    private static void Radf5(int ido, int l1, ReadOnlySpan<V4> cc, Span<V4> ch, ReadOnlySpan<float> wa1, ReadOnlySpan<float> wa2,
        ReadOnlySpan<float> wa3, ReadOnlySpan<float> wa4)
    {
        const float tr11 = .309016994374947f;
        const float ti11 = .951056516295154f;
        const float tr12 = -.809016994374947f;
        const float ti12 = .587785252292473f;
        // cc_ref(a_1, a_2, a_3) = cc[((a_3) * l1 + (a_2)) * ido + a_1] after cc -= 1 + ido * (1 + l1);
        // ch_ref(a_1, a_2, a_3) = ch[((a_3) * 5 + (a_2)) * ido + a_1] after ch -= 1 + ido * 6.
        int ccOffset = 1 + ido * (1 + l1);
        int chOffset = 1 + ido * 6;
        V4 Cc(int a1, int a2, int a3, ReadOnlySpan<V4> c) => c[(a3 * l1 + a2) * ido + a1 - ccOffset];
        int Ch(int a1, int a2, int a3) => (a3 * 5 + a2) * ido + a1 - chOffset;

        for (int k = 1; k <= l1; ++k)
        {
            V4 cr2 = Cc(1, k, 5, cc) + Cc(1, k, 2, cc);
            V4 ci5 = Cc(1, k, 5, cc) - Cc(1, k, 2, cc);
            V4 cr3 = Cc(1, k, 4, cc) + Cc(1, k, 3, cc);
            V4 ci4 = Cc(1, k, 4, cc) - Cc(1, k, 3, cc);
            ch[Ch(1, 1, k)] = Cc(1, k, 1, cc) + (cr2 + cr3);
            ch[Ch(ido, 2, k)] = Cc(1, k, 1, cc) + (V4.SvMul(tr11, cr2) + V4.SvMul(tr12, cr3));
            ch[Ch(1, 3, k)] = V4.SvMul(ti11, ci5) + V4.SvMul(ti12, ci4);
            ch[Ch(ido, 4, k)] = Cc(1, k, 1, cc) + (V4.SvMul(tr12, cr2) + V4.SvMul(tr11, cr3));
            ch[Ch(1, 5, k)] = V4.SvMul(ti12, ci5) - V4.SvMul(ti11, ci4);
        }
        if (ido == 1) return;
        int idp2 = ido + 2;
        for (int k = 1; k <= l1; ++k)
        {
            for (int i = 3; i <= ido; i += 2)
            {
                int ic = idp2 - i;
                V4 dr2 = V4.Ld1(wa1[i - 3]), di2 = V4.Ld1(wa1[i - 2]);
                V4 dr3 = V4.Ld1(wa2[i - 3]), di3 = V4.Ld1(wa2[i - 2]);
                V4 dr4 = V4.Ld1(wa3[i - 3]), di4 = V4.Ld1(wa3[i - 2]);
                V4 dr5 = V4.Ld1(wa4[i - 3]), di5 = V4.Ld1(wa4[i - 2]);
                V4.CplxMulConj(ref dr2, ref di2, Cc(i - 1, k, 2, cc), Cc(i, k, 2, cc));
                V4.CplxMulConj(ref dr3, ref di3, Cc(i - 1, k, 3, cc), Cc(i, k, 3, cc));
                V4.CplxMulConj(ref dr4, ref di4, Cc(i - 1, k, 4, cc), Cc(i, k, 4, cc));
                V4.CplxMulConj(ref dr5, ref di5, Cc(i - 1, k, 5, cc), Cc(i, k, 5, cc));
                V4 cr2 = dr2 + dr5;
                V4 ci5 = dr5 - dr2;
                V4 cr5 = di2 - di5;
                V4 ci2 = di2 + di5;
                V4 cr3 = dr3 + dr4;
                V4 ci4 = dr4 - dr3;
                V4 cr4 = di3 - di4;
                V4 ci3 = di3 + di4;
                ch[Ch(i - 1, 1, k)] = Cc(i - 1, k, 1, cc) + (cr2 + cr3);
                ch[Ch(i, 1, k)] = Cc(i, k, 1, cc) - (ci2 + ci3);
                V4 tr2 = Cc(i - 1, k, 1, cc) + (V4.SvMul(tr11, cr2) + V4.SvMul(tr12, cr3));
                V4 ti2 = Cc(i, k, 1, cc) - (V4.SvMul(tr11, ci2) + V4.SvMul(tr12, ci3));
                V4 tr3 = Cc(i - 1, k, 1, cc) + (V4.SvMul(tr12, cr2) + V4.SvMul(tr11, cr3));
                V4 ti3 = Cc(i, k, 1, cc) - (V4.SvMul(tr12, ci2) + V4.SvMul(tr11, ci3));
                V4 tr5 = V4.SvMul(ti11, cr5) + V4.SvMul(ti12, cr4);
                V4 ti5 = V4.SvMul(ti11, ci5) + V4.SvMul(ti12, ci4);
                V4 tr4 = V4.SvMul(ti12, cr5) - V4.SvMul(ti11, cr4);
                V4 ti4 = V4.SvMul(ti12, ci5) - V4.SvMul(ti11, ci4);
                ch[Ch(i - 1, 3, k)] = tr2 - tr5;
                ch[Ch(ic - 1, 2, k)] = tr2 + tr5;
                ch[Ch(i, 3, k)] = ti2 + ti5;
                ch[Ch(ic, 2, k)] = ti5 - ti2;
                ch[Ch(i - 1, 5, k)] = tr3 - tr4;
                ch[Ch(ic - 1, 4, k)] = tr3 + tr4;
                ch[Ch(i, 5, k)] = ti3 + ti4;
                ch[Ch(ic, 4, k)] = ti4 - ti3;
            }
        }
    }

    /// <summary>rfftf1_ps: returns the buffer holding the result (one of work1 / work2).</summary>
    private V4[] Rfftf1(int n, V4[] input, V4[] work1, V4[] work2)
    {
        V4[] @in = input;
        V4[] @out = work2;
        int nf = _ifac[1];
        int l2 = n;
        int iw = n - 1;
        ReadOnlySpan<float> wa = _twiddle;
        for (int k1 = 1; k1 <= nf; ++k1)
        {
            int kh = nf - k1;
            int ip = _ifac[kh + 2];
            int l1 = l2 / ip;
            int ido = n / l2;
            iw -= (ip - 1) * ido;
            switch (ip)
            {
                case 5:
                {
                    int ix2 = iw + ido, ix3 = ix2 + ido, ix4 = ix3 + ido;
                    Radf5(ido, l1, @in, @out, wa[iw..], wa[ix2..], wa[ix3..], wa[ix4..]);
                    break;
                }
                case 4:
                {
                    int ix2 = iw + ido, ix3 = ix2 + ido;
                    Radf4(ido, l1, @in, @out, wa[iw..], wa[ix2..], wa[ix3..]);
                    break;
                }
                case 3:
                {
                    int ix2 = iw + ido;
                    Radf3(ido, l1, @in, @out, wa[iw..], wa[ix2..]);
                    break;
                }
                case 2:
                    Radf2(ido, l1, @in, @out, wa[iw..]);
                    break;
            }
            l2 = l1;
            if (@out == work2)
            {
                @out = work1;
                @in = work2;
            }
            else
            {
                @out = work2;
                @in = work1;
            }
        }
        return @in;
    }

    private static void RealFinalize4x4(V4 in0, V4 in1, ReadOnlySpan<V4> @in, ReadOnlySpan<V4> e, Span<V4> @out)
    {
        V4 r0 = in0, i0 = in1;
        V4 r1 = @in[0], i1 = @in[1], r2 = @in[2], i2 = @in[3], r3 = @in[4], i3 = @in[5];
        V4.Transpose4(ref r0, ref r1, ref r2, ref r3);
        V4.Transpose4(ref i0, ref i1, ref i2, ref i3);

        V4.CplxMul(ref r1, ref i1, e[0], e[1]);
        V4.CplxMul(ref r2, ref i2, e[2], e[3]);
        V4.CplxMul(ref r3, ref i3, e[4], e[5]);

        V4 sr0 = r0 + r2, dr0 = r0 - r2;
        V4 sr1 = r1 + r3, dr1 = r3 - r1;
        V4 si0 = i0 + i2, di0 = i0 - i2;
        V4 si1 = i1 + i3, di1 = i3 - i1;

        r0 = sr0 + sr1;
        r3 = sr0 - sr1;
        i0 = si0 + si1;
        i3 = si1 - si0;
        r1 = dr0 + di1;
        r2 = dr0 - di1;
        i1 = dr1 - di0;
        i2 = dr1 + di0;

        @out[0] = r0;
        @out[1] = i0;
        @out[2] = r1;
        @out[3] = i1;
        @out[4] = r2;
        @out[5] = i2;
        @out[6] = r3;
        @out[7] = i3;
    }

    private void RealFinalize(ReadOnlySpan<V4> @in, Span<V4> @out)
    {
        int ncvec = _ncvec;
        int dk = ncvec / SimdSz; // number of 4x4 matrix blocks
        V4 save = @in[7], zero = default;
        const float s = (float)(1.41421356237309504880 / 2); // M_SQRT2 / 2
        V4 cr = @in[0], ci = @in[ncvec * 2 - 1];
        RealFinalize4x4(zero, zero, @in[1..], _e, @out);

        float xr0 = (cr.A + cr.C) + (cr.B + cr.D);
        float xi0 = (cr.A + cr.C) - (cr.B + cr.D);
        float xr2 = cr.A - cr.C;
        float xi2 = cr.D - cr.B;
        float xr1 = ci.A + s * (ci.B - ci.D);
        float xi1 = -ci.C - s * (ci.B + ci.D);
        float xr3 = ci.A - s * (ci.B - ci.D);
        float xi3 = ci.C - s * (ci.B + ci.D);
        @out[0].A = xr0;
        @out[1].A = xi0;
        @out[4].A = xr2;
        @out[5].A = xi2;
        @out[2].A = xr1;
        @out[3].A = xi1;
        @out[6].A = xr3;
        @out[7].A = xi3;

        for (int k = 1; k < dk; ++k)
        {
            V4 saveNext = @in[8 * k + 7];
            RealFinalize4x4(save, @in[8 * k + 0], @in[(8 * k + 1)..], _e.AsSpan(k * 6), @out[(k * 8)..]);
            save = saveNext;
        }
    }

    /// <summary>reversed_copy: [0 0 1 2 3 4 5 6 7 8] -> [0 8 7 6 5 4 3 2 1]; writes backwards ending at outEnd.</summary>
    private static void ReversedCopy(int n, ReadOnlySpan<V4> @in, int inStride, Span<V4> @out, int outEnd)
    {
        int ip = 0;
        V4.Interleave2(@in[ip], @in[ip + 1], out V4 g0, out V4 g1);
        ip += inStride;
        @out[--outEnd] = V4.SwapHl(g0, g1);
        for (int k = 1; k < n; ++k)
        {
            V4.Interleave2(@in[ip], @in[ip + 1], out V4 h0, out V4 h1);
            ip += inStride;
            @out[--outEnd] = V4.SwapHl(g1, h0);
            @out[--outEnd] = V4.SwapHl(h0, h1);
            g1 = h1;
        }
        @out[--outEnd] = V4.SwapHl(g1, g0);
    }

    /// <summary>pffft_zreorder(..., PFFFT_FORWARD) for PFFFT_REAL.</summary>
    private void ZreorderForward(ReadOnlySpan<V4> vin, Span<V4> vout)
    {
        int dk = _n / 32;
        for (int k = 0; k < dk; ++k)
        {
            V4.Interleave2(vin[k * 8 + 0], vin[k * 8 + 1], out vout[2 * (0 * dk + k) + 0], out vout[2 * (0 * dk + k) + 1]);
            V4.Interleave2(vin[k * 8 + 4], vin[k * 8 + 5], out vout[2 * (2 * dk + k) + 0], out vout[2 * (2 * dk + k) + 1]);
        }
        ReversedCopy(dk, vin[2..], 8, vout, _n / 2 / SimdSz);
        ReversedCopy(dk, vin[6..], 8, vout, _n / SimdSz);
    }

    /// <summary>pffft_transform_ordered(setup, input, output, work, PFFFT_FORWARD): N real samples to the ordered
    /// spectrum [DC, Nyquist, re(1), im(1), ..., re(N/2-1), im(N/2-1)].</summary>
    public void TransformOrderedForward(ReadOnlySpan<float> input, Span<float> output)
    {
        var vin = new V4[2 * _ncvec];
        for (int v = 0; v < vin.Length; v++) vin[v] = new V4(input[4 * v], input[4 * v + 1], input[4 * v + 2], input[4 * v + 3]);
        // Which of output / scratch upstream uses for each stage does not change the values; only the data flow matters.
        V4[] result = Rfftf1(_ncvec * 2, vin, _buf0, _buf1);
        V4[] other = result == _buf0 ? _buf1 : _buf0;
        RealFinalize(result, other);
        ZreorderForward(other, result);
        for (int v = 0; v < result.Length; v++)
        {
            output[4 * v] = result[v].A;
            output[4 * v + 1] = result[v].B;
            output[4 * v + 2] = result[v].C;
            output[4 * v + 3] = result[v].D;
        }
    }
}
