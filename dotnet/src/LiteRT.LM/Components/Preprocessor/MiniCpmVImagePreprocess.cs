// Port of runtime/components/preprocessor/minicpmv_image_preprocess.{h,cc}: MiniCPM-V-4 multi-slice image
// preprocessing (a thumbnail plus optional grid sub-images, each resized with Pillow's bicubic filter so that its
// edges are divisible by the patch size, normalized, packed as a reshape_by_patch strip, with bucketized ViT position
// ids), bit-faithful to the Hugging Face MiniCPMVImageProcessor.
//
// Port note: the ImagePreprocessor that decodes the image bytes is the port's StbImagePreprocessor (upstream's
// platform default, ImagePreprocessor::Create()).
namespace LiteRT.LM.Components.Preprocessor;

/// <summary>MiniCpmVSliceConfig: the official MiniCPM-V multi-slice config.</summary>
public sealed class MiniCpmVSliceConfig
{
    public int ScaleResolution { get; init; } = 448;
    public int PatchSize { get; init; } = MiniCpmVImagePreprocess.PatchSize;
    public int MaxSliceNums { get; init; } = 9;
    public int NumPatchesPerSide { get; init; } = MiniCpmVImagePreprocess.NumPatchesPerSide;
    public float[] NormMean { get; init; } = [0.5f, 0.5f, 0.5f];
    public float[] NormStd { get; init; } = [0.5f, 0.5f, 0.5f];
}

/// <summary>MiniCpmVSlice: one preprocessed slice (valid patches only until padded).</summary>
public sealed class MiniCpmVSlice
{
    /// <summary>[3, patch_size, num_patches * patch_size], row-major (channel, py, col).</summary>
    public float[] Strip { get; set; } = [];
    /// <summary>Patch rows (height / patch_size).</summary>
    public int TgtH { get; set; }
    /// <summary>Patch columns (width / patch_size).</summary>
    public int TgtW { get; set; }
    /// <summary>tgt_h * tgt_w, before padding.</summary>
    public int NumPatches { get; set; }
    /// <summary>Bucketized linear ids on the 70x70 ViT position grid; -1 marks a pad entry.</summary>
    public long[] PositionIds { get; set; } = [];
}

/// <summary>MiniCpmVSliced: [thumbnail, sub-images...] in row-major grid order.</summary>
public sealed class MiniCpmVSliced
{
    public List<MiniCpmVSlice> Slices { get; } = [];
    /// <summary>Slice grid; grid_x is 0 when the image needs only the thumbnail.</summary>
    public int GridX { get; set; }
    public int GridY { get; set; }
}

/// <summary>MiniCpmVPackedSlice: one slice in the 3-input fused vision encoder layout.</summary>
public sealed record MiniCpmVPackedSlice(float[] Images, int[] PositionsXy, int[] VitPositions);

public static class MiniCpmVImagePreprocess
{
    /// <summary>kMiniCpmVPatchSize: ViT patch edge, in pixels.</summary>
    public const int PatchSize = 14;
    /// <summary>kMiniCpmVMaxPatchLen: fused vision signature length (17 * 64).</summary>
    public const int MaxPatchLen = 1088;
    /// <summary>kMiniCpmVNumPatchesPerSide: 980 / 14, the ViT position embedding grid side.</summary>
    public const int NumPatchesPerSide = 70;
    /// <summary>kMiniCpmVTokensPerSlice: soft tokens per slice.</summary>
    public const int TokensPerSlice = 64;

    private static int EnsureDivide(int length, int patch)
    {
        // std::lrint in the default rounding mode: round half to even.
        int value = (int)Math.Round((double)length / patch, MidpointRounding.ToEven) * patch;
        return value > patch ? value : patch;
    }

    /// <summary>FindBestResize: (best_w, best_h), both divisible by patch, with at most kMiniCpmVMaxPatchLen patches.</summary>
    private static (int W, int H) FindBestResize(int w, int h, int scale, int patch, bool allowUpscale)
    {
        if ((long)w * h > (long)scale * scale || allowUpscale)
        {
            double ratio = (double)w / h;
            h = (int)(scale / Math.Sqrt(ratio));
            w = (int)(h * ratio);
        }
        int bestW = EnsureDivide(w, patch);
        int bestH = EnsureDivide(h, patch);
        while ((bestW / patch) * (bestH / patch) > MaxPatchLen)
        {
            if (bestW >= bestH && bestW > patch)
            {
                int maxWPatches = MaxPatchLen / (bestH / patch);
                bestW = Math.Max(patch, maxWPatches * patch);
            }
            else if (bestH > patch)
            {
                int maxHPatches = MaxPatchLen / (bestW / patch);
                bestH = Math.Max(patch, maxHPatches * patch);
            }
            else
            {
                break;
            }
        }
        return (bestW, bestH);
    }

    private static (int W, int H) GetRefineSize(int w, int h, int gridX, int gridY, int scale, int patch)
    {
        int refineW = EnsureDivide(w, gridX);
        int refineH = EnsureDivide(h, gridY);
        var bestGrid = FindBestResize(refineW / gridX, refineH / gridY, scale, patch, allowUpscale: true);
        return (bestGrid.W * gridX, bestGrid.H * gridY);
    }

    /// <summary>GetSlicedGrid: {grid_x, grid_y}, or {0, 0} for no slicing.</summary>
    private static (int X, int Y) GetSlicedGrid(int w, int h, int scale, int maxSlice)
    {
        double logRatio = Math.Log((double)w / h);
        double ratio = (double)w * h / ((double)scale * scale);
        int multiple = Math.Min((int)Math.Ceiling(ratio), maxSlice);
        if (multiple <= 1) return (0, 0);
        var candidateNums = new List<int>();
        foreach (int candidate in (ReadOnlySpan<int>)[multiple - 1, multiple, multiple + 1])
        {
            if (candidate == 1 || candidate > maxSlice) continue;
            candidateNums.Add(candidate);
        }
        var grids = new List<(int, int)>();
        foreach (int n in candidateNums)
            for (int m = 1; m <= n; m++)
                if (n % m == 0) grids.Add((m, n / m));
        (int, int) best = (1, 1);
        double minError = double.MaxValue;
        foreach (var grid in grids)
        {
            double error = Math.Abs(logRatio - Math.Log((double)grid.Item1 / grid.Item2));
            if (error < minError)
            {
                best = grid;
                minError = error;
            }
        }
        return best;
    }

    /// <summary>NormalizeAndReshapeByPatch: RGB HWC uint8 to the [3, patch, num_patches * patch] strip.</summary>
    private static float[] NormalizeAndReshapeByPatch(byte[] rgb, int width, int height, int patch, float[] mean, float[] stdDev)
    {
        int tgtW = width / patch, tgtH = height / patch;
        int numPatches = tgtH * tgtW;
        var strip = new float[3 * patch * numPatches * patch];
        int stripW = numPatches * patch;
        for (int patchRow = 0; patchRow < tgtH; patchRow++)
        {
            for (int patchCol = 0; patchCol < tgtW; patchCol++)
            {
                int patchIndex = patchRow * tgtW + patchCol;
                for (int py = 0; py < patch; py++)
                {
                    for (int px = 0; px < patch; px++)
                    {
                        int imgY = patchRow * patch + py, imgX = patchCol * patch + px;
                        int pixel = (imgY * width + imgX) * 3;
                        int col = patchIndex * patch + px;
                        for (int ch = 0; ch < 3; ch++)
                        {
                            float value = ((float)rgb[pixel + ch] / 255.0f - mean[ch]) / stdDev[ch];
                            strip[(ch * patch + py) * stripW + col] = value;
                        }
                    }
                }
            }
        }
        return strip;
    }

    /// <summary>torch.bucketize(x, boundaries, right=True): the number of boundaries &lt;= x.</summary>
    private static int BucketizeRight(float[] boundaries, float x)
    {
        int lo = 0, hi = boundaries.Length;
        while (lo < hi)
        {
            int mid = (lo + hi) / 2;
            if (boundaries[mid] <= x) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    /// <summary>torch.arange(0, 1 - 1e-6, 1/n) in float32, by multiplication.</summary>
    private static float[] FractionalCoords(int n)
    {
        if (n <= 0) return [];
        var values = new float[n];
        float step = 1.0f / n;
        for (int i = 0; i < n; i++) values[i] = (float)i * step;
        return values;
    }

    /// <summary>ComputePositionIds: the tgt_h x tgt_w slice's ids bucketized onto the patches_per_side grid (float32).</summary>
    private static long[] ComputePositionIds(int tgtH, int tgtW, int patchesPerSide)
    {
        if (tgtH <= 0 || tgtW <= 0 || patchesPerSide <= 0) return [];
        var boundaries = new float[patchesPerSide - 1];
        for (int i = 1; i < patchesPerSide; i++) boundaries[i - 1] = (float)i / patchesPerSide;
        var fracH = FractionalCoords(tgtH);
        var fracW = FractionalCoords(tgtW);
        var bucketH = new int[fracH.Length];
        var bucketW = new int[fracW.Length];
        for (int i = 0; i < fracH.Length; i++) bucketH[i] = BucketizeRight(boundaries, fracH[i]);
        for (int i = 0; i < fracW.Length; i++) bucketW[i] = BucketizeRight(boundaries, fracW[i]);
        var positions = new long[tgtH * tgtW];
        int k = 0;
        for (int i = 0; i < tgtH; i++)
            for (int j = 0; j < tgtW; j++)
                positions[k++] = (long)bucketH[i] * patchesPerSide + bucketW[j];
        return positions;
    }

    /// <summary>PreprocessImageSliced: slices raw image bytes into a thumbnail plus sub-images.</summary>
    public static MiniCpmVSliced PreprocessImageSliced(ReadOnlySpan<byte> imageBytes, StbImagePreprocessor imageDecoder,
        MiniCpmVSliceConfig? config = null)
    {
        config ??= new MiniCpmVSliceConfig();
        var decoded = imageDecoder.Decode(imageBytes);
        int width = decoded.Width, height = decoded.Height;
        // The decoder contract is 3 interleaved 8-bit channels, HWC.
        if (width <= 0 || height <= 0 || decoded.Pixels.Length != (long)width * height * 3)
            throw LiteRtLmException.Internal("Image decoder returned pixels inconsistent with its reported size.");
        byte[] src = decoded.Pixels;
        int scale = config.ScaleResolution, patch = config.PatchSize;
        var grid = GetSlicedGrid(width, height, scale, config.MaxSliceNums);
        var result = new MiniCpmVSliced { GridX = grid.X, GridY = grid.Y };
        var sliceRgb = new List<byte[]>();
        var sliceWh = new List<(int W, int H)>();
        if (grid.X == 0)
        {
            // No slicing: a single upscaled thumbnail.
            var bestSize = FindBestResize(width, height, scale, patch, allowUpscale: true);
            sliceRgb.Add(PilResize.PilResizeBicubicRgb(src, width, height, bestSize.W, bestSize.H));
            sliceWh.Add(bestSize);
        }
        else
        {
            // Thumbnail: the source image, down-sampled, divisible by patch.
            var thumbnailSize = FindBestResize(width, height, scale, patch, allowUpscale: false);
            sliceRgb.Add(PilResize.PilResizeBicubicRgb(src, width, height, thumbnailSize.W, thumbnailSize.H));
            sliceWh.Add(thumbnailSize);
            // Refine image, then split into grid_x * grid_y sub-images (row-major).
            var refineSize = GetRefineSize(width, height, grid.X, grid.Y, scale, patch);
            byte[] refine = PilResize.PilResizeBicubicRgb(src, width, height, refineSize.W, refineSize.H);
            int refineW = refineSize.W, refineH = refineSize.H;
            int cellW = refineW / grid.X, cellH = refineH / grid.Y;
            for (int top = 0; top < refineH; top += cellH)
            {
                for (int left = 0; left < refineW; left += cellW)
                {
                    var crop = new byte[cellW * cellH * 3];
                    for (int y = 0; y < cellH; y++)
                        refine.AsSpan(((top + y) * refineW + left) * 3, cellW * 3).CopyTo(crop.AsSpan(y * cellW * 3));
                    sliceRgb.Add(crop);
                    sliceWh.Add((cellW, cellH));
                }
            }
        }
        int patchesPerSide = config.NumPatchesPerSide;
        for (int s = 0; s < sliceRgb.Count; s++)
        {
            var (sliceW, sliceH) = sliceWh[s];
            var slice = new MiniCpmVSlice { TgtW = sliceW / patch, TgtH = sliceH / patch };
            slice.NumPatches = slice.TgtH * slice.TgtW;
            slice.Strip = NormalizeAndReshapeByPatch(sliceRgb[s], sliceW, sliceH, patch, config.NormMean, config.NormStd);
            slice.PositionIds = ComputePositionIds(slice.TgtH, slice.TgtW, patchesPerSide);
            result.Slices.Add(slice);
        }
        return result;
    }

    /// <summary>PadSliceToSignatureLength: widens the strip to <paramref name="paddedNumPatches"/> patches with zeros and
    /// pads the position ids with -1.</summary>
    public static void PadSliceToSignatureLength(MiniCpmVSlice slice, int paddedNumPatches, int patchSize = PatchSize)
    {
        if (paddedNumPatches <= slice.NumPatches) return;
        int oldW = slice.NumPatches * patchSize, newW = paddedNumPatches * patchSize;
        var wide = new float[3 * patchSize * newW];
        for (int row = 0; row < 3 * patchSize; row++) slice.Strip.AsSpan(row * oldW, oldW).CopyTo(wide.AsSpan(row * newW));
        slice.Strip = wide;
        slice.NumPatches = paddedNumPatches;
        // tgt_w is kept so that positions_xy stays contiguous; pad rows are marked with position_ids = -1.
        var ids = new long[paddedNumPatches];
        Array.Fill(ids, -1);
        slice.PositionIds.AsSpan(0, Math.Min(slice.PositionIds.Length, paddedNumPatches)).CopyTo(ids);
        slice.PositionIds = ids;
    }

    /// <summary>PackSlicePatches: the strip as [num_patches, 3 * patch * patch] plus the resampler (positions_xy) and ViT
    /// (vit_positions) coordinates, (-1, -1) for padded entries.</summary>
    public static MiniCpmVPackedSlice PackSlicePatches(MiniCpmVSlice slice, int patchSize = PatchSize, int patchesPerSide = NumPatchesPerSide)
    {
        int numPatches = slice.NumPatches;
        int patchDim = 3 * patchSize * patchSize;
        var images = new float[numPatches * patchDim];
        int stripW = numPatches * patchSize;
        for (int p = 0; p < numPatches; p++)
            for (int ch = 0; ch < 3; ch++)
                for (int py = 0; py < patchSize; py++)
                    for (int px = 0; px < patchSize; px++)
                        images[p * patchDim + (ch * patchSize + py) * patchSize + px] = slice.Strip[(ch * patchSize + py) * stripW + p * patchSize + px];
        var positionsXy = new int[numPatches * 2];
        var vitPositions = new int[numPatches * 2];
        Array.Fill(positionsXy, -1);
        Array.Fill(vitPositions, -1);
        int tgtW = slice.TgtW > 0 ? slice.TgtW : 1;
        for (int i = 0; i < numPatches; i++)
        {
            long id = slice.PositionIds[i];
            if (id < 0) continue;
            positionsXy[i * 2] = i % tgtW;
            positionsXy[i * 2 + 1] = i / tgtW;
            vitPositions[i * 2] = (int)(id % patchesPerSide);
            vitPositions[i * 2 + 1] = (int)(id / patchesPerSide);
        }
        return new MiniCpmVPackedSlice(images, positionsXy, vitPositions);
    }
}
