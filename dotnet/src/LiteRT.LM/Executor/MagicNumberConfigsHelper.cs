// Port of runtime/executor/magic_number_configs_helper.{h,cc}: finds the "magic numbers" (primes above 10) a model
// was exported with for its context length (the mask inputs, or the idx_block inputs of a block-compressed cache),
// prefill lengths (the position inputs of the prefill signatures) and decode batch size (the logits outputs), and
// builds the LiteRT environment's magic number configs (magic number -> target number, per signature prefix) and
// verifications (signatures checked against the test_* signatures of the same shapes) for the executor settings.
// Port notes: LiteRT's MagicNumberConfigs / MagicNumberVerifications C structs (litert_magic_number_options.h) are
// the records below, and the environment options that carry them are EnvironmentOption values. The C# LiteRT port
// has no magic number environment options yet, so the executors do not apply them: models run at the sizes they
// were exported with. ABSL_LOG warnings are not ported.
using LiteRT;
using LiteRT.LM.Components;
using LlmModelType = Litert.Lm.Proto.LlmMetadata.Types.TfLiteModelType;

namespace LiteRT.LM.Executor;

/// <summary>Port of <c>LiteRtMagicNumberConfig</c>: replace <see cref="MagicNumber"/> by <see cref="TargetNumber"/> in
/// the signatures whose key starts with <see cref="SignaturePrefix"/> (every signature when null).</summary>
public sealed record MagicNumberConfig(long MagicNumber, long TargetNumber, string? SignaturePrefix);

/// <summary>Port of <c>LiteRtMagicNumberVerification</c>.</summary>
public sealed record MagicNumberVerification(string Signature, string TestSignature, bool IsSuperset);

/// <summary>Port of <c>EnvironmentOptions::Tag</c> (the magic number tags).</summary>
public enum EnvironmentOptionTag { MagicNumberConfigs, MagicNumberVerifications }

/// <summary>Port of <c>EnvironmentOptions::Option</c>.</summary>
public sealed record EnvironmentOption(EnvironmentOptionTag Tag, object Value);

/// <summary>Port of <c>MagicNumberConfigsHelper</c>.</summary>
public sealed class MagicNumberConfigsHelper
{
    // MagicNumbers.
    private sealed class MagicNumbers
    {
        public long ContextLength;
        // {P, R} if dimension 1 of idx_block is a prime P and the context length is R * P. Ignored if ContextLength is
        // a magic number.
        public (long Size, long Multiple) IdxBlock;
        public List<long> PrefillLengths = [];
        public long NumOutputCandidates;
    }

    private const string PrefillSignaturePrefix = "prefill";
    private const string DecodeSignaturePrefix = "decode";
    private const string TestPrefillSignaturePrefix = "test_prefill";
    private const string TestDecodeSignaturePrefix = "test_decode";
    private const string MaskSubstr = "mask";
    // idx_block has shape [B, P, D_idx] where P is the number of context blocks.
    private const string IdxBlockSubstr = "idx_block";
    private const int IdxBlockDimIndex = 1;
    private const string InputPosSubstr = "pos";
    private const string OutputLogitsSubstr = "logits";
    private const long DefaultTargetNumberBase = 256;

    /// <summary>The magic number configs of the last <see cref="GetLiteRtEnvOptions"/> (<c>magic_number_configs()</c>;
    /// null when the model has no magic numbers).</summary>
    public IReadOnlyList<MagicNumberConfig>? MagicNumberConfigs { get; private set; }

    /// <summary>The magic number verifications (<c>magic_number_verifications()</c>; null when none were made).</summary>
    public IReadOnlyList<MagicNumberVerification>? MagicNumberVerifications { get; private set; }

    // A failed LITERT_RETURN_IF_ERROR / LITERT_ASSIGN_OR_RETURN of the model inspection.
    private sealed class InspectionException(string message) : Exception(message);

    private static int IndexOf(IReadOnlyList<string> names, string name)
    {
        for (int i = 0; i < names.Count; i++)
            if (names[i] == name) return i;
        throw new InspectionException($"Tensor '{name}' not found.");
    }

    private static long GetLastDimensionOfInput(Model model, int signature, string inputName)
    {
        var dims = model.GetInputTensorType(signature, IndexOf(model.GetSignature(signature).InputNames, inputName)).Layout.Dimensions;
        if (dims.Length == 0) throw new InspectionException("Tensor rank must be at least 1");
        return dims[^1];
    }

    private static long GetFirstDimensionOfOutput(Model model, int signature, string outputName)
    {
        var dims = model.GetOutputTensorType(signature, IndexOf(model.GetSignature(signature).OutputNames, outputName)).Layout.Dimensions;
        if (dims.Length == 0) throw new InspectionException("Tensor rank must be at least 1");
        return dims[0];
    }

    // IsMagicNumber: prime and greater than 10.
    private static bool IsMagicNumber(long number)
    {
        if (number < 11) return false;
        if (number % 2 == 0) return false;
        for (long i = 3; i <= number / 2; i += 2)
            if (number % i == 0) return false;
        return true;
    }

    // SetMagicNumberIfPrime.
    private static void SetMagicNumberIfPrime(Model model, int signature, string tensorName, bool input, ref long magicNumber)
    {
        long dim = input ? GetLastDimensionOfInput(model, signature, tensorName) : GetFirstDimensionOfOutput(model, signature, tensorName);
        if (!IsMagicNumber(dim)) return;
        if (magicNumber == 0) magicNumber = dim;
        else if (magicNumber != dim) throw new InspectionException("Inconsistent magic numbers.");
    }

    // SetIdxBlockIfPrime: {P, R} if dimension 1 of the idx_block input is a prime P and the last dimension of the
    // mask input of the signature is R * P, R >= 2.
    private static void SetIdxBlockIfPrime(Model model, int signature, string inputName, ref (long Size, long Multiple) idxBlock)
    {
        var dims = model.GetInputTensorType(signature, IndexOf(model.GetSignature(signature).InputNames, inputName)).Layout.Dimensions;
        if (dims.Length <= IdxBlockDimIndex) return;
        long size = dims[IdxBlockDimIndex];
        if (!IsMagicNumber(size)) return;
        foreach (var maskName in model.GetSignature(signature).InputNames)
        {
            if (!maskName.Contains(MaskSubstr, StringComparison.Ordinal)) continue;
            long maskDim = GetLastDimensionOfInput(model, signature, maskName);
            if (maskDim % size != 0 || maskDim / size < 2) return;
            var found = (size, maskDim / size);
            if (idxBlock.Size == 0) idxBlock = found;
            if (idxBlock != found) throw new InspectionException("Inconsistent idx_block magic numbers.");
            return;
        }
    }

    // GetMagicNumbersFromModel: prefill_lengths are sorted in ascending order.
    private static MagicNumbers GetMagicNumbersFromModel(Model model)
    {
        var m = new MagicNumbers();
        for (int i = 0; i < model.NumSignatures; i++)
        {
            var signature = model.GetSignature(i);
            if (signature.Key.StartsWith(PrefillSignaturePrefix, StringComparison.Ordinal))
            {
                foreach (var inputName in signature.InputNames)
                {
                    if (inputName.Contains(MaskSubstr, StringComparison.Ordinal))
                    {
                        SetMagicNumberIfPrime(model, i, inputName, input: true, ref m.ContextLength);
                    }
                    else if (inputName.Contains(InputPosSubstr, StringComparison.Ordinal))
                    {
                        long prefillLength = 0;
                        SetMagicNumberIfPrime(model, i, inputName, input: true, ref prefillLength);
                        if (prefillLength > 0) m.PrefillLengths.Add(prefillLength);
                    }
                    else if (inputName.Contains(IdxBlockSubstr, StringComparison.Ordinal))
                    {
                        SetIdxBlockIfPrime(model, i, inputName, ref m.IdxBlock);
                    }
                }
            }
            else if (signature.Key.StartsWith(DecodeSignaturePrefix, StringComparison.Ordinal))
            {
                foreach (var inputName in signature.InputNames)
                {
                    if (inputName.Contains(MaskSubstr, StringComparison.Ordinal))
                    {
                        SetMagicNumberIfPrime(model, i, inputName, input: true, ref m.ContextLength);
                        SetMagicNumberIfPrime(model, i, inputName, input: true, ref m.ContextLength);
                    }
                    else if (inputName.Contains(IdxBlockSubstr, StringComparison.Ordinal))
                    {
                        SetIdxBlockIfPrime(model, i, inputName, ref m.IdxBlock);
                    }
                }
                foreach (var outputName in signature.OutputNames)
                    if (outputName.Contains(OutputLogitsSubstr, StringComparison.Ordinal))
                        SetMagicNumberIfPrime(model, i, outputName, input: false, ref m.NumOutputCandidates);
            }
        }
        m.PrefillLengths.Sort();
        // idx_block is ignored if the context length is a magic number.
        if (m.ContextLength > 0) m.IdxBlock = (0, 0);
        return m;
    }

    // GetVerificationPairs.
    private static List<(string Signature, string TestSignature)> GetVerificationPairs(Model model, MagicNumbers magic, MagicNumbers target)
    {
        var pairs = new List<(string, string)>();
        for (int i = 0; i < model.NumSignatures; i++)
        {
            var signature = model.GetSignature(i);
            if (!signature.Key.StartsWith(PrefillSignaturePrefix, StringComparison.Ordinal) &&
                !signature.Key.StartsWith(DecodeSignaturePrefix, StringComparison.Ordinal))
                continue;
            for (int j = 0; j < model.NumSignatures; j++)
            {
                var test = model.GetSignature(j);
                if (!test.Key.StartsWith(TestPrefillSignaturePrefix, StringComparison.Ordinal) &&
                    !test.Key.StartsWith(TestDecodeSignaturePrefix, StringComparison.Ordinal))
                    continue;
                bool isSameShape = true;
                foreach (var inputName in signature.InputNames)
                {
                    if (!inputName.Contains(MaskSubstr, StringComparison.Ordinal) && !inputName.Contains(InputPosSubstr, StringComparison.Ordinal)) continue;
                    long dim = GetLastDimensionOfInput(model, i, inputName);
                    long testDim = GetLastDimensionOfInput(model, j, inputName);
                    // Same as test_dim, or a magic number whose target number test_dim is.
                    if (dim == testDim) continue;
                    if (dim == magic.ContextLength && testDim == target.ContextLength) continue;
                    // The context length R * P of idx_block {P, R} is R * target. target.IdxBlock is not set; when
                    // idx_block is used, target.ContextLength holds the target idx_block size.
                    var (size, multiple) = magic.IdxBlock;
                    if (size > 0 && dim == multiple * size && testDim == multiple * target.ContextLength) continue;
                    int k = magic.PrefillLengths.IndexOf(dim);
                    if (k >= 0 && testDim == target.PrefillLengths[k]) continue;
                    isSameShape = false;
                    break;
                }
                if (isSameShape && test.Key.StartsWith(TestDecodeSignaturePrefix, StringComparison.Ordinal))
                {
                    foreach (var outputName in signature.OutputNames)
                    {
                        if (!outputName.Contains(OutputLogitsSubstr, StringComparison.Ordinal)) continue;
                        long dim = GetFirstDimensionOfOutput(model, i, outputName);
                        long testDim = GetFirstDimensionOfOutput(model, j, outputName);
                        if (dim == testDim) continue;
                        if (dim == magic.NumOutputCandidates && testDim == target.NumOutputCandidates) continue;
                        isSameShape = false;
                        break;
                    }
                }
                if (isSameShape) pairs.Add((signature.Key, test.Key));
            }
        }
        return pairs;
    }

    // GetDefaultTargetNumber: the largest multiple of 256 smaller than the magic number, or, below 256, the largest
    // power of 2 smaller than it.
    private static long GetDefaultTargetNumber(long magicNumber)
    {
        if (magicNumber > DefaultTargetNumberBase) return magicNumber / DefaultTargetNumberBase * DefaultTargetNumberBase;
        long target = DefaultTargetNumberBase;
        while (target > magicNumber) target /= 2;
        return target;
    }

    // GetTargetNumber: the hint if it is in (0, magic number], else the default target number.
    private static long GetTargetNumber(long magicNumber, long targetNumberHint) =>
        targetNumberHint > 0 && targetNumberHint <= magicNumber ? targetNumberHint : GetDefaultTargetNumber(magicNumber);

    /// <summary>Port of <c>GetLiteRtEnvOptions</c>: the LiteRT environment options with the magic number configs (and
    /// verifications, if <see cref="AdvancedSettings.VerifyMagicNumbers"/>) for the prefill-decode model of
    /// <paramref name="resources"/> and <paramref name="executorSettings"/>; empty when the model has no magic
    /// numbers.</summary>
    public List<EnvironmentOption> GetLiteRtEnvOptions(ModelResources resources, LlmExecutorSettings executorSettings)
    {
        Model model;
        try
        {
            model = resources.GetTFLiteModel(LlmModelType.TfLitePrefillDecode);
        }
        catch (LiteRtLmException)
        {
            return [];
        }
        MagicNumbers magic;
        try
        {
            magic = GetMagicNumbersFromModel(model);
        }
        catch (Exception e) when (e is InspectionException or LiteRtException)
        {
            return [];
        }
        if (magic.ContextLength == 0 && magic.IdxBlock.Size == 0 && magic.PrefillLengths.Count == 0 && magic.NumOutputCandidates == 0) return [];

        // If idx_block {P, R} is magic, P is used as the context magic number, and the context length R * P is
        // resized to R * target.
        var (idxBlockSize, idxBlockMultiple) = magic.IdxBlock;
        long contextMagicNumber = idxBlockSize > 0 ? idxBlockSize : magic.ContextLength;
        long contextMultiple = idxBlockSize > 0 ? idxBlockMultiple : 1;

        int prefillConfigIndexBase = 0;
        if (contextMagicNumber > 0) ++prefillConfigIndexBase;
        if (magic.NumOutputCandidates > 0) ++prefillConfigIndexBase;
        var configs = new MagicNumberConfig?[prefillConfigIndexBase + magic.PrefillLengths.Count];

        var advanced = executorSettings.AdvancedSettings ?? new AdvancedSettings();
        var target = new MagicNumbers();
        // The context length.
        if (contextMagicNumber > 0)
        {
            // ceil(max_num_tokens / R) to cover max_num_tokens with R * target.
            long requestedContext = (executorSettings.MaxNumTokens + contextMultiple - 1) / contextMultiple;
            long targetNumber = advanced.AllowContextLengthExpansion && requestedContext > contextMagicNumber
                ? requestedContext
                : GetTargetNumber(contextMagicNumber, requestedContext);
            // If idx_block is used, this is the target idx_block size, not the target context length (R * target).
            target.ContextLength = targetNumber;
            configs[0] = new MagicNumberConfig(contextMagicNumber, targetNumber, null);
        }
        if (magic.NumOutputCandidates > 0)
        {
            target.NumOutputCandidates = GetTargetNumber(magic.NumOutputCandidates, advanced.NumOutputCandidates);
            configs[contextMagicNumber > 0 ? 1 : 0] = new MagicNumberConfig(magic.NumOutputCandidates, target.NumOutputCandidates, DecodeSignaturePrefix);
        }

        // How many extra magic numbers there are. If > 0, the magic numbers are matched to the target numbers as
        // closely as possible; if < 0, there are too many target numbers and the first ones are skipped.
        var batchSizes = advanced.PrefillBatchSizes.ToList();
        int extraMagicNumbers = magic.PrefillLengths.Count - batchSizes.Count;
        if (magic.PrefillLengths.Count > 0)
        {
            // Match each magic number with the smallest prefill batch size that it holds, in order.
            int itPrefill = 0;
            for (; extraMagicNumbers < 0; ++extraMagicNumbers) ++itPrefill;
            foreach (long magicNumber in magic.PrefillLengths)
            {
                long targetPrefill;
                if (itPrefill == batchSizes.Count || batchSizes[itPrefill] > magicNumber)
                {
                    targetPrefill = GetDefaultTargetNumber(magicNumber);
                }
                else
                {
                    targetPrefill = batchSizes[itPrefill];
                    ++itPrefill;
                }
                // The target prefill length must not be longer than the context length.
                long targetContextLength = contextMultiple * target.ContextLength;
                if (targetContextLength > 0 && targetPrefill > targetContextLength) targetPrefill = targetContextLength;
                target.PrefillLengths.Add(targetPrefill);
            }
            for (int i = 0; i < magic.PrefillLengths.Count; i++)
                configs[prefillConfigIndexBase + i] = new MagicNumberConfig(magic.PrefillLengths[i], target.PrefillLengths[i], PrefillSignaturePrefix);
        }
        MagicNumberConfigs = [.. configs.Select(c => c!)];
        MagicNumberVerifications = null;

        if (advanced.VerifyMagicNumbers)
        {
            List<(string Signature, string TestSignature)>? pairs = null;
            try
            {
                pairs = GetVerificationPairs(model, magic, target);
            }
            catch (Exception e) when (e is InspectionException or LiteRtException)
            {
            }
            if (pairs is { Count: > 0 }) MagicNumberVerifications = [.. pairs.Select(p => new MagicNumberVerification(p.Signature, p.TestSignature, true))];
        }

        var options = new List<EnvironmentOption> { new(EnvironmentOptionTag.MagicNumberConfigs, MagicNumberConfigs) };
        if (MagicNumberVerifications != null) options.Add(new EnvironmentOption(EnvironmentOptionTag.MagicNumberVerifications, MagicNumberVerifications));
        return options;
    }
}
