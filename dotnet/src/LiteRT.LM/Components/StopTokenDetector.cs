// Port of runtime/components/stop_token_detector.{h,cc}.
namespace LiteRT.LM.Components;

/// <summary>Port of <c>StopTokenDetector</c>: tracks, per batch item, progress through the stop token sequences.</summary>
public sealed class StopTokenDetector
{
    private readonly List<int[]> _stopSequences = [];
    private bool[] _stopTokenFound = [];
    private int[] _maxMatchProgress = [];
    private List<int[]> _matchProgress = [];
    private int[] _matchedStopSequenceLength = [];

    public StopTokenDetector(int batchSize)
    {
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize), "Batch size must be greater than 0.");
        ResetBatch(batchSize);
    }

    private StopTokenDetector() { }

    /// <summary>A copy of the detector, with its stop sequences and match progress (upstream's copy constructor).</summary>
    public StopTokenDetector Clone()
    {
        var copy = new StopTokenDetector
        {
            _stopTokenFound = [.. _stopTokenFound], _maxMatchProgress = [.. _maxMatchProgress],
            _matchProgress = _matchProgress.ConvertAll(p => (int[])p.Clone()), _matchedStopSequenceLength = [.. _matchedStopSequenceLength],
        };
        copy._stopSequences.AddRange(_stopSequences);
        return copy;
    }

    public IReadOnlyList<int[]> StopSequences => _stopSequences;

    /// <summary>Port of <c>AddStopTokenSequence</c> (duplicates are ignored).</summary>
    public void AddStopTokenSequence(IReadOnlyList<int> stopSequence)
    {
        if (stopSequence.Count == 0) throw LiteRtLmException.InvalidArgument("Cannot add an empty stop token sequence.");
        if (_stopSequences.Any(s => s.SequenceEqual(stopSequence))) return;
        _stopSequences.Add([.. stopSequence]);
        for (int i = 0; i < _matchProgress.Count; i++) _matchProgress[i] = [.. _matchProgress[i], 0];
    }

    /// <summary>Port of <c>ResetBatch</c>: 0 keeps the current batch size.</summary>
    public void ResetBatch(int batchSize = 0)
    {
        int n = batchSize == 0 ? _stopTokenFound.Length : batchSize;
        _stopTokenFound = new bool[n];
        _maxMatchProgress = new int[n];
        _matchProgress = [.. Enumerable.Range(0, n).Select(_ => new int[_stopSequences.Count])];
        _matchedStopSequenceLength = new int[n];
    }

    /// <summary>Port of <c>ProcessTokens</c>: one new token per batch item.</summary>
    public void ProcessTokens(ReadOnlySpan<int> latestTokens)
    {
        if (latestTokens.Length != _stopTokenFound.Length)
            throw LiteRtLmException.InvalidArgument($"Size of latest_tokens ({latestTokens.Length}) does not match configured batch size ({_stopTokenFound.Length}).");
        if (_stopSequences.Count == 0)
            throw LiteRtLmException.InvalidArgument("No stop sequences to check against. Did you forget to call AddStopTokenSequence()?");
        for (int i = 0; i < latestTokens.Length; i++)
        {
            if (_stopTokenFound[i])
            {
                _matchedStopSequenceLength[i]++;
                continue;
            }
            _maxMatchProgress[i] = 0;
            int token = latestTokens[i];
            for (int k = 0; k < _stopSequences.Count; k++)
            {
                var seq = _stopSequences[k];
                ref int len = ref _matchProgress[i][k];
                if (len < seq.Length && seq[len] == token) len++;
                else len = seq[0] == token ? 1 : 0;
                if (len > 0 && len == seq.Length)
                {
                    _stopTokenFound[i] = true;
                    _matchedStopSequenceLength[i] = seq.Length;
                }
                _maxMatchProgress[i] = Math.Max(_maxMatchProgress[i], len);
            }
        }
    }

    /// <summary>Port of the <c>std::vector&lt;std::vector&lt;int&gt;&gt;</c> overload: single tokens only.</summary>
    public void ProcessTokens(IReadOnlyList<IReadOnlyList<int>> latestTokens)
    {
        if (latestTokens.Count != _stopTokenFound.Length)
            throw LiteRtLmException.InvalidArgument($"Size of latest_tokens ({latestTokens.Count}) does not match configured batch size ({_stopTokenFound.Length}).");
        var flat = new int[latestTokens.Count];
        for (int i = 0; i < flat.Length; i++)
        {
            if (latestTokens[i].Count != 1)
                throw LiteRtLmException.Internal("The current implementation of ProcessTokens() requires that latest_tokens must contain only single tokens.");
            flat[i] = latestTokens[i][0];
        }
        ProcessTokens(flat);
    }

    public int MaxPartialStopTokenLength(int index) => _maxMatchProgress[index];

    /// <summary>Port of <c>GetStepsBeforeStopTokens</c>: per item, the matched stop length plus the tokens after it.</summary>
    public IReadOnlyList<int> GetStepsBeforeStopTokens() => _matchedStopSequenceLength;

    public IReadOnlyList<bool> GetStopTokensFound() => _stopTokenFound;

    /// <summary>Port of <c>AllDone</c>.</summary>
    public bool AllDone()
    {
        if (_stopTokenFound.Length == 0)
            throw LiteRtLmException.FailedPrecondition("The Detector is not initialized with non-zero batch size. Did you forget to call ResetBatch() or AddStopTokenSequence() ??");
        return _stopTokenFound.All(f => f);
    }
}
