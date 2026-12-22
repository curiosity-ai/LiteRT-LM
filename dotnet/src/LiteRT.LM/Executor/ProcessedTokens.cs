// Port of runtime/executor/llm_executor_processed_tokens.{h,cc}.
namespace LiteRT.LM.Executor;

/// <summary>Port of <c>TokenData</c>: a token id and, for models that take embeddings, its embeddings.</summary>
public sealed class TokenData(int id, float[]? embedding = null, float[]? perLayerEmbedding = null)
{
    public int Id { get; } = id;
    public float[] Embedding { get; set; } = embedding ?? [];
    public float[] PerLayerEmbedding { get; set; } = perLayerEmbedding ?? [];
}

/// <summary>
/// Port of <c>ProcessedTokens</c>: the tokens whose KV entries the model holds, per output head (token candidate),
/// and the pending input token: the next token to feed, whose step is the count of processed tokens.
/// </summary>
public sealed class ProcessedTokens
{
    private sealed class Tokens
    {
        public List<int> TokenIds = [];
        public TokenData? PendingInputToken;
        public Tokens Clone() => new() { TokenIds = [.. TokenIds], PendingInputToken = PendingInputToken };
    }

    public readonly record struct StepAndToken(int Step, IReadOnlyList<TokenData> Token);

    private List<Tokens> _tokens = [new Tokens()];

    public ProcessedTokens Clone() => new() { _tokens = _tokens.ConvertAll(t => t.Clone()) };

    private int GetStep() => _tokens[0].TokenIds.Count;
    private bool HasPendingInputToken() => _tokens[0].PendingInputToken != null;

    public int TokenCount => GetStep() + (HasPendingInputToken() ? 1 : 0);

    public void ReduceTokenCandidates(int index)
    {
        if (index < 0 || index >= _tokens.Count)
            throw LiteRtLmException.OutOfRange($"index must be less than tokens_.size(), got {index} vs {_tokens.Count}");
        if (index > 0) (_tokens[0], _tokens[index]) = (_tokens[index], _tokens[0]);
        _tokens.RemoveRange(1, _tokens.Count - 1);
    }

    public void BroadcastTokenCandidates(int size)
    {
        if (_tokens.Count != 1) throw LiteRtLmException.FailedPrecondition("ExpandTokenCandidates called with tokens_.size() != 1.");
        if (size < _tokens.Count) throw LiteRtLmException.InvalidArgument($"size must be greater than or equal to 1, got {size}");
        for (int i = 1; i < size; i++) _tokens.Add(_tokens[0].Clone());
    }

    public StepAndToken GetNextUnprocessedToken() => new(GetStep(), GetPendingInputToken());

    public void AddProcessedTokens(IReadOnlyList<int> tokenIds)
    {
        foreach (var t in _tokens) t.TokenIds.AddRange(tokenIds);
    }

    public void AddPendingInputToken(IReadOnlyList<TokenData> token)
    {
        if (token.Count != _tokens.Count)
            throw LiteRtLmException.InvalidArgument($"Token size must be equal to tokens_.size(), got {token.Count} vs {_tokens.Count}");
        if (HasPendingInputToken())
            throw new LiteRtLmException(StatusCode.AlreadyExists, "AddPendingInputToken called with an existing pending token.");
        for (int i = 0; i < token.Count; i++) _tokens[i].PendingInputToken = token[i];
    }

    public void RollBackToStep(int newStep)
    {
        if (newStep < 0) throw LiteRtLmException.Internal($"new_step must be non-negative, got {newStep}");
        if (newStep > TokenCount)
            throw LiteRtLmException.Internal($"new_step must be less than or equal to TokenCount(), got {newStep} vs {TokenCount}");
        if (newStep == TokenCount) return;
        foreach (var t in _tokens)
        {
            if (t.TokenIds.Count > newStep) t.TokenIds.RemoveRange(newStep, t.TokenIds.Count - newStep);
            t.PendingInputToken = null;
        }
    }

    public int[] GetTokenAtStep(int step)
    {
        if (step < 0 || step >= TokenCount) return [];
        if (step == GetStep() && HasPendingInputToken()) return [.. _tokens.Select(t => t.PendingInputToken!.Id)];
        return [.. _tokens.Select(t => t.TokenIds[step])];
    }

    /// <summary>Moves the pending token into the processed tokens; <see cref="StatusCode.NotFound"/> if there is none.</summary>
    public void MarkPendingInputTokenAsProcessed()
    {
        if (!HasPendingInputToken()) throw LiteRtLmException.NotFound("MarkPendingInputTokenAsProcessed called with no pending token.");
        foreach (var t in _tokens)
        {
            t.TokenIds.Add(t.PendingInputToken!.Id);
            t.PendingInputToken = null;
        }
    }

    internal bool TryMarkPendingInputTokenAsProcessed()
    {
        if (!HasPendingInputToken()) return false;
        MarkPendingInputTokenAsProcessed();
        return true;
    }

    public List<int[]> GetCopyOfTokens() =>
        _tokens.ConvertAll(t => t.PendingInputToken != null ? [.. t.TokenIds, t.PendingInputToken.Id] : t.TokenIds.ToArray());

    /// <summary>The processed tokens of the first candidate; there must be no pending token.</summary>
    public IReadOnlyList<int> GetTokensUnsafe()
    {
        if (_tokens[0].PendingInputToken != null) throw new InvalidOperationException("GetTokensUnsafe called with a pending token.");
        return _tokens[0].TokenIds;
    }

    public void InvalidatePendingInputToken()
    {
        foreach (var t in _tokens) t.PendingInputToken = null;
    }

    private TokenData[] GetPendingInputToken() => HasPendingInputToken() ? [.. _tokens.Select(t => t.PendingInputToken!)] : [];
}
