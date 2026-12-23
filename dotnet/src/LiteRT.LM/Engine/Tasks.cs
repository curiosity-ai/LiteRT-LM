// Port of runtime/core/tasks.cc: Prefill, Decode (DecodeOneStep with the internal sampler,
// StopTokenStreamFilter, ShouldStop) and Score / ScoreSingleTokenTargets.
// Decode passes the session's speculative decoding config to the executor's steps, verifies a caller's draft in the first
// step (DecodeConfig.DraftTokenIds), and handles steps of several tokens (speculative rounds): they are cut to the output
// and context budgets and, after a stop token, rolled back so that the executor ends as after single-token steps.
// Not ported: external samplers, LLGuidance constraints, benchmark timing.
using LiteRT.LM.Components;
using LiteRT.LM.Executor;

namespace LiteRT.LM.Engine;

internal static class Tasks
{
    /// <summary>Port of <c>TryGetMaxNumTokens</c>.</summary>
    private static int MaxNumTokens(LockedLlmExecutor e) => e.Settings.MaxNumTokens > 0 ? e.Settings.MaxNumTokens : int.MaxValue;

    /// <summary>Port of <c>Tasks::Prefill</c> for token ids.</summary>
    public static Responses Prefill(LockedLlmExecutor executor, int[] tokenIds) => Prefill(executor, new ExecutorInputs(tokenIds));

    /// <summary>Port of <c>Tasks::Prefill</c>.</summary>
    public static Responses Prefill(LockedLlmExecutor executor, ExecutorInputs inputs)
    {
        int[] tokenIds = inputs.TokenIds;
        int max = MaxNumTokens(executor);
        if (tokenIds.Length >= max)
            throw ExecutorUtils.ContextLimitReachedError($"Input token ids are too long. Exceeding the maximum number of tokens allowed: {tokenIds.Length} >= {max}");
        if (executor.CurrentStep + tokenIds.Length >= max)
            throw ExecutorUtils.ContextLimitReachedError($"Not enough space left in the context window for the input: {executor.CurrentStep} tokens in the context + {tokenIds.Length} input tokens >= {max} max number of tokens.");
        if (tokenIds.Length == 0) throw LiteRtLmException.Internal("Input token ids are empty.");
        executor.Prefill(inputs);
        return new Responses(TaskState.Done);
    }

    /// <summary>Port of <c>StopTokenStreamFilter</c>: holds back tokens that may be the start of a stop sequence.</summary>
    private sealed class StopTokenStreamFilter(StopTokenDetector detector, int numCandidates)
    {
        private readonly List<int>[] _buffer = [.. Enumerable.Range(0, numCandidates).Select(_ => new List<int>())];
        private readonly bool[] _stopped = new bool[numCandidates];

        public List<int>[] ProcessStep(int[][] stepTokens)
        {
            var feed = new List<int>[_buffer.Length];
            detector.ProcessTokens(stepTokens);
            for (int i = 0; i < _buffer.Length; i++)
            {
                if (_stopped[i])
                {
                    feed[i] = [];
                    continue;
                }
                _buffer[i].AddRange(stepTokens[i]);
                if (detector.GetStopTokensFound()[i])
                {
                    int l = detector.GetStepsBeforeStopTokens()[i];
                    int n = _buffer[i].Count - l;
                    feed[i] = n > 0 ? _buffer[i].GetRange(0, n) : [];
                    _buffer[i].Clear(); // Discards the stop token.
                    _stopped[i] = true;
                }
                else
                {
                    int maxLength = detector.MaxPartialStopTokenLength(i);
                    if (maxLength > 0)
                    {
                        int n = _buffer[i].Count - maxLength;
                        if (n > 0)
                        {
                            feed[i] = _buffer[i].GetRange(0, n);
                            _buffer[i].RemoveRange(0, n);
                        }
                        else feed[i] = [];
                    }
                    else
                    {
                        feed[i] = [.. _buffer[i]];
                        _buffer[i].Clear();
                    }
                }
            }
            return feed;
        }
    }

    /// <summary>Port of <c>ShouldStop</c> (no benchmark).</summary>
    private static bool ShouldStop(bool hitStopTokens, int numDecodedSteps, int currentStep, int maxNumTokens, int maxOutputTokens) =>
        hitStopTokens || currentStep >= maxNumTokens || numDecodedSteps >= maxOutputTokens;

    /// <summary>Port of <c>Tasks::Decode</c> with the executor's internal sampler.</summary>
    public static Responses Decode(LockedLlmExecutor executor, Tokenizer.Tokenizer tokenizer, StopTokenDetector stopTokenDetector,
        int numOutputCandidates, RandomState randomState, int maxOutputTokens, Action<Responses>? callback = null, CancellationToken cancellation = default,
        DecodeConfig? decodeConfig = null, SpeculativeDecodingConfig? speculativeDecodingConfig = null)
    {
        var draftTokenIds = decodeConfig?.DraftTokenIds ?? [];
        if (draftTokenIds.Count > 0)
        {
            // The budgets may cut the draft, even to nothing, before VerifyDraft sees it: the whole draft is checked here.
            if (numOutputCandidates != 1) throw LiteRtLmException.FailedPrecondition("Draft verification supports a single output candidate only.");
            if (!executor.SupportsDraftVerification)
                throw LiteRtLmException.FailedPrecondition("Draft verification is not supported by backend: LiteRT Compiled Model");
            DraftVerification.ValidateDraftTokenIds([.. draftTokenIds], executor.VocabSize);
        }
        var pendingDraft = draftTokenIds.ToList();
        // DecodeOneStep::Create: the enabled constraints, in upstream's order, over the tokenizer's vocabulary.
        var composite = new Components.ConstrainedDecoding.CompositeConstraint();
        if (decodeConfig?.RepetitionPenaltyConfig is { Enabled: true } rp)
            composite.AddConstraint(new Components.ConstrainedDecoding.RepetitionPenaltyConstraint(tokenizer.VocabSize, rp));
        if (decodeConfig?.NoRepeatNgramConfig is { Enabled: true } nr)
            composite.AddConstraint(new Components.ConstrainedDecoding.NoRepeatNgramConstraint(tokenizer.VocabSize, nr));
        if (decodeConfig?.SuppressTokensConfig is { Enabled: true } st)
            composite.AddConstraint(new Components.ConstrainedDecoding.SuppressTokensConstraint(tokenizer.VocabSize, st));
        // Tasks::Decode wraps the user constraint in the thinking budget constraint whenever thinking is enabled
        // (budget != 0): even with an unlimited budget (-1) it suspends the user constraint until the thinking phase
        // ends. DecodeOneStep adds it last.
        var constraint = decodeConfig?.Constraint;
        if (decodeConfig?.ThinkingTokenBudget is { } budget && budget != 0 && decodeConfig.ThinkingEndTokenIds.Count > 0)
            constraint = new Components.ConstrainedDecoding.ThinkingBudgetConstraint(constraint, budget, decodeConfig.ThinkingStartTokenIds,
                decodeConfig.ThinkingEndTokenIds, tokenizer.GetTokens().Count, decodeConfig.ThinkingEmptyBodyEndTokenIds);
        if (constraint is not null) composite.AddConstraint(constraint);
        var constrainedDecoder = composite.IsEmpty ? null : new Components.ConstrainedDecoding.ConstrainedDecoder(composite, numOutputCandidates);
        var finalTexts = Enumerable.Range(0, numOutputCandidates).Select(_ => new System.Text.StringBuilder()).ToArray();
        var finalTokenIds = Enumerable.Range(0, numOutputCandidates).Select(_ => new List<int>()).ToArray();
        int stepBefore = executor.CurrentStep;
        int maxNumTokens = MaxNumTokens(executor);
        var detokenizer = new Tokenizer.BufferedStreamingDetokenizer(tokenizer, numOutputCandidates);
        var filter = new StopTokenStreamFilter(stopTokenDetector, numOutputCandidates);
        while (true)
        {
            if (cancellation.IsCancellationRequested) throw new LiteRtLmException(StatusCode.Cancelled, "Process cancelled.");
            // max_output_tokens and max_num_tokens count tokens, not steps: a speculative step must not take the turn past
            // either limit (at least one token per step, ShouldStop ends the turn).
            int tokensInContext = executor.CurrentStep;
            int outputBudgetLeft = maxOutputTokens == int.MaxValue ? int.MaxValue : maxOutputTokens - (tokensInContext - stepBefore);
            int contextBudgetLeft = maxNumTokens == int.MaxValue ? int.MaxValue : maxNumTokens - tokensInContext;
            int maxTokensThisStep = Math.Max(1, Math.Min(outputBudgetLeft, contextBudgetLeft));
            // DecodeOneStep::Run with the internal sampling path.
            if (pendingDraft.Count >= maxTokensThisStep) pendingDraft.RemoveRange(maxTokensThisStep - 1, pendingDraft.Count - (maxTokensThisStep - 1));
            int[][] tokenIds;
            if (pendingDraft.Count > 0)
            {
                var draft = pendingDraft.ToArray();
                pendingDraft.Clear();
                tokenIds = [[.. executor.VerifyDraft(draft, randomState, constrainedDecoder, speculativeDecodingConfig, cancellation).Tokens]];
            }
            else tokenIds = executor.Decode(randomState, constrainedDecoder, speculativeDecodingConfig);
            bool allDone = false;
            var stepTexts = new string[numOutputCandidates];
            var stepIds = new int[numOutputCandidates][];
            int sequenceLength = tokenIds[0].Length;
            for (int b = 1; b < tokenIds.Length; b++)
                if (tokenIds[b].Length != sequenceLength)
                    throw LiteRtLmException.Internal("The current implementation of ProcessTokens() requires that latest_tokens must contain sequences of the same length.");
            if (sequenceLength > maxTokensThisStep)
            {
                // Drop the tokens beyond the budget, so that the last emitted token becomes the pending input token.
                executor.SetCurrentStep(executor.CurrentStep - (sequenceLength - maxTokensThisStep));
                sequenceLength = maxTokensThisStep;
            }
            for (int step = 0; step < sequenceLength && !allDone; step++)
            {
                var stepTokens = new int[numOutputCandidates][];
                for (int b = 0; b < numOutputCandidates; b++) stepTokens[b] = [tokenIds[b][step]];
                var toFeed = filter.ProcessStep(stepTokens);
                var released = detokenizer.ProcessStep(toFeed);
                for (int i = 0; i < numOutputCandidates; i++)
                {
                    stepTexts[i] += released[i].Text;
                    stepIds[i] = [.. stepIds[i] ?? [], .. released[i].TokenIds];
                }
                if (stopTokenDetector.AllDone())
                {
                    int after = sequenceLength - 1 - step;
                    if (after > 0) executor.SetCurrentStep(executor.CurrentStep - after);
                    allDone = true;
                }
            }
            bool any = false;
            for (int j = 0; j < numOutputCandidates; j++)
            {
                if (string.IsNullOrEmpty(stepTexts[j])) continue;
                any = true;
                finalTexts[j].Append(stepTexts[j]);
                finalTokenIds[j].AddRange(stepIds[j]);
            }
            if (callback != null && any)
                callback(new Responses(TaskState.Processing) { Texts = [.. stepTexts.Select(t => t ?? "")], TokenIds = [.. stepIds.Select(t => t ?? [])] });
            int current = executor.CurrentStep;
            if (ShouldStop(allDone, current - stepBefore, current, maxNumTokens, maxOutputTokens)) break;
        }
        var flushed = detokenizer.Flush();
        for (int j = 0; j < numOutputCandidates; j++)
        {
            if (flushed[j].Text.Length == 0) continue;
            finalTexts[j].Append(flushed[j].Text);
            finalTokenIds[j].AddRange(flushed[j].TokenIds);
            callback?.Invoke(new Responses(TaskState.Processing) { Texts = [flushed[j].Text], TokenIds = [flushed[j].TokenIds] });
        }
        var state = executor.CurrentStep >= maxNumTokens ? TaskState.MaxNumTokensReached : TaskState.Done;
        // With the internal sampler the scores are zero (upstream only scores external sampling).
        return new Responses(state)
        {
            Texts = [.. finalTexts.Select(t => t.ToString())],
            Scores = [.. new float[numOutputCandidates]],
            TokenIds = [.. finalTokenIds.Select(t => t.ToArray())],
        };
    }

    /// <summary>Port of <c>Tasks::Score</c> (and <c>ScoreSingleTokenTargets</c>).</summary>
    public static Responses Score(LockedLlmExecutor executor, Tokenizer.Tokenizer tokenizer, IReadOnlyList<string> targetTexts,
        float temperature, int lastPrefillTokenId, bool storeTokenLengths)
    {
        int n = targetTexts.Count;
        int max = MaxNumTokens(executor);
        var ids = targetTexts.Select(tokenizer.TextToTokenIds).ToList();
        int maxTarget = ids.Max(x => x.Length);
        if (maxTarget >= max)
            throw ExecutorUtils.ContextLimitReachedError($"Input token ids are too long. Exceeding the maximum number of tokens allowed: {maxTarget} >= {max}");
        if (executor.CurrentStep + maxTarget > max)
            throw ExecutorUtils.ContextLimitReachedError($"Not enough space left in the context window to score target: {executor.CurrentStep} tokens in the context + {maxTarget} target tokens > {max} max number of tokens.");
        if (n > 1 && ids.All(x => x.Length == 1))
        {
            var logits = executor.DecodeLogits([lastPrefillTokenId]).AsSpan<float>();
            var scores = new List<float>();
            var tokenScores = new List<float[]>();
            foreach (var t in ids)
            {
                float ll = ScoringCpuUtil.ComputeLogLikelihood(logits, t, temperature)[0];
                scores.Add(ll);
                tokenScores.Add([ll]);
            }
            return new Responses(TaskState.Done)
            {
                Scores = scores, TokenScores = tokenScores, TokenIds = ids,
                TokenLengths = storeTokenLengths ? [.. Enumerable.Repeat(1, n)] : [],
            };
        }
        if (n != 1) throw LiteRtLmException.Unimplemented("Scoring several multi-token targets needs several output heads, which is not ported yet.");
        var total = new float[n];
        var perToken = Enumerable.Range(0, n).Select(_ => new List<float>()).ToArray();
        int decodedId = lastPrefillTokenId;
        for (int i = 0; i < maxTarget; i++)
        {
            // DecodeOneStep::RunScoreStep: feed the previous token, score the target's next token.
            var logits = executor.DecodeLogits([decodedId]).AsSpan<float>();
            int stepId = i < ids[0].Length ? ids[0][i] : 0;
            float ll = ScoringCpuUtil.ComputeLogLikelihood(logits, [stepId], temperature)[0];
            decodedId = stepId;
            if (i < ids[0].Length)
            {
                total[0] += ll;
                perToken[0].Add(ll);
            }
        }
        return new Responses(TaskState.Done)
        {
            Scores = [.. total], TokenScores = [.. perToken.Select(p => p.ToArray())], TokenIds = ids,
            TokenLengths = storeTokenLengths ? [.. ids.Select(x => x.Length)] : [],
        };
    }
}
