// Port of runtime/core/tasks.cc: Prefill, Decode (DecodeOneStep with the internal or an external sampler,
// StopTokenStreamFilter, ShouldStop, PrefillLastSampledTokens) and Score / ScoreSingleTokenTargets.
// Decode passes the session's speculative decoding config to the executor's steps, verifies a caller's draft in the first
// step (DecodeConfig.DraftTokenIds), and handles steps of several tokens (speculative rounds): they are cut to the output
// and context budgets and, after a stop token, rolled back so that the executor ends as after single-token steps.
// With a BenchmarkInfo (benchmarking enabled), Prefill and Decode time their turns, Decode runs a fixed number of steps
// when BenchmarkParams.num_decode_tokens is set, and both report the executor's max number of tokens / statistics.
// Not ported: the executor profile summary (the port's executor has no profiler), and DecodeOneStep's TimeMarkDelta marks ("executor_decode_and_sample", ...): upstream records them on
// DecodeOneStep's own copy of the BenchmarkInfo, so they never reach the session's.
// The tasks run on any LlmExecutor (the session's LockedLlmExecutor, or e.g. a fake executor in tests).
using LiteRT.LM.Components;
using LiteRT.LM.Executor;

namespace LiteRT.LM.Engine;

internal static class Tasks
{
    /// <summary>Port of <c>TryGetMaxNumTokens</c>.</summary>
    private static int MaxNumTokens(LlmExecutor e) => e.Settings.MaxNumTokens > 0 ? e.Settings.MaxNumTokens : int.MaxValue;

    /// <summary>Port of <c>Tasks::Prefill</c> for token ids.</summary>
    public static Responses Prefill(LlmExecutor executor, int[] tokenIds, BenchmarkInfo? benchmarkInfo = null, bool waitForCompletion = true,
        RandomState? randomState = null) =>
        Prefill(executor, new ExecutorInputs(tokenIds), benchmarkInfo, waitForCompletion, randomState);

    /// <summary>Port of <c>Tasks::Prefill</c>.</summary>
    public static Responses Prefill(LlmExecutor executor, ExecutorInputs inputs, BenchmarkInfo? benchmarkInfo = null, bool waitForCompletion = true,
        RandomState? randomState = null)
    {
        int[] tokenIds = inputs.TokenIds;
        int max = MaxNumTokens(executor);
        if (tokenIds.Length >= max)
            throw ExecutorUtils.ContextLimitReachedError($"Input token ids are too long. Exceeding the maximum number of tokens allowed: {tokenIds.Length} >= {max}");
        if (executor.CurrentStep + tokenIds.Length >= max)
            throw ExecutorUtils.ContextLimitReachedError($"Not enough space left in the context window for the input: {executor.CurrentStep} tokens in the context + {tokenIds.Length} input tokens >= {max} max number of tokens.");
        if (tokenIds.Length == 0) throw LiteRtLmException.Internal("Input token ids are empty.");
        // Wait for prefill to complete if benchmark mode is enabled.
        var prefillParams = new ExecutorPrefillParams { WaitForCompletion = waitForCompletion || benchmarkInfo is not null, RandomState = randomState };
        benchmarkInfo?.TimePrefillTurnStart();
        executor.Prefill(inputs, prefillParams);
        if (benchmarkInfo is not null)
        {
            benchmarkInfo.TimePrefillTurnEnd(tokenIds.Length);
            // Unlike TryGetMaxNumTokens(), don't fall back to a default value: report only the max number of tokens that
            // the executor actually resolved.
            benchmarkInfo.SetMaxNumTokens(executor.Settings.MaxNumTokens);
        }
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

    /// <summary>Port of <c>ShouldStop</c>: a stop token only ends the turn when the benchmark requests no fixed number of
    /// decode steps.</summary>
    private static bool ShouldStop(bool hitStopTokens, int benchmarkDecodeTokenCount, int numDecodedSteps, int currentStep, int maxNumTokens,
        int maxOutputTokens)
    {
        if (hitStopTokens && benchmarkDecodeTokenCount == 0) return true;
        if (benchmarkDecodeTokenCount > 0 && numDecodedSteps >= benchmarkDecodeTokenCount) return true;
        return currentStep >= maxNumTokens || numDecodedSteps >= maxOutputTokens;
    }

    /// <summary>Port of <c>PrefillLastSampledTokens</c>: prefills the tokens sampled by the external sampler at the last
    /// decode step again, at the step that the decode already counted for them, so that the executor holds them as pending
    /// input tokens. This does not take more space in the context window, so unlike <see cref="Prefill(LlmExecutor, ExecutorInputs, BenchmarkInfo?, bool, RandomState?)"/>,
    /// it does not leave room for a following decode step.</summary>
    private static void PrefillLastSampledTokens(LlmExecutor executor, int[] decodedIds, RandomState randomState)
    {
        var inputs = new ExecutorInputs([.. decodedIds]);
        executor.SetCurrentStep(executor.CurrentStep - 1);
        executor.Prefill(inputs, new ExecutorPrefillParams { WaitForCompletion = true, RandomState = randomState });
    }

    /// <summary>Port of <c>Tasks::Decode</c>, with the executor's internal sampler, or with <paramref name="sampler"/>
    /// (an external sampler): each step then takes the logits of <paramref name="decodedIds"/> (one token per output
    /// candidate, updated in place with the sampled tokens) from the executor, applies the constraints and samples them
    /// with uniforms drawn from <paramref name="randomState"/>; the responses carry the sampled tokens' scores (the
    /// mean log probability of each candidate's emitted tokens, -inf for a candidate without any), and the last sampled
    /// tokens are prefilled again at the end of the decode (also a cancelled one).</summary>
    /// <remarks>Like upstream's DecodeOneStep, the decode works on its own copy of <paramref name="stopTokenDetector"/>.
    /// A cancellation during a step discards the step's output. With a <paramref name="callback"/> (streaming), the texts go to
    /// the callback and the result holds the end state only.</remarks>
    public static Responses Decode(LlmExecutor executor, Tokenizer.Tokenizer tokenizer, StopTokenDetector stopTokenDetector,
        int numOutputCandidates, RandomState randomState, int maxOutputTokens, Action<Responses>? callback = null, CancellationToken cancellation = default,
        DecodeConfig? decodeConfig = null, SpeculativeDecodingConfig? speculativeDecodingConfig = null, BenchmarkInfo? benchmarkInfo = null,
        Sampler? sampler = null, int[]? decodedIds = null)
    {
        bool isCustomSampling = sampler is not null;
        var draftTokenIds = decodeConfig?.DraftTokenIds ?? [];
        if (draftTokenIds.Count > 0)
        {
            // The budgets may cut the draft, even to nothing, before VerifyDraft sees it: the whole draft is checked here.
            // The external sampler's decode steps can't verify drafts.
            if (isCustomSampling) throw LiteRtLmException.FailedPrecondition("Draft verification doesn't support external sampling.");
            if (numOutputCandidates != 1) throw LiteRtLmException.FailedPrecondition("Draft verification supports a single output candidate only.");
            LlmExecutor.CheckSupportsDraftVerification(executor);
            DraftVerification.ValidateDraftTokenIds([.. draftTokenIds], executor.VocabSize);
        }
        int benchmarkDecodeTokenCount = 0;
        if (benchmarkInfo is not null)
        {
            // Stats are executor-wide; this also clears steps of other sessions sharing the executor. Benchmarks are
            // expected to run single-session.
            if (benchmarkInfo.GetTotalDecodeTurns() == 0) executor.ResetExecutorStats();
            benchmarkDecodeTokenCount = benchmarkInfo.GetBenchmarkParams().NumDecodeTokens;
            benchmarkInfo.TimeDecodeTurnStart();
        }
        // DecodeOneStep: a fixed-length benchmark decode ignores stop tokens.
        bool stopOnStopTokens = benchmarkInfo is null || benchmarkInfo.GetBenchmarkParams().NumDecodeTokens <= 0;
        // DecodeOneStep's stop_token_detector_ is a copy of the caller's.
        stopTokenDetector = stopTokenDetector.Clone();
        var pendingDraft = draftTokenIds.ToList();
        // DecodeOneStep::Create: the enabled constraints, in upstream's order, over the tokenizer's vocabulary.
        var composite = Components.ConstrainedDecoding.CompositeConstraint.Create();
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
        // DecodeOneStep's external sampling state: the scores of the candidates (scores_tensor_), the uniforms of a
        // sampling call, and whether the first step still has to run (its decoded ids come from the prefill, so the
        // constraints don't see them).
        var stepScores = isCustomSampling ? new float[numOutputCandidates] : null;
        var uniforms = isCustomSampling ? new float[numOutputCandidates] : null;
        bool isFirstStep = true;
        // The accumulated scores and the number of decoded tokens of each candidate (for custom sampling).
        var accumulatedScores = new float[numOutputCandidates];
        var numDecodedTokens = new int[numOutputCandidates];
        var finalTexts = Enumerable.Range(0, numOutputCandidates).Select(_ => new System.Text.StringBuilder()).ToArray();
        var finalTokenIds = Enumerable.Range(0, numOutputCandidates).Select(_ => new List<int>()).ToArray();
        int stepBefore = executor.CurrentStep;
        int maxNumTokens = MaxNumTokens(executor);
        // Copies the executor's stats into the benchmark info at the end of a decode turn, whether it completed or was
        // cancelled (record_executor_benchmark_info).
        void RecordExecutorBenchmarkInfo()
        {
            if (executor.GetExecutorStats() is { } stats) benchmarkInfo!.SetExecutorStats(stats);
        }
        bool firstDecodeStepTimed = false;
        var detokenizer = new Tokenizer.BufferedStreamingDetokenizer(tokenizer, numOutputCandidates);
        var filter = new StopTokenStreamFilter(stopTokenDetector, numOutputCandidates);
        while (true)
        {
            if (cancellation.IsCancellationRequested)
            {
                if (benchmarkInfo is not null)
                {
                    // If the process is cancelled, we need to end this benchmark phase.
                    benchmarkInfo.TimeDecodeTurnEnd((long)(executor.CurrentStep - stepBefore) * numOutputCandidates);
                    RecordExecutorBenchmarkInfo();
                }
                // For external sampling, the sampled tokens are provided by the sampler. We must run one prefill to add
                // the last token as pending token in the LLM Executor when cancellation happens.
                if (isCustomSampling) PrefillLastSampledTokens(executor, decodedIds!, randomState);
                throw new LiteRtLmException(StatusCode.Cancelled, "Process cancelled.");
            }
            // max_output_tokens and max_num_tokens count tokens, not steps: a speculative step must not take the turn past
            // either limit (at least one token per step, ShouldStop ends the turn).
            int tokensInContext = executor.CurrentStep;
            int outputBudgetLeft = maxOutputTokens == int.MaxValue ? int.MaxValue : maxOutputTokens - (tokensInContext - stepBefore);
            int contextBudgetLeft = maxNumTokens == int.MaxValue ? int.MaxValue : maxNumTokens - tokensInContext;
            int maxTokensThisStep = Math.Max(1, Math.Min(outputBudgetLeft, contextBudgetLeft));
            // DecodeOneStep::Run with the internal sampling path.
            if (pendingDraft.Count >= maxTokensThisStep) pendingDraft.RemoveRange(maxTokensThisStep - 1, pendingDraft.Count - (maxTokensThisStep - 1));
            var decodeParams = new ExecutorDecodeParams
            {
                Cancelled = cancellation, SpeculativeDecodingConfig = speculativeDecodingConfig ?? new SpeculativeDecodingConfig(),
                RandomState = randomState, ConstrainedDecoder = constrainedDecoder,
                MaxNumTokensToEmit = maxTokensThisStep < int.MaxValue ? maxTokensThisStep : null,
            };
            int[][] tokenIds;
            if (isCustomSampling)
            {
                // DecodeAndSample's external sampling path.
                if (decodedIds is null) throw LiteRtLmException.Internal("decoded_ids must be provided for external sampling.");
                var inputs = new ExecutorInputs([.. decodedIds]);
                // Update the constraint state only with decode ids. If this is the first step, the last token ids come
                // from the prefill, therefore should be ignored.
                if (!isFirstStep && constrainedDecoder is not null) constrainedDecoder.UpdateState(decodedIds);
                var outputLogits = executor.DecodeLogits(inputs);
                // If constraints are active, process the logits based on the current state.
                constrainedDecoder?.ProcessLogits(outputLogits);
                // One uniform per output candidate. Drawn even for greedy sampling, which ignores them.
                SamplerParamsUtil.DrawUniforms(randomState.Sampling, uniforms);
                sampler!.SampleToIdAndScoreBuffer(outputLogits, decodedIds, stepScores, uniforms);
                tokenIds = new int[numOutputCandidates][];
                for (int b = 0; b < numOutputCandidates; b++) tokenIds[b] = [decodedIds[b]];
            }
            else if (pendingDraft.Count > 0)
            {
                var draft = pendingDraft.ToArray();
                pendingDraft.Clear();
                tokenIds = [[.. executor.VerifyDraft(draft, decodeParams).Tokens]];
            }
            else tokenIds = executor.Decode(decodeParams);
            if (benchmarkInfo is not null && !firstDecodeStepTimed)
            {
                benchmarkInfo.TimeInitToFirstTokenEnd();
                firstDecodeStepTimed = true;
            }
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
                isFirstStep = false;
                if (stopOnStopTokens && stopTokenDetector.AllDone())
                {
                    int after = sequenceLength - 1 - step;
                    if (after > 0) executor.SetCurrentStep(executor.CurrentStep - after);
                    allDone = true;
                }
            }
            // A step that a cancellation interrupted emits nothing: the loop ends with the cancellation.
            if (cancellation.IsCancellationRequested) continue;
            bool any = false;
            var streamedScores = callback != null ? new float[numOutputCandidates] : null;
            for (int j = 0; j < numOutputCandidates; j++)
            {
                if (string.IsNullOrEmpty(stepTexts[j])) continue;
                any = true;
                finalTexts[j].Append(stepTexts[j]);
                finalTokenIds[j].AddRange(stepIds[j]);
                if (isCustomSampling)
                {
                    if (streamedScores != null) streamedScores[j] = stepScores![j];
                    else
                    {
                        accumulatedScores[j] += stepScores![j];
                        numDecodedTokens[j]++;
                    }
                }
            }
            if (callback != null && any)
                callback(new Responses(TaskState.Processing)
                {
                    // Each streamed step has a score per candidate (zero with the internal sampler, and for the candidates
                    // without text in the step).
                    Texts = [.. stepTexts.Select(t => t ?? "")], Scores = [.. streamedScores!], TokenIds = [.. stepIds.Select(t => t ?? [])],
                });
            int current = executor.CurrentStep;
            if (ShouldStop(allDone, benchmarkDecodeTokenCount, current - stepBefore, current, maxNumTokens, maxOutputTokens)) break;
        }
        var flushed = detokenizer.Flush();
        bool anyFlushed = false;
        var flushedTexts = new string[numOutputCandidates];
        var flushedIds = new int[numOutputCandidates][];
        for (int j = 0; j < numOutputCandidates; j++)
        {
            flushedTexts[j] = "";
            flushedIds[j] = [];
            if (flushed[j].Text.Length == 0) continue;
            anyFlushed = true;
            flushedTexts[j] = flushed[j].Text;
            flushedIds[j] = [.. flushed[j].TokenIds];
            finalTexts[j].Append(flushed[j].Text);
            finalTokenIds[j].AddRange(flushed[j].TokenIds);
        }
        // The released texts of all candidates in one response, unless the decode was cancelled.
        if (callback != null && anyFlushed && !cancellation.IsCancellationRequested)
            callback(new Responses(TaskState.Processing) { Texts = [.. flushedTexts], TokenIds = [.. flushedIds] });
        if (benchmarkInfo is not null)
        {
            benchmarkInfo.TimeDecodeTurnEnd((long)(executor.CurrentStep - stepBefore) * numOutputCandidates);
            RecordExecutorBenchmarkInfo();
        }
        // For external sampling, the sampled tokens are provided by the sampler. We must run one prefill to add the stop
        // token as pending token in the LLM Executor when the stop condition is met.
        if (isCustomSampling) PrefillLastSampledTokens(executor, decodedIds!, randomState);
        var state = executor.CurrentStep >= maxNumTokens ? TaskState.MaxNumTokensReached : TaskState.Done;
        // A streaming decode has sent its texts to the callback: the result is the end state only.
        if (callback != null) return new Responses(state);
        // With the internal sampler the scores are zero (upstream only scores external sampling); with an external
        // sampler, the mean score of each candidate's decoded tokens.
        var finalScores = new float[numOutputCandidates];
        if (isCustomSampling)
            for (int j = 0; j < numOutputCandidates; j++)
                finalScores[j] = numDecodedTokens[j] > 0 ? accumulatedScores[j] / numDecodedTokens[j] : float.NegativeInfinity;
        return new Responses(state)
        {
            Texts = [.. finalTexts.Select(t => t.ToString())],
            Scores = [.. finalScores],
            TokenIds = [.. finalTokenIds.Select(t => t.ToArray())],
        };
    }

    /// <summary>Port of <c>Tasks::Score</c> (and <c>ScoreSingleTokenTargets</c>): the log-likelihood of each target
    /// text, scored as one output candidate each. <paramref name="decodedIds"/> holds the token fed by the first scoring
    /// step: one per candidate (upstream's [batch, 1] decoded_ids tensor), or a single one for single-token targets,
    /// which are all scored from one decode step.</summary>
    public static Responses Score(LlmExecutor executor, Tokenizer.Tokenizer tokenizer, IReadOnlyList<string> targetTexts,
        float temperature, int[] decodedIds, bool storeTokenLengths)
    {
        int n = targetTexts.Count;
        int max = MaxNumTokens(executor);
        var ids = targetTexts.Select(tokenizer.TextToTokenIds).ToList();
        int maxTarget = ids.Count == 0 ? 0 : ids.Max(x => x.Length);
        if (maxTarget >= max)
            throw ExecutorUtils.ContextLimitReachedError($"Input token ids are too long. Exceeding the maximum number of tokens allowed: {maxTarget} >= {max}");
        if (executor.CurrentStep + maxTarget > max)
            throw ExecutorUtils.ContextLimitReachedError($"Not enough space left in the context window to score target: {executor.CurrentStep} tokens in the context + {maxTarget} target tokens > {max} max number of tokens.");
        if (n > 1 && ids.All(x => x.Length == 1) && decodedIds.Length == 1)
        {
            var logits = GetLogitsAsFloats(executor.DecodeLogits(new ExecutorInputs(decodedIds)), batchSize: 1);
            var scores = new List<float>();
            var tokenScores = new List<float[]>();
            foreach (var t in ids)
            {
                // Same computation as scoring each target on its own.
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
        var total = new float[n];
        var perToken = Enumerable.Range(0, n).Select(_ => new List<float>()).ToArray();
        // We support multiple targets by padding the targets with a null token which does not exist in the vocabulary
        // and thus does not contribute to the perplexity.
        var stepIds = new int[n];
        int[] decoded = [.. decodedIds];
        for (int i = 0; i < maxTarget; i++)
        {
            for (int j = 0; j < n; j++) stepIds[j] = i < ids[j].Length ? ids[j][i] : 0;
            // DecodeOneStep::RunScoreStep: feed the decoded ids, score the targets' next tokens, which become the decoded
            // ids of the next step.
            var logits = GetLogitsAsFloats(executor.DecodeLogits(new ExecutorInputs(decoded)), n);
            decoded = [.. stepIds];
            var ll = ScoringCpuUtil.ComputeLogLikelihood(logits, stepIds, temperature);
            for (int j = 0; j < n; j++)
            {
                // Only add the log likelihood of the non-padded tokens to the score.
                if (i >= ids[j].Length) continue;
                total[j] += ll[j];
                perToken[j].Add(ll[j]);
            }
        }
        return new Responses(TaskState.Done)
        {
            Scores = [.. total], TokenScores = [.. perToken.Select(p => p.ToArray())], TokenIds = ids,
            TokenLengths = storeTokenLengths ? [.. ids.Select(x => x.Length)] : [],
        };
    }

    /// <summary>Port of <c>GetLogitsAsFloats</c>: the float32 logits of one decode step ([batch, 1, vocab]).</summary>
    private static ReadOnlySpan<float> GetLogitsAsFloats(TensorBuffer outputLogits, int batchSize)
    {
        var dims = outputLogits.TensorType.Layout.Dimensions;
        if (dims.Length != 3) throw LiteRtLmException.Internal("Output logits must have shape [batch, seq, vocab].");
        if (dims[0] != batchSize) throw LiteRtLmException.Internal("Logits batch size does not match the input batch size.");
        if (dims[1] != 1) throw LiteRtLmException.Internal("Scoring expects a single decode step.");
        if (outputLogits.TensorType.ElementType != ElementType.Float32)
            throw LiteRtLmException.InvalidArgument($"Unsupported logits element type for scoring: {outputLogits.TensorType.ElementType}");
        var logits = outputLogits.AsSpan<float>();
        if (logits.Length != batchSize * dims[2]) throw LiteRtLmException.Internal("Logits buffer size does not match logits tensor shape.");
        return logits;
    }
}
