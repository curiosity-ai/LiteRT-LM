// Port of runtime/executor/speculative_decoding_mode.h (SpeculativeDecodingMode, SpeculativeDecodingConfig),
// runtime/executor/mtp_gating_policy.{h,cc} (MtpGatingConfig, ValidateMtpGatingConfig, MtpGatingStats, MtpGatingPolicy)
// and runtime/executor/speculative_decoding_controller.{h,cc} (SpeculativeDecodingController).
//
// Port note: absl::Duration becomes TimeSpan; absl::ToDoubleMilliseconds(d) is TimeSpan.TotalMilliseconds (both exact
// to the tick / nanosecond of the measured time). The controller's load_drafter callback throws instead of returning a
// status.
using System.Globalization;
using Litert.Lm.Proto;
using LiteRT.LM.Components;

namespace LiteRT.LM.Executor;

/// <summary>How speculative decoding (MTP) is used during decode.</summary>
public enum SpeculativeDecodingMode
{
    /// <summary>Never speculate.</summary>
    Off = 0,
    /// <summary>Speculate on every decode step (the drafter is loaded on demand).</summary>
    On = 1,
    /// <summary>Speculate only while it is measured to be faster than plain decoding.</summary>
    Adaptive = 2,
}

/// <summary>Speculative decoding (MTP) options. Every field is optional: a field left unset in the session inherits the
/// engine's value, and one left unset in the engine uses the runtime default.</summary>
public sealed record SpeculativeDecodingConfig
{
    /// <summary>How speculative decoding is used. Runtime default: Off.</summary>
    public SpeculativeDecodingMode? Mode { get; init; }

    /// <summary>Lenience factor c in [0, 1] of the acceptance test of drafted tokens; null or 0 is exact.</summary>
    public float? Lenience { get; init; }

    /// <summary>SpeculativeDecodingModeName.</summary>
    public static string ModeName(SpeculativeDecodingMode mode) => mode switch
    {
        SpeculativeDecodingMode.Off => "OFF",
        SpeculativeDecodingMode.On => "ON",
        SpeculativeDecodingMode.Adaptive => "ADAPTIVE",
        _ => "UNKNOWN",
    };

    public override string ToString() =>
        $"SpeculativeDecodingConfig{{mode: {(Mode is { } m ? ModeName(m) : "Not set")}, lenience: " +
        $"{(Lenience is { } l ? l.ToString(CultureInfo.InvariantCulture) : "Not set")}}}";

    /// <summary>ValidateSpeculativeDecodingConfig (engine_settings.cc).</summary>
    public static void Validate(SpeculativeDecodingConfig config)
    {
        if (config.Mode is { } mode && mode is not (SpeculativeDecodingMode.Off or SpeculativeDecodingMode.On or SpeculativeDecodingMode.Adaptive))
            throw LiteRtLmException.InvalidArgument($"Invalid speculative decoding mode: {(int)mode}");
        if (config.Lenience is { } c && !(c >= 0.0f && c <= 1.0f))
            throw LiteRtLmException.InvalidArgument($"Speculative lenience must be in [0, 1], but got: {c.ToString(CultureInfo.InvariantCulture)}");
    }
}

/// <summary>Port of <c>MtpGatingConfig</c>: the configuration of the adaptive gating policy.</summary>
public sealed record MtpGatingConfig
{
    public double EmaHalfLifeSteps { get; init; } = 32;
    public int MinSamples { get; init; } = 16;
    public double Deadband { get; init; } = 0.05;
    public double ProfitMargin { get; init; } = 0.05;
    public int ProbeInterval { get; init; } = 64;
    public int ProbeLength { get; init; } = 4;
    public int MaxProbeInterval { get; init; } = 128;
    public int MaxFlapProbeInterval { get; init; } = 512;
    public int ForcedSwitchPeriod { get; init; }

    public override string ToString() => string.Create(CultureInfo.InvariantCulture,
        $"MtpGatingConfig{{ema_half_life_steps={EmaHalfLifeSteps}, min_samples={MinSamples}, deadband={Deadband}, " +
        $"profit_margin={ProfitMargin}, probe_interval={ProbeInterval}, probe_length={ProbeLength}, " +
        $"max_probe_interval={MaxProbeInterval}, max_flap_probe_interval={MaxFlapProbeInterval}, " +
        $"forced_switch_period={ForcedSwitchPeriod}}}");

    /// <summary>Port of <c>ValidateMtpGatingConfig</c>.</summary>
    public static void Validate(MtpGatingConfig config)
    {
        static string F(double v) => v.ToString(CultureInfo.InvariantCulture);
        if (!(config.EmaHalfLifeSteps > 0))
            throw LiteRtLmException.InvalidArgument($"MtpGatingConfig.ema_half_life_steps must be positive, got {F(config.EmaHalfLifeSteps)}");
        if (!(config.Deadband >= 0))
            throw LiteRtLmException.InvalidArgument($"MtpGatingConfig.deadband must be non-negative, got {F(config.Deadband)}");
        if (!(config.ProfitMargin >= 0 && config.ProfitMargin < 1))
            throw LiteRtLmException.InvalidArgument($"MtpGatingConfig.profit_margin must be in [0, 1), got {F(config.ProfitMargin)}");
        foreach (var (name, value, min) in new[]
                 {
                     ("min_samples", config.MinSamples, 1), ("probe_interval", config.ProbeInterval, 1),
                     ("probe_length", config.ProbeLength, 1), ("max_probe_interval", config.MaxProbeInterval, 1),
                     ("max_flap_probe_interval", config.MaxFlapProbeInterval, 1), ("forced_switch_period", config.ForcedSwitchPeriod, 0),
                 })
        {
            if (value < min) throw LiteRtLmException.InvalidArgument($"MtpGatingConfig.{name} must be at least {min}, got {value}");
        }
    }
}

/// <summary>Port of <c>MtpGatingStats</c>.</summary>
public sealed record MtpGatingStats
{
    public long StepsSpeculated { get; set; }
    public long StepsPlain { get; set; }
    public long Switches { get; set; }
    public long Probes { get; set; }
    public long BootstrapPhases { get; set; }
    public long InvalidObservations { get; set; }
    public long SkippedObservations { get; set; }
    public long EstimateResets { get; set; }
    public long ConversationResets { get; set; }
    public bool Speculating { get; set; } = true;
    public double EmaRoundMs { get; set; }
    public double EmaRoundTokens { get; set; }
    public double EmaPlainMs { get; set; }
}

/// <summary>Port of <c>MtpGatingPolicy</c>: decides, step by step, whether speculative decoding should be used, from the
/// measured cost per emitted token of speculative rounds and plain steps.</summary>
public sealed class MtpGatingPolicy
{
    /// <summary>Outcome of a single decode step passed to <see cref="Observe"/>.</summary>
    public readonly record struct Observation(bool Speculated, int TokensEmitted, TimeSpan Elapsed);

    private enum Phase { Speculating, BootstrapPlain, Disabled, Probing }

    /// <summary>Exponential moving average with a running-mean warm-up.</summary>
    private struct Ema
    {
        public double Value;
        public long Samples;

        public void Update(double sample, double steadyAlpha)
        {
            ++Samples;
            double alpha = Math.Max(steadyAlpha, 1.0 / Samples);
            Value += alpha * (sample - Value);
        }
    }

    private readonly MtpGatingConfig _config;
    private readonly double _alpha;
    private Phase _phase = Phase.Speculating;
    private Ema _roundMs, _roundTokens, _plainMs;
    private bool _skipNextObservation = true;
    private long _phaseSteps;
    private int _currentProbeInterval;
    private int? _intervalBeforeReenable;
    private double _probeMsSum;
    private long _probeTokensSum;
    private int _probeValidSteps;
    private bool _probeIsRetry;
    private long _forcedStep;
    private readonly MtpGatingStats _stats = new();

    /// <summary>AlphaFromHalfLife: 1 - 2^(-1 / h), or 1 (no smoothing) for non-positive or NaN half-lives.</summary>
    private static double AlphaFromHalfLife(double halfLifeSteps) => !(halfLifeSteps > 0) ? 1.0 : 1.0 - double.Exp2(-1.0 / halfLifeSteps);

    public MtpGatingPolicy(MtpGatingConfig? config = null)
    {
        config ??= new MtpGatingConfig();
        var defaults = new MtpGatingConfig();
        _alpha = AlphaFromHalfLife(config.EmaHalfLifeSteps);
        int minSamples = Math.Max(1, config.MinSamples);
        int probeInterval = Math.Max(1, config.ProbeInterval);
        int probeLength = Math.Max(1, config.ProbeLength);
        int maxProbeInterval = Math.Max(probeInterval, config.MaxProbeInterval);
        int maxFlap = Math.Max(maxProbeInterval, config.MaxFlapProbeInterval);
        _config = config with
        {
            MinSamples = minSamples, ProbeInterval = probeInterval, ProbeLength = probeLength, MaxProbeInterval = maxProbeInterval,
            MaxFlapProbeInterval = maxFlap,
            Deadband = config.Deadband >= 0 ? config.Deadband : defaults.Deadband,
            ProfitMargin = config.ProfitMargin >= 0 && config.ProfitMargin < 1 ? config.ProfitMargin : defaults.ProfitMargin,
        };
        _currentProbeInterval = _config.ProbeInterval;
    }

    /// <summary>The sanitized configuration.</summary>
    public MtpGatingConfig Config => _config;

    private double MtpCostPerToken() =>
        _roundMs.Samples == 0 || !(_roundTokens.Value > 0) ? double.PositiveInfinity : _roundMs.Value / _roundTokens.Value;

    private double PlainCostPerToken() => _plainMs.Samples > 0 ? _plainMs.Value : double.PositiveInfinity;

    private bool IsWarm() => _roundTokens.Samples >= _config.MinSamples && _plainMs.Samples >= _config.MinSamples;

    private bool SpeculationUnprofitable() => MtpCostPerToken() > PlainCostPerToken() * (1.0 + _config.Deadband);

    private bool InSpeculatingRegime() =>
        _config.ForcedSwitchPeriod > 0 ? ShouldSpeculate() : _phase is Phase.Speculating or Phase.BootstrapPlain;

    /// <summary>Whether the next step should speculate.</summary>
    public bool ShouldSpeculate()
    {
        if (_config.ForcedSwitchPeriod > 0) return _forcedStep / _config.ForcedSwitchPeriod % 2 == 0;
        return _phase is Phase.Speculating or Phase.Probing;
    }

    private void UpdateEstimates(Observation obs)
    {
        double ms = obs.Elapsed.TotalMilliseconds;
        if (obs.Speculated)
        {
            _roundMs.Update(ms, _alpha);
            _roundTokens.Update(obs.TokensEmitted, _alpha);
        }
        else _plainMs.Update(ms / obs.TokensEmitted, _alpha);
    }

    private void EnterDisabled()
    {
        if (InSpeculatingRegime()) ++_stats.Switches;
        if (_intervalBeforeReenable is { } before && _phase == Phase.Speculating && _phaseSteps < _config.MaxFlapProbeInterval)
            _currentProbeInterval = Math.Min(_config.MaxFlapProbeInterval, 2 * before);
        else _currentProbeInterval = _config.ProbeInterval;
        _intervalBeforeReenable = null;
        _probeIsRetry = false;
        _phase = Phase.Disabled;
        _phaseSteps = 0;
    }

    private void EnterSpeculating(bool byProbe)
    {
        if (!InSpeculatingRegime()) ++_stats.Switches;
        _probeIsRetry = false;
        _intervalBeforeReenable = byProbe ? _currentProbeInterval : null;
        _phase = Phase.Speculating;
        _phaseSteps = 0;
        _currentProbeInterval = _config.ProbeInterval;
    }

    private void AdvancePhase(Observation obs, bool valid)
    {
        ++_phaseSteps;
        switch (_phase)
        {
            case Phase.Speculating:
                if (_stats.BootstrapPhases == 0 && _roundMs.Samples >= _config.MinSamples && _plainMs.Samples < _config.MinSamples)
                {
                    ++_stats.BootstrapPhases;
                    _phase = Phase.BootstrapPlain;
                    _phaseSteps = 0;
                    return;
                }
                if (valid && obs.Speculated && IsWarm() && SpeculationUnprofitable()) EnterDisabled();
                return;
            case Phase.BootstrapPlain:
                if (_plainMs.Samples < _config.MinSamples && _phaseSteps < 4L * _config.MinSamples) return;
                if (IsWarm() && SpeculationUnprofitable()) EnterDisabled();
                else
                {
                    _phase = Phase.Speculating;
                    _phaseSteps = 0;
                }
                return;
            case Phase.Disabled:
                if (_phaseSteps >= _currentProbeInterval)
                {
                    ++_stats.Probes;
                    _phase = Phase.Probing;
                    _phaseSteps = 0;
                    _probeMsSum = 0;
                    _probeTokensSum = 0;
                    _probeValidSteps = 0;
                }
                return;
            case Phase.Probing:
            {
                if (valid && obs.Speculated)
                {
                    _probeMsSum += obs.Elapsed.TotalMilliseconds;
                    _probeTokensSum += obs.TokensEmitted;
                    ++_probeValidSteps;
                }
                if (_phaseSteps < _config.ProbeLength) return;
                _probeIsRetry = false;
                if (_probeTokensSum > 0)
                {
                    double probeMsPerToken = _probeMsSum / _probeTokensSum;
                    double numProbeSteps = _probeValidSteps;
                    _roundMs.Value = _probeMsSum / numProbeSteps;
                    _roundTokens.Value = _probeTokensSum / numProbeSteps;
                    if (probeMsPerToken < PlainCostPerToken() * (1.0 - _config.ProfitMargin))
                    {
                        EnterSpeculating(byProbe: true);
                        return;
                    }
                }
                _currentProbeInterval = Math.Max(_currentProbeInterval, Math.Min(_config.MaxProbeInterval, 2 * _currentProbeInterval));
                _phase = Phase.Disabled;
                _phaseSteps = 0;
                return;
            }
        }
    }

    /// <summary>Records the outcome of a step.</summary>
    public void Observe(Observation obs)
    {
        bool valid = obs.TokensEmitted > 0 && obs.Elapsed > TimeSpan.Zero && obs.Elapsed != TimeSpan.MaxValue;
        if (valid)
        {
            if (obs.Speculated) ++_stats.StepsSpeculated;
            else ++_stats.StepsPlain;
            if (_skipNextObservation)
            {
                ++_stats.SkippedObservations;
                _skipNextObservation = false;
            }
            else UpdateEstimates(obs);
        }
        else ++_stats.InvalidObservations;
        if (_config.ForcedSwitchPeriod > 0)
        {
            bool wasSpeculating = _forcedStep / _config.ForcedSwitchPeriod % 2 == 0;
            ++_forcedStep;
            bool willSpeculate = _forcedStep / _config.ForcedSwitchPeriod % 2 == 0;
            if (wasSpeculating != willSpeculate) ++_stats.Switches;
            return;
        }
        AdvancePhase(obs, valid);
    }

    /// <summary>Signals the start of a new turn.</summary>
    public void OnPrefill()
    {
        _skipNextObservation = true;
        if (_phase != Phase.Probing) return;
        _phase = Phase.Disabled;
        if (_probeIsRetry)
        {
            _probeIsRetry = false;
            _phaseSteps = 0;
        }
        else
        {
            _probeIsRetry = true;
            _phaseSteps = _currentProbeInterval - 1;
        }
    }

    /// <summary>Signals the start of a new conversation (a prefill into an empty KV cache).</summary>
    public void OnNewConversation()
    {
        OnPrefill();
        _roundTokens.Samples = 0;
        ++_stats.ConversationResets;
        if (_config.ForcedSwitchPeriod > 0) return;
        if (_phase != Phase.BootstrapPlain) EnterSpeculating(byProbe: false);
    }

    /// <summary>Signals a sampler or decoding configuration change: drops the speculative estimates.</summary>
    public void ResetEstimates()
    {
        _roundMs = default;
        _roundTokens = default;
        _skipNextObservation = true;
        ++_stats.EstimateResets;
        if (_config.ForcedSwitchPeriod > 0) return;
        if (_phase != Phase.BootstrapPlain) EnterSpeculating(byProbe: false);
    }

    /// <summary>A snapshot of the counters and the current EMA estimates.</summary>
    public MtpGatingStats Stats => _stats with
    {
        Speculating = InSpeculatingRegime(),
        EmaRoundMs = _roundMs.Samples > 0 ? _roundMs.Value : 0,
        EmaRoundTokens = _roundTokens.Samples > 0 ? _roundTokens.Value : 0,
        EmaPlainMs = _plainMs.Samples > 0 ? _plainMs.Value : 0,
    };
}

/// <summary>Port of <c>SpeculativeDecodingController</c>: decides, for every decode step, whether the executor runs a
/// speculative (MTP) round or a plain step, delegating the adaptive mode to an <see cref="MtpGatingPolicy"/>.</summary>
public sealed class SpeculativeDecodingController
{
    /// <summary>Decision for a single decode step.</summary>
    public readonly record struct Decision(bool Speculate = false, bool Adaptive = false);

    private readonly MtpGatingConfig _gatingConfig;
    private readonly SpeculativeDecodingMode _defaultMode;
    private MtpGatingPolicy? _gatingPolicy;
    private SamplerParameters? _gatingSamplerParams;
    private bool _drafterUnavailable;
    private bool _contextSwitched;

    public SpeculativeDecodingController(MtpGatingConfig? gatingConfig = null, SpeculativeDecodingMode defaultMode = SpeculativeDecodingMode.Off)
    {
        _gatingConfig = gatingConfig ?? new MtpGatingConfig();
        _defaultMode = defaultMode;
    }

    /// <summary>The adaptive gating policy, or null if no step has been decided by it yet.</summary>
    public MtpGatingPolicy? GatingPolicy => _gatingPolicy;

    /// <summary>Decides whether the next decode step should speculate. <paramref name="loadDrafter"/> throws if the
    /// drafter can't be loaded: the error is rethrown in On mode, while Adaptive decodes plainly from then on.</summary>
    public Decision Decide(SpeculativeDecodingMode? mode, bool drafterLoaded, Action loadDrafter, SamplerParameters? samplerParams)
    {
        var resolved = mode ?? _defaultMode;
        switch (resolved)
        {
            case SpeculativeDecodingMode.Off:
                return new Decision(Speculate: false);
            case SpeculativeDecodingMode.On:
                if (!drafterLoaded) loadDrafter();
                return new Decision(Speculate: true);
            case SpeculativeDecodingMode.Adaptive:
                return DecideAdaptive(drafterLoaded, loadDrafter, samplerParams);
        }
        throw LiteRtLmException.InvalidArgument($"Unknown speculative decoding mode: {(int)resolved}");
    }

    private Decision DecideAdaptive(bool drafterLoaded, Action loadDrafter, SamplerParameters? samplerParams)
    {
        if (!drafterLoaded)
        {
            if (_drafterUnavailable) return new Decision(Speculate: false);
            try
            {
                loadDrafter();
            }
            catch (LiteRtLmException)
            {
                // Adaptive speculative decoding is unavailable; falling back to plain decoding.
                _drafterUnavailable = true;
                return new Decision(Speculate: false);
            }
        }
        if (_gatingPolicy is null)
        {
            _gatingPolicy = new MtpGatingPolicy(_gatingConfig);
            _gatingSamplerParams = samplerParams;
            _contextSwitched = false;
        }
        else
        {
            if (_contextSwitched)
            {
                _contextSwitched = false;
                _gatingPolicy.OnNewConversation();
            }
            if (!SamplerParamsUtil.SamplerParamsEquivalent(samplerParams, _gatingSamplerParams, ignoreSeed: true))
            {
                _gatingPolicy.ResetEstimates();
                _gatingSamplerParams = samplerParams;
            }
        }
        return new Decision(Speculate: _gatingPolicy.ShouldSpeculate(), Adaptive: true);
    }

    /// <summary>Reports the outcome of a step decided by <paramref name="decision"/>; returns the number of regime
    /// changes the policy decided on this step.</summary>
    public long Observe(Decision decision, int tokensEmitted, TimeSpan elapsed)
    {
        if (!decision.Adaptive || _gatingPolicy is null) return 0;
        long before = _gatingPolicy.Stats.Switches;
        _gatingPolicy.Observe(new MtpGatingPolicy.Observation(decision.Speculate, tokensEmitted, elapsed));
        return _gatingPolicy.Stats.Switches - before;
    }

    /// <summary>Signals a prefill; <paramref name="newConversation"/> for a prefill into an empty KV cache.</summary>
    public void OnPrefill(bool newConversation)
    {
        if (_contextSwitched)
        {
            _contextSwitched = false;
            newConversation = true;
        }
        if (_gatingPolicy is null) return;
        if (newConversation) _gatingPolicy.OnNewConversation();
        else _gatingPolicy.OnPrefill();
    }

    /// <summary>Signals that the executor switched to another context.</summary>
    public void OnContextSwitch() => _contextSwitched = true;
}
