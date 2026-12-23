// Ported from runtime/executor/mtp_gating_policy_test.cc and runtime/executor/speculative_decoding_controller_test.cc.
// Port notes: absl::Duration becomes TimeSpan (absl::InfiniteDuration is TimeSpan.MaxValue); the compile-time checks that
// the policy has no lenience knob hold by construction (MtpGatingConfig / MtpGatingPolicy have no such member).
using LiteRT.LM.Executor;
using Litert.Lm.Proto;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class MtpGatingPolicyTests
{
    private const double PlainMs = 10.0;
    private const double RoundMs = 22.0;

    private static TimeSpan Ms(double ms) => TimeSpan.FromMicroseconds((long)(ms * 1000));

    /// <summary>The synthetic cost model of the upstream test (Gemma 4 2.3B GPU numbers).</summary>
    private sealed class Simulator(MtpGatingPolicy policy, Func<int, double> tau)
    {
        private bool _primed;
        private double _tokenAcc;

        public int Step { get; private set; }
        public int StepsSinceSpecPlain { get; private set; }

        public List<bool> Run(int n)
        {
            var decisions = new List<bool>(n);
            for (int i = 0; i < n; i++)
            {
                bool speculate = policy.ShouldSpeculate();
                decisions.Add(speculate);
                policy.Observe(Observe(speculate));
                ++Step;
            }
            return decisions;
        }

        private MtpGatingPolicy.Observation Observe(bool speculate)
        {
            if (!speculate)
            {
                _primed = false;
                StepsSinceSpecPlain = 0;
                return new(false, 1, Ms(PlainMs));
            }
            ++StepsSinceSpecPlain;
            double t = tau(Step);
            double next = _tokenAcc + t;
            int tokens = (int)Math.Floor(next) - (int)Math.Floor(_tokenAcc);
            _tokenAcc = next;
            double ms = RoundMs;
            if (!_primed)
            {
                tokens += 1;
                ms += PlainMs;
                _primed = true;
            }
            return new(true, tokens, Ms(ms));
        }
    }

    private static List<int> RunLengths(List<bool> decisions, bool value)
    {
        var runs = new List<int>();
        int current = 0;
        foreach (bool d in decisions)
        {
            if (d == value) ++current;
            else if (current > 0)
            {
                runs.Add(current);
                current = 0;
            }
        }
        if (current > 0) runs.Add(current);
        return runs;
    }

    private static readonly MtpGatingConfig Defaults = new();

    [Fact]
    public void ConfigEqualityAndValidation()
    {
        Assert.Equal(new MtpGatingConfig(), new MtpGatingConfig());
        Assert.NotEqual(new MtpGatingConfig(), new MtpGatingConfig { MaxProbeInterval = 256 });
        MtpGatingConfig.Validate(new MtpGatingConfig());
        MtpGatingConfig.Validate(new MtpGatingConfig { Deadband = 0, ProfitMargin = 0 });
        MtpGatingConfig.Validate(new MtpGatingConfig { EmaHalfLifeSteps = double.PositiveInfinity });
        MtpGatingConfig.Validate(new MtpGatingConfig { ProbeInterval = 256, MaxProbeInterval = 1 });
        MtpGatingConfig.Validate(new MtpGatingConfig { ForcedSwitchPeriod = 16 });
        MtpGatingConfig[] invalid =
        [
            new() { EmaHalfLifeSteps = 0 }, new() { EmaHalfLifeSteps = double.NaN }, new() { MinSamples = 0 }, new() { Deadband = -0.1 },
            new() { Deadband = double.NaN }, new() { ProfitMargin = -0.5 }, new() { ProfitMargin = 1.0 }, new() { ProfitMargin = double.NaN },
            new() { ProbeInterval = 0 }, new() { ProbeLength = 0 }, new() { MaxProbeInterval = 0 }, new() { MaxFlapProbeInterval = 0 },
            new() { ForcedSwitchPeriod = -1 },
        ];
        foreach (var config in invalid)
            Assert.Equal(StatusCode.InvalidArgument, Assert.ThrowsAny<LiteRtLmException>(() => MtpGatingConfig.Validate(config)).Code);
        var text = new MtpGatingConfig { ProbeInterval = 7 }.ToString();
        Assert.Contains("probe_interval=7", text);
        Assert.Contains("forced_switch_period=0", text);
    }

    [Fact]
    public void StartsSpeculating()
    {
        var policy = new MtpGatingPolicy();
        Assert.True(policy.ShouldSpeculate());
        Assert.True(policy.Stats.Speculating);
    }

    [Fact]
    public void EmaFollowsHalfLifeDefinition()
    {
        var policy = new MtpGatingPolicy(new MtpGatingConfig { EmaHalfLifeSteps = 1 });
        policy.Observe(new(true, 1, Ms(500)));
        policy.Observe(new(true, 2, Ms(20)));
        policy.Observe(new(true, 4, Ms(10)));
        policy.Observe(new(false, 1, Ms(8)));
        var s = policy.Stats;
        Assert.Equal(15.0, s.EmaRoundMs);
        Assert.Equal(3.0, s.EmaRoundTokens);
        Assert.Equal(8.0, s.EmaPlainMs);
        Assert.Equal((3, 1, 1), (s.StepsSpeculated, s.StepsPlain, s.SkippedObservations));
    }

    [Fact]
    public void WarmUpAveragesSamplesEqually()
    {
        var policy = new MtpGatingPolicy(new MtpGatingConfig { EmaHalfLifeSteps = 1000 });
        policy.Observe(new(false, 1, Ms(10)));
        foreach (int ms in new[] { 100, 20, 20, 20 }) policy.Observe(new(true, 2, Ms(ms)));
        Assert.Equal(40.0, policy.Stats.EmaRoundMs, 1e-9);
        Assert.Equal(2.0, policy.Stats.EmaRoundTokens, 1e-9);
    }

    [Fact]
    public void FirstStepAfterPrefillIsExcludedFromEstimates()
    {
        var policy = new MtpGatingPolicy();
        policy.Observe(new(true, 2, Ms(300)));
        policy.Observe(new(true, 2, Ms(20)));
        Assert.Equal(20.0, policy.Stats.EmaRoundMs);
        policy.OnPrefill();
        policy.Observe(new(true, 2, Ms(300)));
        Assert.Equal(20.0, policy.Stats.EmaRoundMs);
        Assert.Equal((2, 3), (policy.Stats.SkippedObservations, policy.Stats.StepsSpeculated));
    }

    [Fact]
    public void SteadyHighAcceptanceStaysOn()
    {
        var policy = new MtpGatingPolicy(Defaults);
        var decisions = new Simulator(policy, _ => 3.0).Run(4000);
        var s = policy.Stats;
        Assert.True(s.Speculating);
        Assert.Equal((0, 0, 1, Defaults.MinSamples), (s.Switches, s.Probes, s.BootstrapPhases, s.StepsPlain));
        Assert.Equal([Defaults.MinSamples], RunLengths(decisions, false));
    }

    [Fact]
    public void SteadyLowAcceptanceDisablesAndBacksOff()
    {
        var policy = new MtpGatingPolicy(Defaults);
        var sim = new Simulator(policy, _ => 1.87);
        sim.Run(2 * Defaults.MinSamples + (int)Defaults.EmaHalfLifeSteps);
        Assert.False(policy.Stats.Speculating);
        Assert.Equal(1, policy.Stats.Switches);
        var decisions = sim.Run(6000);
        var s = policy.Stats;
        Assert.False(s.Speculating);
        Assert.Equal(1, s.Switches);
        Assert.True(s.Probes >= 4);
        Assert.All(RunLengths(decisions, true), run => Assert.Equal(Defaults.ProbeLength, run));
        var plainRuns = RunLengths(decisions, false);
        Assert.True(plainRuns.Count >= 3);
        Assert.Equal(Defaults.MaxProbeInterval, plainRuns[^2]);
        Assert.True(s.StepsSpeculated * Defaults.MaxProbeInterval < 2 * Defaults.ProbeLength * s.StepsPlain);
    }

    private static MtpGatingStats RunMarginalTrace(MtpGatingPolicy policy, double plainMs, int n)
    {
        for (int i = 0; i < n; i++)
            policy.Observe(policy.ShouldSpeculate() ? new(true, 2, Ms(22)) : new(false, 1, Ms(plainMs)));
        return policy.Stats;
    }

    [Fact]
    public void DeadbandDecidesMarginalSpeculation()
    {
        var within = RunMarginalTrace(new MtpGatingPolicy(), 10.7, 500);
        Assert.True(within.Speculating);
        Assert.Equal(0, within.Switches);
        var beyond = RunMarginalTrace(new MtpGatingPolicy(), 9.0, 500);
        Assert.False(beyond.Speculating);
        Assert.Equal(1, beyond.Switches);
    }

    [Fact]
    public void StepFromLowToHighReenables()
    {
        const int changeStep = 500;
        var policy = new MtpGatingPolicy(Defaults);
        var sim = new Simulator(policy, step => step < changeStep ? 1.87 : 3.0);
        sim.Run(changeStep);
        Assert.False(policy.Stats.Speculating);
        int bound = Defaults.MaxProbeInterval + 2 * Defaults.ProbeLength;
        int reenabledAfter = -1;
        for (int i = 0; i < bound; i++)
        {
            sim.Run(1);
            if (policy.Stats.Speculating)
            {
                reenabledAfter = i + 1;
                break;
            }
        }
        Assert.InRange(reenabledAfter, 1, bound);
        long switches = policy.Stats.Switches;
        sim.Run(2000);
        Assert.True(policy.Stats.Speculating);
        Assert.Equal(switches, policy.Stats.Switches);
    }

    [Fact]
    public void OscillatingTracesHaveFewSwitches()
    {
        const int steps = 20000;
        var sawtooth = new MtpGatingPolicy();
        new Simulator(sawtooth, step =>
        {
            double phase = step % 400 / 400.0;
            double tri = phase < 0.5 ? 2 * phase : 2 * (1 - phase);
            return 1.9 + 0.8 * tri;
        }).Run(steps);
        Assert.True(sawtooth.Stats.Switches * 100 <= steps);
        var alternating = new MtpGatingPolicy();
        new Simulator(alternating, step => step / 37 % 2 != 0 ? 1.0 : 4.0).Run(steps);
        Assert.True(alternating.Stats.Switches * 100 <= steps);
    }

    [Fact]
    public void AdversarialProbeFriendlyTracesHaveBoundedSwitches()
    {
        const int steps = 20000;
        var policy = new MtpGatingPolicy();
        Simulator? sim = null;
        sim = new Simulator(policy, _ => sim!.StepsSinceSpecPlain <= 8 ? 4.0 : 1.0);
        sim.Run(steps);
        Assert.True(policy.Stats.Switches >= 2);
        Assert.True(policy.Stats.Switches * 100 <= steps);

        var turns = new MtpGatingPolicy();
        Simulator? sim2 = null;
        sim2 = new Simulator(turns, _ => sim2!.StepsSinceSpecPlain <= 8 ? 4.0 : 1.0);
        for (int i = 0; i < steps / 50; i++)
        {
            turns.OnPrefill();
            sim2.Run(50);
        }
        Assert.True(turns.Stats.Switches * 100 <= steps);
    }

    [Fact]
    public void OnPrefillKeepsEstimates()
    {
        var policy = new MtpGatingPolicy();
        var sim = new Simulator(policy, _ => 1.87);
        sim.Run(200);
        Assert.False(policy.Stats.Speculating);
        var before = policy.Stats;
        policy.OnPrefill();
        var after = policy.Stats;
        Assert.Equal((before.EmaRoundMs, before.EmaRoundTokens, before.EmaPlainMs), (after.EmaRoundMs, after.EmaRoundTokens, after.EmaPlainMs));
        Assert.False(after.Speculating);
        int plainSteps = 0;
        while (!policy.ShouldSpeculate())
        {
            sim.Run(1);
            ++plainSteps;
            Assert.True(plainSteps <= policy.Config.MaxProbeInterval);
        }
    }

    [Fact]
    public void OnPrefillKeepsProbeBackOff()
    {
        var policy = new MtpGatingPolicy(Defaults);
        var sim = new Simulator(policy, _ => 1.87);
        sim.Run(4000);
        Assert.False(policy.Stats.Speculating);
        const int turnSteps = 32;
        var decisions = new List<bool>();
        for (int turn = 0; turn < 8 * Defaults.MaxProbeInterval / turnSteps; turn++)
        {
            policy.OnPrefill();
            decisions.AddRange(sim.Run(turnSteps));
        }
        var plainRuns = RunLengths(decisions, false);
        Assert.True(plainRuns.Count >= 4);
        for (int i = 1; i + 1 < plainRuns.Count; i++)
            Assert.Contains(plainRuns[i], new[] { 1, Defaults.MaxProbeInterval, Defaults.MaxProbeInterval + 1 });
        Assert.True(RunLengths(decisions, true).Count(r => r == Defaults.ProbeLength) >= 4);
    }

    [Fact]
    public void ProbesAreNotStarvedWhenTurnLengthDividesInterval()
    {
        var config = new MtpGatingConfig { ProbeInterval = 64, ProbeLength = 8, MaxProbeInterval = 64 };
        var policy = new MtpGatingPolicy(config);
        var sim = new Simulator(policy, _ => 1.87);
        sim.Run(500);
        Assert.False(policy.Stats.Speculating);
        while (!policy.ShouldSpeculate()) sim.Run(1);
        sim.Run(config.ProbeLength - 2);
        var decisions = new List<bool>();
        for (int turn = 0; turn < 40; turn++)
        {
            policy.OnPrefill();
            decisions.AddRange(sim.Run(32));
        }
        Assert.True(RunLengths(decisions, true).Count(r => r == config.ProbeLength) >= 10);
    }

    [Fact]
    public void ShortTurnsStillGetProbed()
    {
        var policy = new MtpGatingPolicy();
        var sim = new Simulator(policy, _ => 1.87);
        sim.Run(200);
        Assert.False(policy.Stats.Speculating);
        long probesBefore = policy.Stats.Probes;
        int turnSteps = policy.Config.ProbeInterval / 2;
        int numTurns = 2 * policy.Config.MaxProbeInterval / turnSteps;
        for (int turn = 0; turn < numTurns; turn++)
        {
            policy.OnPrefill();
            sim.Run(turnSteps);
        }
        Assert.True(policy.Stats.Probes > probesBefore);
    }

    [Fact]
    public void OnPrefillRetriesInterruptedProbeOnce()
    {
        var policy = new MtpGatingPolicy(Defaults);
        var sim = new Simulator(policy, _ => 1.87);
        sim.Run(200);
        while (!policy.ShouldSpeculate()) sim.Run(1);
        sim.Run(1);
        long probes = policy.Stats.Probes;
        policy.OnPrefill();
        Assert.False(policy.ShouldSpeculate());
        sim.Run(1);
        Assert.True(policy.ShouldSpeculate());
        Assert.Equal(probes + 1, policy.Stats.Probes);
        sim.Run(1);
        policy.OnPrefill();
        var decisions = sim.Run(Defaults.MaxProbeInterval);
        Assert.False(decisions[0]);
        Assert.False(decisions[1]);
    }

    [Fact]
    public void ResetEstimatesRequiresWarmUpAgain()
    {
        var policy = new MtpGatingPolicy(Defaults);
        var sim = new Simulator(policy, _ => 1.5);
        sim.Run(200);
        Assert.False(policy.Stats.Speculating);
        policy.ResetEstimates();
        Assert.Equal((0.0, 0.0), (policy.Stats.EmaRoundMs, policy.Stats.EmaRoundTokens));
        Assert.True(policy.Stats.EmaPlainMs > 0);
        Assert.True(policy.Stats.Speculating);
        var decisions = sim.Run(3 * Defaults.MinSamples);
        Assert.Equal(Defaults.MinSamples + 1, RunLengths(decisions, true)[0]);
        Assert.False(policy.Stats.Speculating);
        Assert.Equal((1, 1), (policy.Stats.BootstrapPhases, policy.Stats.EstimateResets));
    }

    [Fact]
    public void OnNewConversationKeepsCostsAndDropsYield()
    {
        var policy = new MtpGatingPolicy();
        new Simulator(policy, _ => 1.5).Run(200);
        Assert.False(policy.Stats.Speculating);
        var before = policy.Stats;
        policy.OnNewConversation();
        var after = policy.Stats;
        Assert.Equal((before.EmaRoundMs, before.EmaPlainMs), (after.EmaRoundMs, after.EmaPlainMs));
        Assert.Equal(0.0, after.EmaRoundTokens);
        Assert.True(after.Speculating);
        Assert.True(policy.ShouldSpeculate());
        Assert.Equal((1, 0), (after.ConversationResets, after.EstimateResets));
    }

    [Fact]
    public void NewConversationIsNotJudgedByThePreviousOne()
    {
        var policy = new MtpGatingPolicy(Defaults);
        double tau = 1.5;
        var sim = new Simulator(policy, _ => tau);
        sim.Run(200);
        Assert.False(policy.Stats.Speculating);
        long plainBefore = policy.Stats.StepsPlain;
        policy.OnNewConversation();
        tau = 3.5;
        var decisions = sim.Run(500);
        Assert.Empty(RunLengths(decisions, false));
        Assert.True(policy.Stats.Speculating);
        Assert.Equal((plainBefore, 1), (policy.Stats.StepsPlain, policy.Stats.BootstrapPhases));
    }

    [Fact]
    public void NewLowAcceptanceConversationDisablesAfterWarmUp()
    {
        var policy = new MtpGatingPolicy(Defaults);
        var sim = new Simulator(policy, _ => 1.5);
        sim.Run(200);
        Assert.False(policy.Stats.Speculating);
        policy.OnNewConversation();
        var decisions = sim.Run(3 * Defaults.MinSamples);
        Assert.Equal(Defaults.MinSamples + 1, RunLengths(decisions, true)[0]);
        Assert.False(policy.Stats.Speculating);
        Assert.Equal(1, policy.Stats.BootstrapPhases);
    }

    [Fact]
    public void OnNewConversationKeepsPendingBootstrap()
    {
        var policy = new MtpGatingPolicy(Defaults);
        var sim = new Simulator(policy, _ => 3.0);
        sim.Run(Defaults.MinSamples + 2);
        Assert.False(policy.ShouldSpeculate());
        Assert.Equal(1, policy.Stats.BootstrapPhases);
        policy.OnNewConversation();
        Assert.False(policy.ShouldSpeculate());
        sim.Run(4 * Defaults.MinSamples);
        Assert.True(policy.Stats.Speculating);
        Assert.Equal(1, policy.Stats.BootstrapPhases);
    }

    [Fact]
    public void ForcedSwitchPeriod()
    {
        var policy = new MtpGatingPolicy(new MtpGatingConfig { ForcedSwitchPeriod = 4 });
        var decisions = new Simulator(policy, _ => 3.0).Run(16);
        Assert.Equal([true, true, true, true, false, false, false, false, true, true, true, true, false, false, false, false], decisions);
        Assert.Equal(4, policy.Stats.Switches);
        var ignoring = new MtpGatingPolicy(new MtpGatingConfig { ForcedSwitchPeriod = 3 });
        var runs = RunLengths(new Simulator(ignoring, _ => 0.0).Run(600), true);
        Assert.Equal(100, runs.Count);
        Assert.All(runs, r => Assert.Equal(3, r));
    }

    [Fact]
    public void InvalidObservationsAreIgnored()
    {
        var policy = new MtpGatingPolicy();
        policy.Observe(new(true, 0, Ms(22)));
        policy.Observe(new(true, -3, Ms(22)));
        policy.Observe(new(false, 1, TimeSpan.Zero));
        policy.Observe(new(false, 1, Ms(-1)));
        policy.Observe(new(false, 1, TimeSpan.MaxValue));
        var s = policy.Stats;
        Assert.Equal((5, 0, 0, 0.0, 0.0), (s.InvalidObservations, s.StepsSpeculated, s.StepsPlain, s.EmaRoundMs, s.EmaPlainMs));
        Assert.True(policy.ShouldSpeculate());
    }

    [Fact]
    public void AllInvalidObservationsDoNotStallBootstrap()
    {
        var policy = new MtpGatingPolicy(Defaults);
        for (int i = 0; i < Defaults.MinSamples + 1; i++) policy.Observe(new(true, 3, Ms(22)));
        Assert.False(policy.ShouldSpeculate());
        for (int i = 0; i < 10 * Defaults.MinSamples; i++) policy.Observe(new(false, 0, Ms(10)));
        Assert.True(policy.ShouldSpeculate());
    }

    [Fact]
    public void DegenerateAndNegativeConfigsAreSanitized()
    {
        var policy = new MtpGatingPolicy(new MtpGatingConfig
        {
            EmaHalfLifeSteps = 0, MinSamples = 0, Deadband = double.NaN, ProfitMargin = 2.0, ProbeInterval = 0, ProbeLength = 0, MaxProbeInterval = 0,
        });
        Assert.Equal((Defaults.Deadband, Defaults.ProfitMargin), (policy.Config.Deadband, policy.Config.ProfitMargin));
        new Simulator(policy, step => step % 2 != 0 ? 1.0 : 3.0).Run(1000);
        Assert.Equal(0, policy.Stats.InvalidObservations);
        var negative = new MtpGatingPolicy(new MtpGatingConfig { Deadband = -0.1, ProfitMargin = -0.1 });
        Assert.Equal((Defaults.Deadband, Defaults.ProfitMargin), (negative.Config.Deadband, negative.Config.ProfitMargin));
    }

    [Fact]
    public void ProbeEstimateIgnoresInvalidObservations()
    {
        var policy = new MtpGatingPolicy(Defaults);
        var sim = new Simulator(policy, _ => 1.87);
        sim.Run(200);
        Assert.False(policy.Stats.Speculating);
        while (!policy.ShouldSpeculate()) sim.Run(1);
        policy.Observe(new(true, 3, Ms(30)));
        for (int i = 1; i < Defaults.ProbeLength; i++) policy.Observe(new(true, 0, Ms(30)));
        Assert.False(policy.ShouldSpeculate());
        Assert.Equal(30.0, policy.Stats.EmaRoundMs);
        Assert.Equal(3.0, policy.Stats.EmaRoundTokens);
    }
}

public sealed class SpeculativeDecodingControllerTests
{
    private static TimeSpan Ms(double ms) => TimeSpan.FromMilliseconds(ms);

    private sealed class FakeDrafter(LiteRtLmException? loadError = null, bool loaded = false)
    {
        public bool Loaded { get; private set; } = loaded;
        public int LoadCalls { get; private set; }

        public void Load()
        {
            ++LoadCalls;
            if (loadError is not null) throw loadError;
            Loaded = true;
        }
    }

    private static SpeculativeDecodingController.Decision Decide(SpeculativeDecodingController controller, SpeculativeDecodingMode? mode,
        FakeDrafter drafter, SamplerParameters? samplerParams = null) =>
        controller.Decide(mode, drafter.Loaded, drafter.Load, samplerParams);

    private static SamplerParameters TopP(int k) => new() { Type = SamplerParameters.Types.Type.TopP, K = k, P = 0.95f, Temperature = 1.0f };

    private static long RunUnprofitableAdaptiveSteps(SpeculativeDecodingController controller, FakeDrafter drafter, int numSteps,
        SamplerParameters? samplerParams = null)
    {
        long reported = 0;
        for (int i = 0; i < numSteps; i++)
        {
            var decision = Decide(controller, SpeculativeDecodingMode.Adaptive, drafter, samplerParams);
            Assert.True(decision.Adaptive);
            reported += controller.Observe(decision, 1, decision.Speculate ? Ms(50) : Ms(10));
        }
        return reported;
    }

    [Fact]
    public void UnsetModeUsesTheDefaultMode()
    {
        var off = new SpeculativeDecodingController();
        var drafter = new FakeDrafter();
        Assert.Equal(new SpeculativeDecodingController.Decision(false, false), Decide(off, null, drafter));
        Assert.Equal(0, drafter.LoadCalls);
        var on = new SpeculativeDecodingController(new MtpGatingConfig(), SpeculativeDecodingMode.On);
        var loaded = new FakeDrafter(loaded: true);
        Assert.Equal(new SpeculativeDecodingController.Decision(true, false), Decide(on, null, loaded));
        Assert.Equal(0, loaded.LoadCalls);
    }

    [Fact]
    public void UnsetModeIgnoresDrafterLoadedForAnotherSession()
    {
        var controller = new SpeculativeDecodingController(new MtpGatingConfig(), SpeculativeDecodingMode.Off);
        var drafter = new FakeDrafter();
        Assert.True(Decide(controller, SpeculativeDecodingMode.On, drafter).Speculate);
        Assert.True(drafter.Loaded);
        Assert.Equal(new SpeculativeDecodingController.Decision(false, false), Decide(controller, null, drafter));
        Assert.Equal(1, drafter.LoadCalls);
    }

    [Fact]
    public void UnsetModeGatesWithAdaptiveDefault()
    {
        var controller = new SpeculativeDecodingController(new MtpGatingConfig(), SpeculativeDecodingMode.Adaptive);
        var drafter = new FakeDrafter(loaded: true);
        long reported = 0;
        for (int i = 0; i < 40; i++)
        {
            var decision = Decide(controller, null, drafter);
            Assert.True(decision.Adaptive);
            reported += controller.Observe(decision, 1, decision.Speculate ? Ms(50) : Ms(10));
        }
        Assert.Equal(1, reported);
        Assert.False(controller.GatingPolicy!.Stats.Speculating);
        Assert.Equal(0, drafter.LoadCalls);
    }

    [Fact]
    public void OffAndOnLoadTheDrafterAsNeeded()
    {
        var controller = new SpeculativeDecodingController();
        var drafter = new FakeDrafter();
        Assert.Equal(new SpeculativeDecodingController.Decision(false, false), Decide(controller, SpeculativeDecodingMode.Off, drafter));
        Assert.Equal(0, drafter.LoadCalls);
        for (int i = 0; i < 2; i++) Assert.Equal(new SpeculativeDecodingController.Decision(true, false), Decide(controller, SpeculativeDecodingMode.On, drafter));
        Assert.Equal(1, drafter.LoadCalls);
        Assert.Null(controller.GatingPolicy);
    }

    [Fact]
    public void OnFailsIfDrafterFailsToLoad()
    {
        var controller = new SpeculativeDecodingController();
        var drafter = new FakeDrafter(LiteRtLmException.Internal("no drafter"));
        for (int i = 0; i < 2; i++)
            Assert.Equal(StatusCode.Internal, Assert.ThrowsAny<LiteRtLmException>(() => Decide(controller, SpeculativeDecodingMode.On, drafter)).Code);
        Assert.Equal(2, drafter.LoadCalls);
    }

    [Fact]
    public void AdaptiveWithoutDrafterDecodesPlainlyWithoutRetrying()
    {
        var controller = new SpeculativeDecodingController();
        var drafter = new FakeDrafter(LiteRtLmException.Internal("no drafter"));
        for (int i = 0; i < 3; i++)
            Assert.Equal(new SpeculativeDecodingController.Decision(false, false), Decide(controller, SpeculativeDecodingMode.Adaptive, drafter));
        Assert.Equal(1, drafter.LoadCalls);
        Assert.Null(controller.GatingPolicy);
    }

    [Fact]
    public void AdaptiveCreatesPolicyWithConfig()
    {
        var controller = new SpeculativeDecodingController(new MtpGatingConfig { ProbeInterval = 7 });
        var drafter = new FakeDrafter();
        Assert.Equal(new SpeculativeDecodingController.Decision(true, true), Decide(controller, SpeculativeDecodingMode.Adaptive, drafter));
        Assert.Equal(1, drafter.LoadCalls);
        Assert.Equal(7, controller.GatingPolicy!.Config.ProbeInterval);
    }

    [Fact]
    public void ObserveReturnsPolicySwitchesAndIgnoresNonAdaptiveDecisions()
    {
        var controller = new SpeculativeDecodingController(new MtpGatingConfig { ForcedSwitchPeriod = 2 });
        var drafter = new FakeDrafter();
        var speculated = new List<bool>();
        var switches = new List<long>();
        for (int i = 0; i < 6; i++)
        {
            var decision = Decide(controller, SpeculativeDecodingMode.Adaptive, drafter);
            speculated.Add(decision.Speculate);
            switches.Add(controller.Observe(decision, 1, Ms(10)));
        }
        Assert.Equal([true, true, false, false, true, true], speculated);
        Assert.Equal([0L, 1, 0, 1, 0, 1], switches);

        var other = new SpeculativeDecodingController();
        Decide(other, SpeculativeDecodingMode.Adaptive, drafter);
        Assert.Equal(0, other.Observe(new SpeculativeDecodingController.Decision(true, false), 3, Ms(20)));
        Assert.Equal((0, 0), (other.GatingPolicy!.Stats.StepsSpeculated, other.GatingPolicy.Stats.StepsPlain));
    }

    [Fact]
    public void ForcedReEnablesAreNotReported()
    {
        var controller = new SpeculativeDecodingController();
        var drafter = new FakeDrafter();
        Assert.Equal(1, RunUnprofitableAdaptiveSteps(controller, drafter, 40));
        Assert.False(controller.GatingPolicy!.Stats.Speculating);
        Assert.Equal(1, controller.GatingPolicy.Stats.Switches);
        controller.OnPrefill(newConversation: true);
        Assert.Equal(2, controller.GatingPolicy.Stats.Switches);
        var decision = Decide(controller, SpeculativeDecodingMode.Adaptive, drafter);
        Assert.True(decision.Speculate);
        Assert.Equal(0, controller.Observe(decision, 1, Ms(50)));

        var sampler = new SpeculativeDecodingController();
        Assert.Equal(1, RunUnprofitableAdaptiveSteps(sampler, drafter, 40));
        decision = Decide(sampler, SpeculativeDecodingMode.Adaptive, drafter, TopP(40));
        Assert.Equal(1, sampler.GatingPolicy!.Stats.EstimateResets);
        Assert.True(decision.Speculate);
        Assert.Equal(0, sampler.Observe(decision, 1, Ms(50)));
    }

    [Fact]
    public void ResetsEstimatesOnlyOnSamplerChange()
    {
        var controller = new SpeculativeDecodingController();
        var drafter = new FakeDrafter();
        void D(SamplerParameters? p) => Decide(controller, SpeculativeDecodingMode.Adaptive, drafter, p);
        D(null);
        D(new SamplerParameters());
        Assert.Equal(0, controller.GatingPolicy!.Stats.EstimateResets);
        D(TopP(40));
        Assert.Equal(1, controller.GatingPolicy.Stats.EstimateResets);
        D(TopP(40));
        Assert.Equal(1, controller.GatingPolicy.Stats.EstimateResets);
        D(TopP(1));
        Assert.Equal(2, controller.GatingPolicy.Stats.EstimateResets);
        var seeded = TopP(1);
        foreach (int seed in new[] { 1, 2, 1 })
        {
            seeded.Seed = seed;
            D(seeded);
        }
        Assert.Equal(2, controller.GatingPolicy.Stats.EstimateResets);
    }

    [Fact]
    public void NewSessionSeedKeepsRoundCostEstimate()
    {
        var controller = new SpeculativeDecodingController();
        var drafter = new FakeDrafter();
        var p = TopP(40);
        p.Seed = 1;
        Assert.Equal(1, RunUnprofitableAdaptiveSteps(controller, drafter, 40, p));
        double roundMs = controller.GatingPolicy!.Stats.EmaRoundMs;
        Assert.True(roundMs > 0);
        controller.OnPrefill(newConversation: true);
        p.Seed = 2;
        Decide(controller, SpeculativeDecodingMode.Adaptive, drafter, p);
        var s = controller.GatingPolicy.Stats;
        Assert.Equal((0, 1, roundMs), (s.EstimateResets, s.ConversationResets, s.EmaRoundMs));
    }

    [Fact]
    public void OnPrefillNotifiesPolicy()
    {
        var controller = new SpeculativeDecodingController();
        controller.OnPrefill(newConversation: true);
        Assert.Null(controller.GatingPolicy);
        var drafter = new FakeDrafter();
        var decision = Decide(controller, SpeculativeDecodingMode.Adaptive, drafter);
        controller.Observe(decision, 3, Ms(20));
        controller.Observe(decision, 3, Ms(20));
        Assert.Equal(1, controller.GatingPolicy!.Stats.SkippedObservations);
        controller.OnPrefill(newConversation: false);
        controller.Observe(decision, 3, Ms(20));
        Assert.Equal((2, 0), (controller.GatingPolicy.Stats.SkippedObservations, controller.GatingPolicy.Stats.ConversationResets));
        controller.OnPrefill(newConversation: true);
        Assert.Equal(1, controller.GatingPolicy.Stats.ConversationResets);
    }

    [Fact]
    public void ContextSwitchStartsNewConversation()
    {
        var controller = new SpeculativeDecodingController();
        var drafter = new FakeDrafter();
        Assert.Equal(1, RunUnprofitableAdaptiveSteps(controller, drafter, 40));
        double roundMs = controller.GatingPolicy!.Stats.EmaRoundMs;
        controller.OnPrefill(newConversation: false);
        Assert.False(Decide(controller, SpeculativeDecodingMode.Adaptive, drafter).Speculate);
        controller.OnContextSwitch();
        controller.OnPrefill(newConversation: false);
        Assert.True(Decide(controller, SpeculativeDecodingMode.Adaptive, drafter).Speculate);
        var s = controller.GatingPolicy.Stats;
        Assert.Equal((1, 0, roundMs), (s.ConversationResets, s.EstimateResets, s.EmaRoundMs));
    }

    [Fact]
    public void ContextSwitchWithoutPrefillStartsNewConversation()
    {
        var controller = new SpeculativeDecodingController();
        var drafter = new FakeDrafter();
        Assert.Equal(1, RunUnprofitableAdaptiveSteps(controller, drafter, 40));
        controller.OnContextSwitch();
        Decide(controller, SpeculativeDecodingMode.Off, drafter);
        Assert.Equal(0, controller.GatingPolicy!.Stats.ConversationResets);
        Assert.True(Decide(controller, SpeculativeDecodingMode.Adaptive, drafter).Speculate);
        Assert.Equal(1, controller.GatingPolicy.Stats.ConversationResets);
    }

    [Fact]
    public void ContextSwitchIsCountedOnce()
    {
        var controller = new SpeculativeDecodingController();
        var drafter = new FakeDrafter();
        controller.OnContextSwitch();
        Decide(controller, SpeculativeDecodingMode.Adaptive, drafter);
        controller.OnPrefill(newConversation: false);
        Assert.Equal(0, controller.GatingPolicy!.Stats.ConversationResets);
        controller.OnContextSwitch();
        controller.OnContextSwitch();
        controller.OnPrefill(newConversation: true);
        Decide(controller, SpeculativeDecodingMode.Adaptive, drafter);
        Assert.Equal(1, controller.GatingPolicy.Stats.ConversationResets);
    }
}
