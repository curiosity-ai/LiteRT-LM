// absl::FormatDuration (absl/time/duration.cc), which `operator<<(std::ostream&, absl::Duration)` prints: e.g. "0",
// "250ns", "1.5us", "12.345ms", "2.5s", "1h2m3.5s".
// Port note: the port's durations are TimeSpans (100 ns ticks) rather than absl::Duration's quarter nanoseconds, so
// FDivDuration divides the tick count in double precision.
using System.Globalization;

namespace LiteRT.LM.Internal;

internal static class AbslTime
{
    private readonly record struct DisplayUnit(string Abbr, int Prec, double Pow10);

    private static readonly DisplayUnit DisplayNano = new("ns", 2, 1e2);
    private static readonly DisplayUnit DisplayMicro = new("us", 5, 1e5);
    private static readonly DisplayUnit DisplayMilli = new("ms", 8, 1e8);
    private static readonly DisplayUnit DisplaySec = new("s", 11, 1e11);
    private static readonly DisplayUnit DisplayMin = new("m", -1, 0.0);
    private static readonly DisplayUnit DisplayHour = new("h", -1, 0.0);

    /// <summary><c>absl::FormatDuration</c>.</summary>
    public static string FormatDuration(TimeSpan d)
    {
        var s = new System.Text.StringBuilder();
        long ticks = d.Ticks;
        if (ticks == long.MinValue)
        {
            // Avoid needing to negate kint64min.
            s.Append('-');
            ticks = long.MaxValue;
        }
        else if (ticks < 0)
        {
            s.Append('-');
            ticks = -ticks;
        }
        const long ticksPerMicro = TimeSpan.TicksPerMillisecond / 1000;
        if (ticks < TimeSpan.TicksPerSecond)
        {
            // Special case for durations with a magnitude < 1 second: printed as a fraction of a single unit.
            if (ticks < ticksPerMicro) AppendNumberUnit(s, ticks * 100.0, DisplayNano);
            else if (ticks < TimeSpan.TicksPerMillisecond) AppendNumberUnit(s, ticks / (double)ticksPerMicro, DisplayMicro);
            else AppendNumberUnit(s, ticks / (double)TimeSpan.TicksPerMillisecond, DisplayMilli);
        }
        else
        {
            AppendNumberUnit(s, Math.DivRem(ticks, TimeSpan.TicksPerHour, out ticks), DisplayHour);
            AppendNumberUnit(s, Math.DivRem(ticks, TimeSpan.TicksPerMinute, out ticks), DisplayMin);
            AppendNumberUnit(s, ticks / (double)TimeSpan.TicksPerSecond, DisplaySec);
        }
        string r = s.ToString();
        return r.Length == 0 || r == "-" ? "0" : r;
    }

    private static void AppendNumberUnit(System.Text.StringBuilder s, long n, DisplayUnit unit)
    {
        if (n == 0) return;
        s.Append(n.ToString(CultureInfo.InvariantCulture)).Append(unit.Abbr);
    }

    private static void AppendNumberUnit(System.Text.StringBuilder s, double n, DisplayUnit unit)
    {
        const int bufferSize = 15; // std::numeric_limits<double>::digits10
        int prec = Math.Min(bufferSize, unit.Prec);
        double intPartD = Math.Truncate(n);
        long fracPart = (long)Math.Round((n - intPartD) * unit.Pow10, MidpointRounding.AwayFromZero);
        long intPart = (long)intPartD;
        if (intPart == 0 && fracPart == 0) return;
        s.Append(intPart.ToString(CultureInfo.InvariantCulture));
        if (fracPart != 0)
        {
            s.Append('.');
            s.Append(fracPart.ToString(CultureInfo.InvariantCulture).PadLeft(prec, '0').TrimEnd('0'));
        }
        s.Append(unit.Abbr);
    }
}
