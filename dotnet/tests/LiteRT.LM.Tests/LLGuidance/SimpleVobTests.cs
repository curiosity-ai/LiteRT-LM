// Port of toktrie-1.9.1/tests/test_svob.rs.

using LiteRT.LM.LLGuidance.TokTrie;
using Xunit;

namespace LiteRT.LM.Tests.LLGuidance;

public class SimpleVobTests
{
    private static string BoolsToBinString(bool[] bits) => new(bits.Select(b => b ? '1' : '0').ToArray());

    private static string Range(int size, int lo, int hiInclusive)
    {
        var bits = new bool[size];
        for (var i = lo; i <= hiInclusive; i++) bits[i] = true;
        return BoolsToBinString(bits);
    }

    [Fact]
    public void TestAllowRangeEmpty()
    {
        var v = SimpleVob.Alloc(32);
        v.AllowRange(10, 9); // no effect
        Assert.Equal(0, v.NumSet());
        Assert.Equal("00000000000000000000000000000000", v.ToBinString());
    }

    [Fact]
    public void TestAllowRangeSingleBit()
    {
        var v = SimpleVob.Alloc(32);
        v.AllowRange(5, 5);
        Assert.Equal(Range(32, 5, 5), v.ToBinString());
    }

    [Fact]
    public void TestAllowRangeExactWordBoundary()
    {
        var v = SimpleVob.Alloc(64);
        v.AllowRange(28, 35);
        Assert.Equal(Range(64, 28, 35), v.ToBinString());
    }

    [Fact]
    public void TestAllowRangeMultipleWords()
    {
        var v = SimpleVob.Alloc(96);
        v.AllowRange(10, 84);
        Assert.Equal(Range(96, 10, 84), v.ToBinString());
    }

    [Fact]
    public void TestAllowRangeStartAndEndMidword()
    {
        var v = SimpleVob.Alloc(96);
        v.AllowRange(5, 59);
        Assert.Equal(Range(96, 5, 59), v.ToBinString());
    }

    [Fact]
    public void TestAllowRangeEndAtWordBoundary()
    {
        var v = SimpleVob.Alloc(64);
        v.AllowRange(5, 31);
        Assert.Equal(Range(64, 5, 31), v.ToBinString());
    }

    [Fact]
    public void TestAllowRangeEntireCapacity()
    {
        var v = SimpleVob.Alloc(64);
        v.AllowRange(0, 63);
        Assert.Equal(new string('1', 64), v.ToBinString());
    }

    [Fact]
    public void TestAllowRangePartialOutOfBounds()
    {
        var v = SimpleVob.Alloc(32);
        Assert.ThrowsAny<Exception>(() => v.AllowRange(0, 32));
    }

    [Fact]
    public void TestAllowRangeUpperEdge()
    {
        var v = SimpleVob.Alloc(32);
        v.AllowRange(31, 31);
        Assert.Equal(Range(32, 31, 31), v.ToBinString());
    }

    [Fact]
    public void TestNew()
    {
        var v = new SimpleVob();
        Assert.Equal(0, v.Len);
        Assert.Equal(0, v.AsSlice().Length);
        Assert.True(v.IsZero());
    }

    [Fact]
    public void TestFromSlice()
    {
        bool[] bits = [true, false, true, true, false];
        var v = SimpleVob.FromSlice(bits);
        Assert.Equal(bits.Length, v.Len);
        for (var i = 0; i < bits.Length; i++) Assert.Equal(bits[i], v.Get(i));
    }

    [Fact]
    public void TestAlloc()
    {
        var v = SimpleVob.Alloc(50);
        Assert.Equal(50, v.Len);
        Assert.True(v.AsSlice().Length * 32 >= 50);
        Assert.True(v.IsZero());
    }

    [Fact]
    public void TestAllocOnes()
    {
        var v = SimpleVob.AllocOnes(45);
        Assert.Equal(45, v.Len);
        Assert.Equal(45, v.NumSet());
        for (var i = 0; i < 45; i++) Assert.True(v.Get(i));
    }

    [Fact]
    public void TestAllocWithCapacity()
    {
        var v = SimpleVob.AllocWithCapacity(10, 32);
        Assert.Equal(10, v.Len);
        Assert.Equal(0, v.NumSet());
    }

    [Fact]
    public void TestLenAndNumSet()
    {
        var v = SimpleVob.FromSlice([true, true, false, true]);
        Assert.Equal(4, v.Len);
        Assert.Equal(3, v.NumSet());
    }

    [Fact]
    public void TestToBinString() => Assert.Equal("101", SimpleVob.FromSlice([true, false, true]).ToBinString());

    [Fact]
    public void TestNegated()
    {
        bool[] bits = [true, false, true, false];
        var v = SimpleVob.FromSlice(bits);
        var n = v.Negated();
        for (var i = 0; i < bits.Length; i++) Assert.Equal(v.Get(i), !n.Get(i));
    }

    [Fact]
    public void TestIterSetEntries()
    {
        var v = SimpleVob.FromSlice([false, true, false, true, true, false]);
        var pos = new List<int>();
        v.IterSetEntries(pos.Add);
        Assert.Equal([1, 3, 4], pos);
    }

    [Fact]
    public void TestIterUnsetEntries()
    {
        var v = SimpleVob.FromSlice([true, false, true, false, false, true]);
        var pos = new List<int>();
        v.IterUnsetEntries(pos.Add);
        Assert.Equal([1, 3, 4], pos);
    }

    [Fact]
    public void TestIterEntries()
    {
        var v = SimpleVob.FromSlice([true, false, true]);
        var pairs = new List<(bool, int)>();
        v.IterEntries((val, idx) => pairs.Add((val, idx)));
        Assert.Equal([(true, 0), (false, 1), (true, 2)], pairs);
    }

    [Fact]
    public void TestWriteTo()
    {
        var v = SimpleVob.Alloc(64);
        v.AllowRange(0, 31);
        var buf = new byte[8];
        v.WriteTo(buf);
        Assert.Equal(0xffffffffu, BitConverter.ToUInt32(buf, 0));
        Assert.Equal(0u, BitConverter.ToUInt32(buf, 4));
    }

    [Fact]
    public void TestAllowTokenDisallowToken()
    {
        var v = SimpleVob.Alloc(16);
        v.AllowToken(3);
        Assert.True(v.IsAllowed(3));
        v.DisallowToken(3);
        Assert.False(v.IsAllowed(3));
    }

    [Fact]
    public void TestSet()
    {
        var v = SimpleVob.Alloc(8);
        v.Set(2, true);
        v.Set(5, true);
        Assert.True(v.Get(2));
        Assert.True(v.Get(5));
    }

    [Fact]
    public void TestResize()
    {
        var v = SimpleVob.Alloc(32);
        v.AllowRange(0, 7);
        Assert.Equal(8, v.NumSet());
        v.Resize(64);
        Assert.Equal(64, v.Len);
        for (var i = 0; i < 8; i++) Assert.True(v.Get(i));
        for (var i = 8; i < 64; i++) Assert.False(v.Get(i));
    }

    [Fact]
    public void TestGetAndIsAllowed()
    {
        var v = SimpleVob.FromSlice([false, true, true, false]);
        Assert.True(v.Get(1));
        Assert.True(v.IsAllowed(2));
        Assert.False(v.IsAllowed(0));
    }

    [Fact]
    public void TestSetAll()
    {
        var v = SimpleVob.Alloc(10);
        v.SetAll(true);
        Assert.Equal(10, v.NumSet());
        v.SetAll(false);
        Assert.True(v.IsZero());
    }

    [Fact]
    public void TestApplyTo()
    {
        var v = SimpleVob.Alloc(10);
        v.AllowRange(3, 4);
        var logits = Enumerable.Repeat(1.0f, 10).ToArray();
        v.ApplyTo(logits);
        for (var i = 0; i < 10; i++) Assert.Equal(i is 3 or 4 ? 0.0f : 1.0f, logits[i]);
    }

    [Fact]
    public void TestIter()
    {
        var v = SimpleVob.FromSlice([false, true, true, false, true]);
        var collected = new List<uint>();
        foreach (var x in v.Iter()) collected.Add(x);
        Assert.Equal([1u, 2u, 4u], collected);
    }

    [Fact]
    public void TestSetFrom()
    {
        bool[] bits = [true, false, true];
        var src = SimpleVob.FromSlice(bits);
        var dst = SimpleVob.Alloc(bits.Length);
        dst.SetFrom(src);
        for (var i = 0; i < bits.Length; i++) Assert.Equal(bits[i], dst.Get(i));
    }

    [Fact]
    public void TestOr()
    {
        var v1 = SimpleVob.FromSlice([true, false, false, true]);
        v1.Or(SimpleVob.FromSlice([false, true, false, true]));
        Assert.True(v1.Get(0));
        Assert.True(v1.Get(1));
        Assert.False(v1.Get(2));
        Assert.True(v1.Get(3));
    }

    [Fact]
    public void TestTrimTrailingZeros()
    {
        var v = SimpleVob.Alloc(64);
        v.AllowRange(0, 4);
        v.TrimTrailingZeros();
        Assert.Equal(1, v.AsSlice().Length);
        Assert.Equal(32, v.Len);
        Assert.Equal(5, v.NumSet());
    }

    [Fact]
    public void TestOrMinus()
    {
        var self = SimpleVob.FromSlice([false, false, false, false]);
        self.OrMinus(SimpleVob.FromSlice([true, true, false, true]), SimpleVob.FromSlice([false, true, false, false]));
        Assert.True(self.Get(0));
        Assert.False(self.Get(1));
        Assert.False(self.Get(2));
        Assert.True(self.Get(3));
    }

    [Fact]
    public void TestAnd()
    {
        var v1 = SimpleVob.FromSlice([true, true, false, true]);
        v1.And(SimpleVob.FromSlice([true, false, true, true]));
        Assert.True(v1.Get(0));
        Assert.False(v1.Get(1));
        Assert.False(v1.Get(2));
        Assert.True(v1.Get(3));
    }

    [Fact]
    public void TestIsZero() => Assert.True(SimpleVob.Alloc(10).IsZero());

    [Fact]
    public void TestAndIsZero() =>
        Assert.True(SimpleVob.FromSlice([false, true, false]).AndIsZero(SimpleVob.FromSlice([true, false, false])));

    [Fact]
    public void TestSub()
    {
        var v1 = SimpleVob.FromSlice([true, true, true]);
        v1.Sub(SimpleVob.FromSlice([false, true, false]));
        Assert.True(v1.Get(0));
        Assert.False(v1.Get(1));
        Assert.True(v1.Get(2));
    }

    [Fact]
    public void TestFirstBitSetHereAndIn() =>
        Assert.Equal(1, SimpleVob.FromSlice([false, true, false, true]).FirstBitSetHereAndIn(
            SimpleVob.FromSlice([true, true, true, false])));

    [Fact]
    public void TestFirstBitSet() => Assert.Equal(2, SimpleVob.FromSlice([false, false, true, false]).FirstBitSet());

    [Fact]
    public void TestIntoVec()
    {
        var data = SimpleVob.FromSlice([true, false, true, false]).ToWords();
        Assert.Single(data);
        Assert.Equal(0b101u, data[0]);
    }
}
