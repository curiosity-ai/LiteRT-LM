// Port of runtime/util/data_stream.{h,cc}: a source of model bytes read by offset (e.g. streamed over the network),
// and the SubStream view of a region of it.
// Port notes: a read fills a Span<byte> (upstream's void* buffer, size); errors are exceptions. The SubStream releases
// its region (Discard on the parent) when disposed, where upstream's destructor does.
namespace LiteRT.LM.Util;

/// <summary>Port of <c>DataStream</c>.</summary>
public abstract class DataStream
{
    /// <summary>Port of <c>locked_regions_</c>: the (offset, size) regions given to substreams.</summary>
    protected readonly List<(ulong Offset, ulong Size)> LockedRegions = [];

    /// <summary>Reads <paramref name="buffer"/>.Length bytes from <paramref name="offset"/>; the data may be discarded.</summary>
    public abstract void ReadAndDiscard(Span<byte> buffer, ulong offset);

    /// <summary>Reads <paramref name="buffer"/>.Length bytes from <paramref name="offset"/>, preserving the data.</summary>
    public abstract void ReadAndPreserve(Span<byte> buffer, ulong offset);

    /// <summary>Discards [offset, offset + size) (a hint; discarding twice must be supported).</summary>
    public abstract void Discard(ulong offset, ulong size);

    /// <summary>Port of <c>OpenSubStream</c>: a view of [offset, offset + size), which must not overlap another one.</summary>
    public virtual DataStream OpenSubStream(ulong offset, ulong size)
    {
        foreach (var (o, s) in LockedRegions)
        {
            if (offset < o + s && o < offset + size)
                throw new LiteRtLmException(StatusCode.AlreadyExists,
                    $"Failed to open substream: requested region [{offset}, {offset + size}) overlaps with an existing locked region [{o}, {o + s})");
        }
        LockedRegions.Add((offset, size));
        return new SubStream(this, offset, size);
    }
}

/// <summary>Port of <c>SubStream</c>.</summary>
public sealed class SubStream(DataStream parent, ulong offset, ulong size) : DataStream, IDisposable
{
    private DataStream? _parent = parent;

    private void CheckBounds(ulong o, ulong s)
    {
        if (s > size || o > size - s)
            throw LiteRtLmException.OutOfRange($"Exceeded bounds of substream. offset: {o}, size: {s}, Max size: {size}");
    }

    private DataStream Parent => _parent ?? throw LiteRtLmException.FailedPrecondition("Parent stream is null");

    public override void ReadAndDiscard(Span<byte> buffer, ulong o)
    {
        CheckBounds(o, (ulong)buffer.Length);
        Parent.ReadAndDiscard(buffer, offset + o);
    }

    public override void ReadAndPreserve(Span<byte> buffer, ulong o)
    {
        CheckBounds(o, (ulong)buffer.Length);
        Parent.ReadAndPreserve(buffer, offset + o);
    }

    public override void Discard(ulong o, ulong s)
    {
        CheckBounds(o, s);
        Parent.Discard(offset + o, s);
    }

    public override DataStream OpenSubStream(ulong o, ulong s)
    {
        CheckBounds(o, s);
        return base.OpenSubStream(o, s);
    }

    /// <summary>Port of <c>~SubStream</c>: discards the region in the parent (errors are ignored).</summary>
    public void Dispose()
    {
        if (_parent is null) return;
        try
        {
            _parent.Discard(offset, size);
        }
        catch (LiteRtLmException)
        {
        }
        _parent = null;
    }
}
