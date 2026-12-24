// Port of runtime/util/streamed_weights_uploader.{h,cc}: uploads the external weights of one model from the DataStream
// of its TFLiteWeights section while the model is compiled.
// Port note: upstream uploads only on the Web (LiteRT's WebWeightUploader, into WebGPU buffers); off the Web, which is
// the build the port follows, SetOnOptions does nothing and the uploader only holds the stream. Disposing the uploader
// drops the stream (upstream's destructor releases the last reference), which discards a SubStream's section.
namespace LiteRT.LM.Util;

/// <summary>Port of <c>StreamedWeightsUploader</c>.</summary>
public sealed class StreamedWeightsUploader : IDisposable
{
    private DataStream? _stream;

    /// <summary>An uploader that reads the weights from <paramref name="stream"/> (in increasing order of offset,
    /// discarding them once read).</summary>
    public StreamedWeightsUploader(DataStream stream) => _stream = stream;

    /// <summary>Port of <c>SetOnOptions</c>: sets this uploader as the uploader of the external weights of the model
    /// compiled with <paramref name="options"/>. Does nothing off the Web.</summary>
    public void SetOnOptions(LiteRT.Options options)
    {
    }

    /// <summary>Port of <c>~StreamedWeightsUploader</c>: drops the stream, which discards whatever was not uploaded.</summary>
    public void Dispose()
    {
        (_stream as IDisposable)?.Dispose();
        _stream = null;
    }
}
