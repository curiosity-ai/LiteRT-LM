// Port of the parts of miniaudio 0.11.22 (https://github.com/mackron/miniaudio, the version pinned in WORKSPACE) that
// AudioPreprocessorMiniAudio uses to decode WAV: the embedded dr_wav (ma_dr_wav_init_memory, ma_dr_wav__read_chunk_header,
// ma_dr_wav_read_pcm_frames_f32 and its sample conversions) and the ma_wav decoding backend (ma_wav_init_memory,
// ma_wav_read_pcm_frames with the f32 format the decoder asks for).
//
// Port note: only the RIFF, RIFX and RF64 containers are ported; Wave64 and AIFF/AIFC files (which dr_wav also reads)
// are rejected as an invalid file, so the decoder moves on to the next backend. MS-ADPCM and IMA-ADPCM payloads are not
// ported: reading them yields no frames (dr_wav decodes them). Metadata chunks are skipped like dr_wav does when it is
// not asked for metadata (miniaudio's decoder never asks).
using System.Buffers.Binary;

namespace LiteRT.LM.Components.Preprocessor;

/// <summary>ma_result codes used by the ported miniaudio code.</summary>
internal enum MaResult
{
    Success = 0,
    Error = -1,
    InvalidArgs = -2,
    InvalidOperation = -3,
    InvalidFile = -10,
    AtEnd = -17,
    CrcMismatch = -100,
    NoBackend = -203,
}

/// <summary>A decoding backend data source (ma_data_source with the f32 output format).</summary>
internal interface IMaDataSource
{
    int Channels { get; }
    int SampleRate { get; }
    /// <summary>ma_data_source_get_length_in_pcm_frames.</summary>
    MaResult GetLengthInPcmFrames(out ulong length);
    /// <summary>ma_data_source_read_pcm_frames into interleaved f32 frames.</summary>
    MaResult ReadPcmFrames(Span<float> framesOut, ulong frameCount, out ulong framesRead);
}

/// <summary>The memory stream behind ma_dr_wav_init_memory (ma_dr_wav__on_read_memory / ma_dr_wav__on_seek_memory).</summary>
internal sealed class DrWavMemoryStream(byte[] data)
{
    public readonly byte[] Data = data;
    public long Position;

    public int Read(Span<byte> buffer)
    {
        long remaining = Data.Length - Position;
        int n = (int)Math.Min(buffer.Length, remaining);
        if (n > 0) Data.AsSpan((int)Position, n).CopyTo(buffer);
        Position += n;
        return n;
    }

    public bool SeekCurrent(long offset)
    {
        if (offset > 0) { if (Position + offset > Data.Length) return false; }
        else if (Position < -offset) return false;
        Position += offset;
        return true;
    }

    public bool SeekStart(long offset)
    {
        if ((uint)offset <= (ulong)Data.Length) { Position = offset; return true; }
        return false;
    }
}

/// <summary>ma_dr_wav (reading only) + the ma_wav backend.</summary>
internal sealed class DrWav : IMaDataSource
{
    private const ushort WaveFormatPcm = 0x1;
    private const ushort WaveFormatAdpcm = 0x2;
    private const ushort WaveFormatIeeeFloat = 0x3;
    private const ushort WaveFormatAlaw = 0x6;
    private const ushort WaveFormatMulaw = 0x7;
    private const ushort WaveFormatDviAdpcm = 0x11;
    private const ushort WaveFormatExtensible = 0xFFFE;
    private const uint MaxSampleRate = 384000;
    private const uint MaxChannels = 256;
    private const uint MaxBitsPerSample = 64;

    private enum Container { Riff, Rifx, Rf64 }

    private readonly DrWavMemoryStream _stream;
    private Container _container;
    private ushort _channels;
    private uint _sampleRate;
    private ushort _bitsPerSample;
    private ushort _blockAlign;
    private ushort _translatedFormatTag;
    private ulong _totalPcmFrameCount;
    private ulong _bytesRemaining;
    private ulong _readCursorInPcmFrames;

    private DrWav(byte[] data) => _stream = new DrWavMemoryStream(data);

    public int Channels => _channels;
    public int SampleRate => (int)_sampleRate;

    /// <summary>ma_wav_init_memory: null when the bytes are not a (supported) WAV file (MA_INVALID_FILE).</summary>
    public static DrWav? InitMemory(byte[] data)
    {
        var wav = new DrWav(data);
        return wav.Init() ? wav : null;
    }

    private bool IsBigEndian => _container == Container.Rifx;

    private ushort U16(ReadOnlySpan<byte> b) => IsBigEndian ? BinaryPrimitives.ReadUInt16BigEndian(b) : BinaryPrimitives.ReadUInt16LittleEndian(b);
    private uint U32(ReadOnlySpan<byte> b) => IsBigEndian ? BinaryPrimitives.ReadUInt32BigEndian(b) : BinaryPrimitives.ReadUInt32LittleEndian(b);

    private static bool FourCc(ReadOnlySpan<byte> b, string s) => b[0] == s[0] && b[1] == s[1] && b[2] == s[2] && b[3] == s[3];

    /// <summary>ma_dr_wav__read_chunk_header for the RIFF-style containers.</summary>
    private MaResult ReadChunkHeader(Span<byte> fourcc, out ulong sizeInBytes, out uint paddingSize, ref ulong cursor)
    {
        sizeInBytes = 0;
        paddingSize = 0;
        if (_stream.Read(fourcc) != 4) return MaResult.AtEnd;
        Span<byte> size = stackalloc byte[4];
        if (_stream.Read(size) != 4) return MaResult.InvalidFile;
        sizeInBytes = U32(size);
        paddingSize = (uint)(sizeInBytes % 2); // ma_dr_wav__chunk_padding_size_riff
        cursor += 8;
        return MaResult.Success;
    }

    private bool SeekForward(ulong offset)
    {
        ulong remaining = offset;
        while (remaining > 0)
        {
            int step = remaining > 0x7FFFFFFF ? 0x7FFFFFFF : (int)remaining;
            if (!_stream.SeekCurrent(step)) return false;
            remaining -= (ulong)step;
        }
        return true;
    }

    private bool SeekFromStart(ulong offset)
    {
        if (offset <= 0x7FFFFFFF) return _stream.SeekStart((long)offset);
        // Port note: dr_wav seeks > 2 GiB in steps; memory inputs are smaller than that.
        return _stream.SeekStart((long)Math.Min(offset, (ulong)_stream.Data.Length));
    }

    /// <summary>ma_dr_wav_init__internal (flags = 0, no chunk callback).</summary>
    private bool Init()
    {
        ulong cursor = 0;
        Span<byte> riff = stackalloc byte[4];
        if (_stream.Read(riff) != 4) return false;
        cursor += 4;
        if (FourCc(riff, "RIFF")) _container = Container.Riff;
        else if (FourCc(riff, "RIFX")) _container = Container.Rifx;
        else if (FourCc(riff, "RF64")) _container = Container.Rf64;
        else return false; // Port note: "riff" (Wave64) and "FORM" (AIFF) are not ported.

        Span<byte> chunkSizeBytes = stackalloc byte[4];
        if (_stream.Read(chunkSizeBytes) != 4) return false;
        cursor += 4;
        if (_container == Container.Rf64 && BinaryPrimitives.ReadUInt32LittleEndian(chunkSizeBytes) != 0xFFFFFFFF) return false;
        Span<byte> wave = stackalloc byte[4];
        if (_stream.Read(wave) != 4) return false;
        cursor += 4;
        if (!FourCc(wave, "WAVE")) return false;

        ulong dataChunkSize = 0;
        ulong sampleCountFromFactChunk = 0;
        Span<byte> fourcc = stackalloc byte[4];
        if (_container == Container.Rf64)
        {
            if (ReadChunkHeader(fourcc, out ulong ds64Size, out uint ds64Padding, ref cursor) != MaResult.Success) return false;
            if (!FourCc(fourcc, "ds64")) return false;
            ulong bytesRemainingInChunk = ds64Size + ds64Padding;
            if (!SeekForward(8)) return false;
            bytesRemainingInChunk -= 8;
            cursor += 8;
            Span<byte> sizeBytes = stackalloc byte[8];
            if (_stream.Read(sizeBytes) != 8) return false;
            cursor += 8;
            bytesRemainingInChunk -= 8;
            dataChunkSize = BinaryPrimitives.ReadUInt64LittleEndian(sizeBytes);
            if (_stream.Read(sizeBytes) != 8) return false;
            cursor += 8;
            bytesRemainingInChunk -= 8;
            sampleCountFromFactChunk = BinaryPrimitives.ReadUInt64LittleEndian(sizeBytes);
            if (!SeekForward(bytesRemainingInChunk)) return false;
            cursor += bytesRemainingInChunk;
        }

        bool foundFmt = false, foundData = false;
        ushort formatTag = 0, channels = 0, blockAlign = 0, bitsPerSample = 0;
        uint sampleRate = 0;
        ushort extendedSize;
        Span<byte> subFormat = stackalloc byte[16];
        ulong dataChunkDataPos = 0;
        Span<byte> fmtData = stackalloc byte[16];
        Span<byte> cbSize = stackalloc byte[2];
        Span<byte> fmtext = stackalloc byte[22];
        Span<byte> sampleCount = stackalloc byte[4];
        for (;;)
        {
            if (ReadChunkHeader(fourcc, out ulong chunkSize, out uint paddingSize, ref cursor) != MaResult.Success) break;
            ulong headerSize = chunkSize;

            if (FourCc(fourcc, "fmt "))
            {
                foundFmt = true;
                if (_stream.Read(fmtData) != 16) return false;
                cursor += 16;
                formatTag = U16(fmtData);
                channels = U16(fmtData[2..]);
                sampleRate = U32(fmtData[4..]);
                blockAlign = U16(fmtData[12..]);
                bitsPerSample = U16(fmtData[14..]);
                subFormat.Clear();
                if (headerSize > 16)
                {
                    if (_stream.Read(cbSize) != 2) return false;
                    cursor += 2;
                    int bytesReadSoFar = 18;
                    extendedSize = U16(cbSize);
                    if (extendedSize > 0)
                    {
                        if (formatTag == WaveFormatExtensible)
                        {
                            if (extendedSize != 22) return false;
                            if (_stream.Read(fmtext) != 22) return false;
                            // ma_dr_wav_bytes_to_guid: a plain copy of the 16 sub-format bytes.
                            fmtext.Slice(6, 16).CopyTo(subFormat);
                        }
                        else if (!_stream.SeekCurrent(extendedSize))
                        {
                            return false;
                        }
                        cursor += extendedSize;
                        bytesReadSoFar += extendedSize;
                    }
                    if (!_stream.SeekCurrent((int)(headerSize - (ulong)bytesReadSoFar))) return false;
                    cursor += headerSize - (ulong)bytesReadSoFar;
                }
                if (paddingSize > 0)
                {
                    if (!SeekForward(paddingSize)) break;
                    cursor += paddingSize;
                }
                continue;
            }

            if (FourCc(fourcc, "data"))
            {
                foundData = true;
                dataChunkDataPos = cursor;
                if (_container != Container.Rf64) dataChunkSize = chunkSize;
                break; // Not processing metadata.
            }

            if (FourCc(fourcc, "fact"))
            {
                if (_container is Container.Riff or Container.Rifx)
                {
                    int n = _stream.Read(sampleCount);
                    cursor += (ulong)n;
                    if (n != 4) return false;
                    chunkSize -= 4;
                    // dr_wav compares the not yet known translated format tag (0) with ADPCM here, so the fact chunk's
                    // sample count is never used for RIFF files.
                    sampleCountFromFactChunk = 0;
                }
                chunkSize += paddingSize;
                if (!SeekForward(chunkSize)) break;
                cursor += chunkSize;
                continue;
            }

            chunkSize += paddingSize;
            if (!SeekForward(chunkSize)) break;
            cursor += chunkSize;
        }

        if (!foundFmt || !foundData) return false;
        if (sampleRate == 0 || sampleRate > MaxSampleRate || channels == 0 || channels > MaxChannels || bitsPerSample == 0 ||
            bitsPerSample > MaxBitsPerSample || blockAlign == 0)
            return false;

        ushort translatedFormatTag = formatTag;
        if (translatedFormatTag == WaveFormatExtensible) translatedFormatTag = U16(subFormat);

        if (!SeekFromStart(dataChunkDataPos)) return false;

        if (dataChunkSize == 0xFFFFFFFF && _container is Container.Riff or Container.Rifx)
        {
            dataChunkSize = 0;
            Span<byte> temp = stackalloc byte[4096];
            for (;;)
            {
                int bytesRead = _stream.Read(temp);
                dataChunkSize += (ulong)bytesRead;
                if (bytesRead < temp.Length) break;
            }
        }
        if (!SeekFromStart(dataChunkDataPos)) return false;

        _sampleRate = sampleRate;
        _channels = channels;
        _bitsPerSample = bitsPerSample;
        _blockAlign = blockAlign;
        _bytesRemaining = dataChunkSize;
        _translatedFormatTag = translatedFormatTag;

        if (sampleCountFromFactChunk != 0)
        {
            _totalPcmFrameCount = sampleCountFromFactChunk;
        }
        else
        {
            uint bytesPerFrame = BytesPerPcmFrame();
            if (bytesPerFrame == 0) return false;
            _totalPcmFrameCount = dataChunkSize / bytesPerFrame;
            if (_translatedFormatTag == WaveFormatAdpcm)
            {
                ulong blockCount = dataChunkSize / blockAlign;
                if (blockCount * blockAlign < dataChunkSize) blockCount += 1;
                ulong totalBlockHeaderSizeInBytes = blockCount * (6u * channels);
                _totalPcmFrameCount = (dataChunkSize - totalBlockHeaderSizeInBytes) * 2 / channels;
            }
            if (_translatedFormatTag == WaveFormatDviAdpcm)
            {
                ulong blockCount = dataChunkSize / blockAlign;
                if (blockCount * blockAlign < dataChunkSize) blockCount += 1;
                ulong totalBlockHeaderSizeInBytes = blockCount * (4u * channels);
                _totalPcmFrameCount = (dataChunkSize - totalBlockHeaderSizeInBytes) * 2 / channels;
                _totalPcmFrameCount += blockCount;
            }
        }
        if ((_translatedFormatTag == WaveFormatAdpcm || _translatedFormatTag == WaveFormatDviAdpcm) && _channels > 2) return false;
        if (BytesPerPcmFrame() == 0) return false;
        return true;
    }

    /// <summary>ma_dr_wav_get_bytes_per_pcm_frame.</summary>
    private uint BytesPerPcmFrame()
    {
        uint bytesPerFrame = (_bitsPerSample & 0x7) == 0 ? (uint)(_bitsPerSample * _channels) >> 3 : _blockAlign;
        if ((_translatedFormatTag == WaveFormatAlaw || _translatedFormatTag == WaveFormatMulaw) && bytesPerFrame != _channels) return 0;
        return bytesPerFrame;
    }

    private static bool IsCompressedFormatTag(ushort formatTag) => formatTag == WaveFormatAdpcm || formatTag == WaveFormatDviAdpcm;

    /// <summary>ma_dr_wav_read_raw.</summary>
    private int ReadRaw(Span<byte> bufferOut)
    {
        int bytesToRead = bufferOut.Length;
        if ((ulong)bytesToRead > _bytesRemaining) bytesToRead = (int)_bytesRemaining;
        if (bytesToRead == 0) return 0;
        uint bytesPerFrame = BytesPerPcmFrame();
        if (bytesPerFrame == 0) return 0;
        int bytesRead = _stream.Read(bufferOut[..bytesToRead]);
        _readCursorInPcmFrames += (ulong)bytesRead / bytesPerFrame;
        _bytesRemaining -= (ulong)bytesRead;
        return bytesRead;
    }

    /// <summary>ma_dr_wav_read_pcm_frames (raw frames in host = little-endian order).</summary>
    private ulong ReadPcmFramesRaw(ulong framesToRead, Span<byte> bufferOut)
    {
        if (framesToRead == 0) return 0;
        if (IsCompressedFormatTag(_translatedFormatTag)) return 0;
        ulong framesRemainingInFile = _totalPcmFrameCount - _readCursorInPcmFrames;
        if (framesToRead > framesRemainingInFile) framesToRead = framesRemainingInFile;
        uint bytesPerFrame = BytesPerPcmFrame();
        if (bytesPerFrame == 0) return 0;
        ulong bytesToRead = framesToRead * bytesPerFrame;
        if (bytesToRead == 0) return 0;
        ulong framesRead = (ulong)ReadRaw(bufferOut[..(int)bytesToRead]) / bytesPerFrame;
        if (IsBigEndian)
        {
            // ma_dr_wav__bswap_samples.
            int bytesPerSample = (int)(bytesPerFrame / _channels);
            int samples = (int)framesRead * _channels;
            for (int s = 0; s < samples; s++) bufferOut.Slice(s * bytesPerSample, bytesPerSample).Reverse();
        }
        return framesRead;
    }

    /// <summary>ma_dr_wav_read_pcm_frames_f32.</summary>
    private ulong ReadPcmFramesF32(ulong framesToRead, Span<float> bufferOut)
    {
        if (framesToRead == 0) return 0;
        return _translatedFormatTag switch
        {
            WaveFormatPcm => ReadF32Converted(framesToRead, bufferOut, PcmToF32),
            WaveFormatIeeeFloat => ReadF32Converted(framesToRead, bufferOut, IeeeToF32),
            WaveFormatAlaw => ReadF32Converted(framesToRead, bufferOut, (o, i, n, _) => { for (int k = 0; k < n; k++) o[k] = (short)AlawTable[i[k]] / 32768.0f; }),
            WaveFormatMulaw => ReadF32Converted(framesToRead, bufferOut, (o, i, n, _) => { for (int k = 0; k < n; k++) o[k] = (short)MulawTable[i[k]] / 32768.0f; }),
            // Port note: ma_dr_wav_read_pcm_frames_f32__msadpcm_ima is not ported (see the file header).
            _ => 0,
        };
    }

    private delegate void SampleConverter(Span<float> output, ReadOnlySpan<byte> input, int sampleCount, int bytesPerSample);

    /// <summary>ma_dr_wav_read_pcm_frames_f32__pcm / __ieee / __alaw / __mulaw: raw reads through a 4096-byte buffer.</summary>
    private ulong ReadF32Converted(ulong framesToRead, Span<float> bufferOut, SampleConverter convert)
    {
        if (_translatedFormatTag == WaveFormatIeeeFloat && _bitsPerSample == 32)
        {
            // ma_dr_wav_read_pcm_frames_f32__ieee: 32-bit float is read directly.
            ulong n = Math.Min(framesToRead, (ulong)(bufferOut.Length / _channels));
            return ReadPcmFramesRaw(n, System.Runtime.InteropServices.MemoryMarshal.AsBytes(bufferOut[..((int)n * _channels)]));
        }
        uint bytesPerFrame = BytesPerPcmFrame();
        if (bytesPerFrame == 0) return 0;
        uint bytesPerSample = bytesPerFrame / _channels;
        if (bytesPerSample == 0 || bytesPerFrame % _channels != 0) return 0;
        Span<byte> sampleData = stackalloc byte[4096];
        ulong totalFramesRead = 0;
        int outPos = 0;
        while (framesToRead > 0)
        {
            ulong framesToReadThisIteration = Math.Min(framesToRead, (ulong)(sampleData.Length / bytesPerFrame));
            ulong framesRead = ReadPcmFramesRaw(framesToReadThisIteration, sampleData);
            if (framesRead == 0) break;
            int samplesRead = (int)framesRead * _channels;
            convert(bufferOut[outPos..], sampleData, samplesRead, (int)bytesPerSample);
            outPos += samplesRead;
            framesToRead -= framesRead;
            totalFramesRead += framesRead;
        }
        return totalFramesRead;
    }

    /// <summary>ma_dr_wav__pcm_to_f32.</summary>
    private static void PcmToF32(Span<float> output, ReadOnlySpan<byte> input, int sampleCount, int bytesPerSample)
    {
        switch (bytesPerSample)
        {
            case 1: // ma_dr_wav_u8_to_f32
                for (int i = 0; i < sampleCount; ++i)
                {
                    float x = input[i];
                    x = x * 0.00784313725490196078f;
                    x = x - 1;
                    output[i] = x;
                }
                return;
            case 2: // ma_dr_wav_s16_to_f32
                for (int i = 0; i < sampleCount; ++i) output[i] = BinaryPrimitives.ReadInt16LittleEndian(input[(2 * i)..]) * 0.000030517578125f;
                return;
            case 3: // ma_dr_wav_s24_to_f32
                for (int i = 0; i < sampleCount; ++i)
                {
                    uint a = (uint)input[i * 3 + 0] << 8;
                    uint b = (uint)input[i * 3 + 1] << 16;
                    uint c = (uint)input[i * 3 + 2] << 24;
                    double x = (int)(a | b | c) >> 8;
                    output[i] = (float)(x * 0.00000011920928955078125);
                }
                return;
            case 4: // ma_dr_wav_s32_to_f32
                for (int i = 0; i < sampleCount; ++i) output[i] = (float)(BinaryPrimitives.ReadInt32LittleEndian(input[(4 * i)..]) / 2147483648.0);
                return;
        }
        if (bytesPerSample > 8)
        {
            output[..sampleCount].Clear();
            return;
        }
        int pos = 0;
        for (int i = 0; i < sampleCount; ++i)
        {
            ulong sample = 0;
            int shift = (8 - bytesPerSample) * 8;
            int j;
            for (j = 0; j < bytesPerSample; j += 1)
            {
                sample |= (ulong)input[pos + j] << shift;
                shift += 8;
            }
            pos += j;
            output[i] = (float)((long)sample / 9223372036854775807.0);
        }
    }

    /// <summary>ma_dr_wav__ieee_to_f32.</summary>
    private static void IeeeToF32(Span<float> output, ReadOnlySpan<byte> input, int sampleCount, int bytesPerSample)
    {
        if (bytesPerSample == 4)
            for (int i = 0; i < sampleCount; ++i) output[i] = BinaryPrimitives.ReadSingleLittleEndian(input[(4 * i)..]);
        else if (bytesPerSample == 8)
            for (int i = 0; i < sampleCount; ++i) output[i] = (float)BinaryPrimitives.ReadDoubleLittleEndian(input[(8 * i)..]);
        else
            output[..sampleCount].Clear();
    }

    /// <summary>ma_wav_get_length_in_pcm_frames.</summary>
    public MaResult GetLengthInPcmFrames(out ulong length)
    {
        length = _totalPcmFrameCount;
        return MaResult.Success;
    }

    /// <summary>ma_wav_read_pcm_frames with the f32 format.</summary>
    public MaResult ReadPcmFrames(Span<float> framesOut, ulong frameCount, out ulong framesRead)
    {
        framesRead = 0;
        if (frameCount == 0) return MaResult.InvalidArgs;
        framesRead = ReadPcmFramesF32(frameCount, framesOut);
        return framesRead == 0 ? MaResult.AtEnd : MaResult.Success;
    }

    private static readonly ushort[] AlawTable =
    [
        0xEA80, 0xEB80, 0xE880, 0xE980, 0xEE80, 0xEF80, 0xEC80, 0xED80, 0xE280, 0xE380, 0xE080, 0xE180, 0xE680, 0xE780, 0xE480, 0xE580,
        0xF540, 0xF5C0, 0xF440, 0xF4C0, 0xF740, 0xF7C0, 0xF640, 0xF6C0, 0xF140, 0xF1C0, 0xF040, 0xF0C0, 0xF340, 0xF3C0, 0xF240, 0xF2C0,
        0xAA00, 0xAE00, 0xA200, 0xA600, 0xBA00, 0xBE00, 0xB200, 0xB600, 0x8A00, 0x8E00, 0x8200, 0x8600, 0x9A00, 0x9E00, 0x9200, 0x9600,
        0xD500, 0xD700, 0xD100, 0xD300, 0xDD00, 0xDF00, 0xD900, 0xDB00, 0xC500, 0xC700, 0xC100, 0xC300, 0xCD00, 0xCF00, 0xC900, 0xCB00,
        0xFEA8, 0xFEB8, 0xFE88, 0xFE98, 0xFEE8, 0xFEF8, 0xFEC8, 0xFED8, 0xFE28, 0xFE38, 0xFE08, 0xFE18, 0xFE68, 0xFE78, 0xFE48, 0xFE58,
        0xFFA8, 0xFFB8, 0xFF88, 0xFF98, 0xFFE8, 0xFFF8, 0xFFC8, 0xFFD8, 0xFF28, 0xFF38, 0xFF08, 0xFF18, 0xFF68, 0xFF78, 0xFF48, 0xFF58,
        0xFAA0, 0xFAE0, 0xFA20, 0xFA60, 0xFBA0, 0xFBE0, 0xFB20, 0xFB60, 0xF8A0, 0xF8E0, 0xF820, 0xF860, 0xF9A0, 0xF9E0, 0xF920, 0xF960,
        0xFD50, 0xFD70, 0xFD10, 0xFD30, 0xFDD0, 0xFDF0, 0xFD90, 0xFDB0, 0xFC50, 0xFC70, 0xFC10, 0xFC30, 0xFCD0, 0xFCF0, 0xFC90, 0xFCB0,
        0x1580, 0x1480, 0x1780, 0x1680, 0x1180, 0x1080, 0x1380, 0x1280, 0x1D80, 0x1C80, 0x1F80, 0x1E80, 0x1980, 0x1880, 0x1B80, 0x1A80,
        0x0AC0, 0x0A40, 0x0BC0, 0x0B40, 0x08C0, 0x0840, 0x09C0, 0x0940, 0x0EC0, 0x0E40, 0x0FC0, 0x0F40, 0x0CC0, 0x0C40, 0x0DC0, 0x0D40,
        0x5600, 0x5200, 0x5E00, 0x5A00, 0x4600, 0x4200, 0x4E00, 0x4A00, 0x7600, 0x7200, 0x7E00, 0x7A00, 0x6600, 0x6200, 0x6E00, 0x6A00,
        0x2B00, 0x2900, 0x2F00, 0x2D00, 0x2300, 0x2100, 0x2700, 0x2500, 0x3B00, 0x3900, 0x3F00, 0x3D00, 0x3300, 0x3100, 0x3700, 0x3500,
        0x0158, 0x0148, 0x0178, 0x0168, 0x0118, 0x0108, 0x0138, 0x0128, 0x01D8, 0x01C8, 0x01F8, 0x01E8, 0x0198, 0x0188, 0x01B8, 0x01A8,
        0x0058, 0x0048, 0x0078, 0x0068, 0x0018, 0x0008, 0x0038, 0x0028, 0x00D8, 0x00C8, 0x00F8, 0x00E8, 0x0098, 0x0088, 0x00B8, 0x00A8,
        0x0560, 0x0520, 0x05E0, 0x05A0, 0x0460, 0x0420, 0x04E0, 0x04A0, 0x0760, 0x0720, 0x07E0, 0x07A0, 0x0660, 0x0620, 0x06E0, 0x06A0,
        0x02B0, 0x0290, 0x02F0, 0x02D0, 0x0230, 0x0210, 0x0270, 0x0250, 0x03B0, 0x0390, 0x03F0, 0x03D0, 0x0330, 0x0310, 0x0370, 0x0350,
    ];

    private static readonly ushort[] MulawTable =
    [
        0x8284, 0x8684, 0x8A84, 0x8E84, 0x9284, 0x9684, 0x9A84, 0x9E84, 0xA284, 0xA684, 0xAA84, 0xAE84, 0xB284, 0xB684, 0xBA84, 0xBE84,
        0xC184, 0xC384, 0xC584, 0xC784, 0xC984, 0xCB84, 0xCD84, 0xCF84, 0xD184, 0xD384, 0xD584, 0xD784, 0xD984, 0xDB84, 0xDD84, 0xDF84,
        0xE104, 0xE204, 0xE304, 0xE404, 0xE504, 0xE604, 0xE704, 0xE804, 0xE904, 0xEA04, 0xEB04, 0xEC04, 0xED04, 0xEE04, 0xEF04, 0xF004,
        0xF0C4, 0xF144, 0xF1C4, 0xF244, 0xF2C4, 0xF344, 0xF3C4, 0xF444, 0xF4C4, 0xF544, 0xF5C4, 0xF644, 0xF6C4, 0xF744, 0xF7C4, 0xF844,
        0xF8A4, 0xF8E4, 0xF924, 0xF964, 0xF9A4, 0xF9E4, 0xFA24, 0xFA64, 0xFAA4, 0xFAE4, 0xFB24, 0xFB64, 0xFBA4, 0xFBE4, 0xFC24, 0xFC64,
        0xFC94, 0xFCB4, 0xFCD4, 0xFCF4, 0xFD14, 0xFD34, 0xFD54, 0xFD74, 0xFD94, 0xFDB4, 0xFDD4, 0xFDF4, 0xFE14, 0xFE34, 0xFE54, 0xFE74,
        0xFE8C, 0xFE9C, 0xFEAC, 0xFEBC, 0xFECC, 0xFEDC, 0xFEEC, 0xFEFC, 0xFF0C, 0xFF1C, 0xFF2C, 0xFF3C, 0xFF4C, 0xFF5C, 0xFF6C, 0xFF7C,
        0xFF88, 0xFF90, 0xFF98, 0xFFA0, 0xFFA8, 0xFFB0, 0xFFB8, 0xFFC0, 0xFFC8, 0xFFD0, 0xFFD8, 0xFFE0, 0xFFE8, 0xFFF0, 0xFFF8, 0x0000,
        0x7D7C, 0x797C, 0x757C, 0x717C, 0x6D7C, 0x697C, 0x657C, 0x617C, 0x5D7C, 0x597C, 0x557C, 0x517C, 0x4D7C, 0x497C, 0x457C, 0x417C,
        0x3E7C, 0x3C7C, 0x3A7C, 0x387C, 0x367C, 0x347C, 0x327C, 0x307C, 0x2E7C, 0x2C7C, 0x2A7C, 0x287C, 0x267C, 0x247C, 0x227C, 0x207C,
        0x1EFC, 0x1DFC, 0x1CFC, 0x1BFC, 0x1AFC, 0x19FC, 0x18FC, 0x17FC, 0x16FC, 0x15FC, 0x14FC, 0x13FC, 0x12FC, 0x11FC, 0x10FC, 0x0FFC,
        0x0F3C, 0x0EBC, 0x0E3C, 0x0DBC, 0x0D3C, 0x0CBC, 0x0C3C, 0x0BBC, 0x0B3C, 0x0ABC, 0x0A3C, 0x09BC, 0x093C, 0x08BC, 0x083C, 0x07BC,
        0x075C, 0x071C, 0x06DC, 0x069C, 0x065C, 0x061C, 0x05DC, 0x059C, 0x055C, 0x051C, 0x04DC, 0x049C, 0x045C, 0x041C, 0x03DC, 0x039C,
        0x036C, 0x034C, 0x032C, 0x030C, 0x02EC, 0x02CC, 0x02AC, 0x028C, 0x026C, 0x024C, 0x022C, 0x020C, 0x01EC, 0x01CC, 0x01AC, 0x018C,
        0x0174, 0x0164, 0x0154, 0x0144, 0x0134, 0x0124, 0x0114, 0x0104, 0x00F4, 0x00E4, 0x00D4, 0x00C4, 0x00B4, 0x00A4, 0x0094, 0x0084,
        0x0078, 0x0070, 0x0068, 0x0060, 0x0058, 0x0050, 0x0048, 0x0040, 0x0038, 0x0030, 0x0028, 0x0020, 0x0018, 0x0010, 0x0008, 0x0000,
    ];
}
