// Port of the parts of miniaudio 0.11.22 that AudioPreprocessorMiniAudio uses to decode native FLAC: the embedded dr_flac
// built with MA_DR_FLAC_NO_SIMD (ma_dr_flac_open_memory, the STREAMINFO / metadata block parsing, frame header parsing
// with CRC-8, the constant / verbatim / fixed / LPC subframes with partitioned Rice residuals, the CRC-16 frame check,
// and ma_dr_flac_read_pcm_frames_f32 with its channel decorrelation), and the ma_flac decoding backend.
//
// Port note: dr_flac reads through a word cache (ma_dr_flac_bs) and computes the frame CRC-16 over cached words; the
// port reads bits MSB-first straight from the byte array and computes the same CRC-16 over the frame's bytes. Ogg-FLAC
// is not ported (an "OggS" stream is rejected as an invalid file). Seeking and seek tables are not ported (the
// preprocessor only decodes from the start). Metadata blocks are skipped like dr_flac does without a metadata callback.
using System.Buffers.Binary;

namespace LiteRT.LM.Components.Preprocessor;

/// <summary>ma_dr_flac (native container, sequential decoding) + the ma_flac backend with the f32 format.</summary>
internal sealed class DrFlac : IMaDataSource
{
    private const int SubframeConstant = 0;
    private const int SubframeVerbatim = 1;
    private const int SubframeFixed = 8;
    private const int SubframeLpc = 32;
    private const int ChannelAssignmentIndependent = 0;
    private const int ChannelAssignmentLeftSide = 8;
    private const int ChannelAssignmentRightSide = 9;
    private const int ChannelAssignmentMidSide = 10;
    private const int MetadataBlockTypeStreamInfo = 0;
    private const int MetadataBlockTypeApplication = 2;

    private static readonly byte[] Crc8Table = BuildCrc8Table();
    private static readonly ushort[] Crc16Table = BuildCrc16Table();

    private readonly byte[] _data;
    private long _bitPos; // The bit stream position (ma_dr_flac_bs), in bits.
    private long _crc16StartByte; // Where ma_dr_flac__reset_crc16 was last called.

    private int _sampleRate;
    private int _channels;
    private int _bitsPerSample;
    private ulong _totalPcmFrameCount;
    private int _maxBlockSizeInPcmFrames;

    // currentFLACFrame
    private int _blockSizeInPcmFrames;
    private int _channelAssignment;
    private int _frameBitsPerSample;
    private int _pcmFramesRemaining;
    private readonly int[] _wastedBitsPerSample = new int[8];
    private int[] _decodedSamples = [];

    private DrFlac(byte[] data) => _data = data;

    public int Channels => _channels;
    public int SampleRate => _sampleRate;

    private static byte[] BuildCrc8Table()
    {
        var t = new byte[256];
        for (int i = 0; i < 256; i++)
        {
            int c = i;
            for (int b = 0; b < 8; b++) c = (c & 0x80) != 0 ? ((c << 1) ^ 0x07) & 0xFF : (c << 1) & 0xFF;
            t[i] = (byte)c;
        }
        return t;
    }

    private static ushort[] BuildCrc16Table()
    {
        var t = new ushort[256];
        for (int i = 0; i < 256; i++)
        {
            int c = i << 8;
            for (int b = 0; b < 8; b++) c = (c & 0x8000) != 0 ? ((c << 1) ^ 0x8005) & 0xFFFF : (c << 1) & 0xFFFF;
            t[i] = (ushort)c;
        }
        return t;
    }

    /// <summary>ma_dr_flac_crc8 (the table form, with leftover bits).</summary>
    private static byte Crc8(byte crc, uint data, int count)
    {
        int wholeBytes = count >> 3;
        int leftoverBits = count - wholeBytes * 8;
        ulong leftoverDataMask = (1UL << leftoverBits) - 1;
        if (wholeBytes >= 4) crc = Crc8Table[crc ^ (byte)((data & (0xFF000000UL << leftoverBits)) >> (24 + leftoverBits))];
        if (wholeBytes >= 3) crc = Crc8Table[crc ^ (byte)((data & (0x00FF0000UL << leftoverBits)) >> (16 + leftoverBits))];
        if (wholeBytes >= 2) crc = Crc8Table[crc ^ (byte)((data & (0x0000FF00UL << leftoverBits)) >> (8 + leftoverBits))];
        if (wholeBytes >= 1) crc = Crc8Table[crc ^ (byte)((data & (0x000000FFUL << leftoverBits)) >> leftoverBits)];
        if (leftoverBits > 0) crc = (byte)((crc << leftoverBits) ^ Crc8Table[(crc >> (8 - leftoverBits)) ^ (int)(data & leftoverDataMask)]);
        return crc;
    }

    // ---- Bit stream (ma_dr_flac_bs) ----

    private long BitsAvailable => (long)_data.Length * 8 - _bitPos;

    private bool ReadUInt32(int bitCount, out uint result)
    {
        result = 0;
        if (bitCount == 0) return true;
        if (bitCount > BitsAvailable) return false;
        ulong r = 0;
        for (int i = 0; i < bitCount; i++)
        {
            int bit = (_data[_bitPos >> 3] >> (7 - (int)(_bitPos & 7))) & 1;
            r = (r << 1) | (uint)bit;
            _bitPos++;
        }
        result = (uint)r;
        return true;
    }

    private bool ReadUInt8(int bitCount, out byte result)
    {
        bool ok = ReadUInt32(bitCount, out uint r);
        result = (byte)r;
        return ok;
    }

    /// <summary>ma_dr_flac__read_int32: reads bitCount bits and sign-extends.</summary>
    private bool ReadInt32(int bitCount, out int result)
    {
        if (!ReadUInt32(bitCount, out uint r))
        {
            result = 0;
            return false;
        }
        if (bitCount < 32)
        {
            uint signbit = (r >> (bitCount - 1)) & 0x01;
            r |= (~signbit + 1) << bitCount;
        }
        result = (int)r;
        return true;
    }

    private bool SeekBits(long bitsToSeek)
    {
        if (bitsToSeek > BitsAvailable) return false;
        _bitPos += bitsToSeek;
        return true;
    }

    private int BitsToByteAlignment => (int)((8 - (_bitPos & 7)) & 7);

    /// <summary>ma_dr_flac__seek_past_next_set_bit: counts the zero bits before the next set bit.</summary>
    private bool SeekPastNextSetBit(out uint offset)
    {
        offset = 0;
        for (;;)
        {
            if (BitsAvailable <= 0) return false;
            int bit = (_data[_bitPos >> 3] >> (7 - (int)(_bitPos & 7))) & 1;
            _bitPos++;
            if (bit != 0) return true;
            offset++;
        }
    }

    /// <summary>ma_dr_flac__flush_crc16: the CRC-16 of the bytes since the last reset (the stream is byte-aligned here).</summary>
    private ushort FlushCrc16()
    {
        ushort crc = 0;
        long end = _bitPos >> 3;
        for (long i = _crc16StartByte; i < end; i++) crc = (ushort)((crc << 8) ^ Crc16Table[(crc >> 8) ^ _data[i]]);
        return crc;
    }

    // ---- Init ----

    /// <summary>ma_flac_init_memory (ma_dr_flac_open_memory): null when the bytes are not a native FLAC stream.</summary>
    public static DrFlac? InitMemory(byte[] data)
    {
        var flac = new DrFlac(data);
        return flac.Init() ? flac : null;
    }

    private int ReadBytes(long pos, Span<byte> buffer)
    {
        int n = (int)Math.Max(0, Math.Min(buffer.Length, _data.Length - pos));
        if (n > 0) _data.AsSpan((int)pos, n).CopyTo(buffer);
        return n;
    }

    private bool Init()
    {
        long pos = 0;
        Span<byte> id = stackalloc byte[4];
        Span<byte> header = stackalloc byte[6];
        for (;;)
        {
            if (ReadBytes(pos, id) != 4) return false;
            pos += 4;
            if (id[0] == 'I' && id[1] == 'D' && id[2] == '3')
            {
                if (ReadBytes(pos, header) != 6) return false;
                pos += 6;
                byte flags = header[1];
                uint raw = BinaryPrimitives.ReadUInt32BigEndian(header[2..]);
                // ma_dr_flac__unsynchsafe_32
                uint headerSize = ((raw & 0x7F000000u) >> 3) | ((raw & 0x007F0000) >> 2) | ((raw & 0x00007F00) >> 1) | (raw & 0x0000007F);
                if ((flags & 0x10) != 0) headerSize += 10;
                if (headerSize > _data.Length || pos + headerSize > _data.Length) return false;
                pos += headerSize;
            }
            else
            {
                break;
            }
        }
        if (!(id[0] == 'f' && id[1] == 'L' && id[2] == 'a' && id[3] == 'C')) return false; // Port note: Ogg-FLAC not ported.

        // ma_dr_flac__init_private__native (relaxed = false: the first block must be a 34-byte STREAMINFO).
        if (!ReadBlockHeader(ref pos, out bool isLastBlock, out int blockType, out uint blockSize)) return false;
        if (blockType != MetadataBlockTypeStreamInfo || blockSize != 34) return false;
        Span<byte> si = stackalloc byte[34];
        if (ReadBytes(pos, si) != 34) return false;
        pos += 34;
        uint blockSizes = BinaryPrimitives.ReadUInt32BigEndian(si);
        ulong importantProps = BinaryPrimitives.ReadUInt64BigEndian(si[10..]);
        _maxBlockSizeInPcmFrames = (ushort)(blockSizes & 0x0000FFFF);
        _sampleRate = (int)((importantProps & ((0x000FFFFFUL << 16) << 28)) >> 44);
        _channels = (byte)((importantProps & ((0x0000000EUL << 16) << 24)) >> 41) + 1;
        _bitsPerSample = (byte)((importantProps & ((0x0000001FUL << 16) << 20)) >> 36) + 1;
        _totalPcmFrameCount = importantProps & (((0x0000000FUL << 16) << 16) | 0xFFFFFFFF);

        // ma_dr_flac__read_and_decode_metadata (no metadata callback).
        if (!isLastBlock)
        {
            for (;;)
            {
                if (!ReadBlockHeader(ref pos, out isLastBlock, out blockType, out blockSize)) return false;
                if (blockType == MetadataBlockTypeApplication && blockSize < 4) return false;
                if (blockSize > 0)
                {
                    if (blockSize > _data.Length || pos + blockSize > _data.Length) isLastBlock = true;
                    else pos += blockSize;
                }
                if (isLastBlock) break;
            }
        }
        _bitPos = pos * 8;
        _decodedSamples = new int[_maxBlockSizeInPcmFrames * _channels];
        return true;
    }

    private bool ReadBlockHeader(ref long pos, out bool isLastBlock, out int blockType, out uint blockSize)
    {
        Span<byte> b = stackalloc byte[4];
        isLastBlock = false;
        blockType = 0;
        blockSize = 0;
        if (ReadBytes(pos, b) != 4) return false;
        pos += 4;
        uint blockHeader = BinaryPrimitives.ReadUInt32BigEndian(b);
        isLastBlock = (blockHeader & 0x80000000) >> 31 != 0;
        blockType = (int)((blockHeader & 0x7F000000) >> 24);
        blockSize = blockHeader & 0x00FFFFFF;
        return true;
    }

    // ---- Frames ----

    /// <summary>ma_dr_flac__find_and_seek_to_next_sync_code.</summary>
    private bool FindAndSeekToNextSyncCode()
    {
        if (!SeekBits(BitsToByteAlignment)) return false;
        for (;;)
        {
            _crc16StartByte = _bitPos >> 3; // ma_dr_flac__reset_crc16
            if (!ReadUInt8(8, out byte hi)) return false;
            if (hi == 0xFF)
            {
                if (!ReadUInt8(6, out byte lo)) return false;
                if (lo == 0x3E) return true;
                if (!SeekBits(BitsToByteAlignment)) return false;
            }
        }
    }

    /// <summary>ma_dr_flac__read_utf8_coded_number.</summary>
    private MaResult ReadUtf8CodedNumber(out ulong number, ref byte crc)
    {
        number = 0;
        if (!ReadUInt8(8, out byte u0)) return MaResult.AtEnd;
        crc = Crc8(crc, u0, 8);
        if ((u0 & 0x80) == 0)
        {
            number = u0;
            return MaResult.Success;
        }
        int byteCount;
        if ((u0 & 0xE0) == 0xC0) byteCount = 2;
        else if ((u0 & 0xF0) == 0xE0) byteCount = 3;
        else if ((u0 & 0xF8) == 0xF0) byteCount = 4;
        else if ((u0 & 0xFC) == 0xF8) byteCount = 5;
        else if ((u0 & 0xFE) == 0xFC) byteCount = 6;
        else if ((u0 & 0xFF) == 0xFE) byteCount = 7;
        else return MaResult.CrcMismatch;
        ulong result = (ulong)(u0 & (0xFF >> (byteCount + 1)));
        for (int i = 1; i < byteCount; ++i)
        {
            if (!ReadUInt8(8, out byte ui))
            {
                number = 0;
                return MaResult.AtEnd;
            }
            crc = Crc8(crc, ui, 8);
            result = (result << 6) | (byte)(ui & 0x3F);
        }
        number = result;
        return MaResult.Success;
    }

    private static readonly uint[] SampleRateTable = [0, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000];
    private static readonly byte[] BitsPerSampleTable = [0, 8, 12, 255, 16, 20, 24, 255];

    /// <summary>ma_dr_flac__read_next_flac_frame_header.</summary>
    private bool ReadNextFlacFrameHeader()
    {
        for (;;)
        {
            byte crc8 = 0xCE;
            if (!FindAndSeekToNextSyncCode()) return false;
            if (!ReadUInt8(1, out byte reserved)) return false;
            if (reserved == 1) continue;
            crc8 = Crc8(crc8, reserved, 1);
            if (!ReadUInt8(1, out byte blockingStrategy)) return false;
            crc8 = Crc8(crc8, blockingStrategy, 1);
            if (!ReadUInt8(4, out byte blockSize)) return false;
            if (blockSize == 0) continue;
            crc8 = Crc8(crc8, blockSize, 4);
            if (!ReadUInt8(4, out byte sampleRate)) return false;
            crc8 = Crc8(crc8, sampleRate, 4);
            if (!ReadUInt8(4, out byte channelAssignment)) return false;
            if (channelAssignment > 10) continue;
            crc8 = Crc8(crc8, channelAssignment, 4);
            if (!ReadUInt8(3, out byte bitsPerSample)) return false;
            if (bitsPerSample == 3 || bitsPerSample == 7) continue;
            crc8 = Crc8(crc8, bitsPerSample, 3);
            if (!ReadUInt8(1, out reserved)) return false;
            if (reserved == 1) continue;
            crc8 = Crc8(crc8, reserved, 1);

            MaResult result = ReadUtf8CodedNumber(out _, ref crc8); // pcm frame number or flac frame number
            if (result != MaResult.Success)
            {
                if (result == MaResult.AtEnd) return false;
                continue;
            }

            int blockSizeInPcmFrames;
            if (blockSize == 1) blockSizeInPcmFrames = 192;
            else if (blockSize <= 5) blockSizeInPcmFrames = 576 * (1 << (blockSize - 2));
            else if (blockSize == 6)
            {
                if (!ReadUInt32(8, out uint v)) return false;
                crc8 = Crc8(crc8, v, 8);
                blockSizeInPcmFrames = (int)v + 1;
            }
            else if (blockSize == 7)
            {
                if (!ReadUInt32(16, out uint v)) return false;
                crc8 = Crc8(crc8, v, 16);
                if (v == 0xFFFF) return false;
                blockSizeInPcmFrames = (int)v + 1;
            }
            else blockSizeInPcmFrames = 256 * (1 << (blockSize - 8));

            if (sampleRate <= 11) { }
            else if (sampleRate == 12)
            {
                if (!ReadUInt32(8, out uint v)) return false;
                crc8 = Crc8(crc8, v, 8);
            }
            else if (sampleRate == 13 || sampleRate == 14)
            {
                if (!ReadUInt32(16, out uint v)) return false;
                crc8 = Crc8(crc8, v, 16);
            }
            else continue;

            int headerBitsPerSample = BitsPerSampleTable[bitsPerSample];
            if (headerBitsPerSample == 0) headerBitsPerSample = _bitsPerSample;
            if (headerBitsPerSample != _bitsPerSample) return false;
            if (!ReadUInt8(8, out byte headerCrc8)) return false;
            if (headerCrc8 != crc8) continue;

            _blockSizeInPcmFrames = blockSizeInPcmFrames;
            _channelAssignment = channelAssignment;
            _frameBitsPerSample = headerBitsPerSample;
            return true;
        }
    }

    private static int ChannelCountFromChannelAssignment(int channelAssignment) => channelAssignment <= 7 ? channelAssignment + 1 : 2;

    /// <summary>ma_dr_flac__decode_flac_frame.</summary>
    private MaResult DecodeFlacFrame()
    {
        Array.Clear(_wastedBitsPerSample);
        if (_blockSizeInPcmFrames > _maxBlockSizeInPcmFrames) return MaResult.Error;
        int channelCount = ChannelCountFromChannelAssignment(_channelAssignment);
        if (channelCount != _channels) return MaResult.Error;
        for (int i = 0; i < channelCount; ++i)
            if (!DecodeSubframe(i, _decodedSamples.AsSpan(_blockSizeInPcmFrames * i, _blockSizeInPcmFrames))) return MaResult.Error;

        int paddingSizeInBits = BitsToByteAlignment;
        if (paddingSizeInBits > 0 && !ReadUInt8(paddingSizeInBits, out _)) return MaResult.AtEnd;
        ushort actualCrc16 = FlushCrc16();
        if (!ReadUInt32(16, out uint desiredCrc16)) return MaResult.AtEnd;
        if (actualCrc16 != desiredCrc16) return MaResult.CrcMismatch;
        _pcmFramesRemaining = _blockSizeInPcmFrames;
        return MaResult.Success;
    }

    /// <summary>ma_dr_flac__read_and_decode_next_flac_frame: frames failing their CRC-16 are skipped.</summary>
    private bool ReadAndDecodeNextFlacFrame()
    {
        for (;;)
        {
            if (!ReadNextFlacFrameHeader()) return false;
            MaResult result = DecodeFlacFrame();
            if (result != MaResult.Success)
            {
                if (result == MaResult.CrcMismatch) continue;
                return false;
            }
            return true;
        }
    }

    /// <summary>ma_dr_flac__read_subframe_header + ma_dr_flac__decode_subframe.</summary>
    private bool DecodeSubframe(int subframeIndex, Span<int> decodedSamples)
    {
        if (!ReadUInt8(8, out byte header)) return false;
        if ((header & 0x80) != 0) return false;
        int lpcOrder = 0;
        int type = (header & 0x7E) >> 1;
        int subframeType;
        if (type == 0) subframeType = SubframeConstant;
        else if (type == 1) subframeType = SubframeVerbatim;
        else if ((type & 0x20) != 0)
        {
            subframeType = SubframeLpc;
            lpcOrder = (type & 0x1F) + 1;
        }
        else if ((type & 0x08) != 0)
        {
            subframeType = SubframeFixed;
            lpcOrder = type & 0x07;
            if (lpcOrder > 4) return false; // MA_DR_FLAC_SUBFRAME_RESERVED
        }
        else return false; // MA_DR_FLAC_SUBFRAME_RESERVED

        int wastedBitsPerSample = 0;
        if ((header & 0x01) == 1)
        {
            if (!SeekPastNextSetBit(out uint wasted)) return false;
            wastedBitsPerSample = (int)wasted + 1;
        }
        _wastedBitsPerSample[subframeIndex] = wastedBitsPerSample;

        int subframeBitsPerSample = _frameBitsPerSample;
        if ((_channelAssignment == ChannelAssignmentLeftSide || _channelAssignment == ChannelAssignmentMidSide) && subframeIndex == 1)
            subframeBitsPerSample += 1;
        else if (_channelAssignment == ChannelAssignmentRightSide && subframeIndex == 0)
            subframeBitsPerSample += 1;
        if (subframeBitsPerSample > 32) return false;
        if (wastedBitsPerSample >= subframeBitsPerSample) return false;
        subframeBitsPerSample -= wastedBitsPerSample;
        if (_blockSizeInPcmFrames < lpcOrder) return false;

        // dr_flac ignores the result of the sample decoders; a truncated subframe is caught by the CRC-16.
        switch (subframeType)
        {
            case SubframeConstant: DecodeSamplesConstant(subframeBitsPerSample, decodedSamples); break;
            case SubframeVerbatim: DecodeSamplesVerbatim(subframeBitsPerSample, decodedSamples); break;
            case SubframeFixed: DecodeSamplesFixed(subframeBitsPerSample, lpcOrder, decodedSamples); break;
            case SubframeLpc: DecodeSamplesLpc(subframeBitsPerSample, lpcOrder, decodedSamples); break;
        }
        return true;
    }

    private bool DecodeSamplesConstant(int bitsPerSample, Span<int> samples)
    {
        if (!ReadInt32(bitsPerSample, out int sample)) return false;
        samples.Fill(sample);
        return true;
    }

    private bool DecodeSamplesVerbatim(int bitsPerSample, Span<int> samples)
    {
        for (int i = 0; i < samples.Length; ++i)
        {
            if (!ReadInt32(bitsPerSample, out int sample)) return false;
            samples[i] = sample;
        }
        return true;
    }

    private static readonly int[][] FixedCoefficients = [[0, 0, 0, 0], [1, 0, 0, 0], [2, -1, 0, 0], [3, -3, 1, 0], [4, -6, 4, -1]];

    private bool DecodeSamplesFixed(int bitsPerSample, int lpcOrder, Span<int> samples)
    {
        for (int i = 0; i < lpcOrder; ++i)
        {
            if (!ReadInt32(bitsPerSample, out int sample)) return false;
            samples[i] = sample;
        }
        return DecodeSamplesWithResidual(bitsPerSample, samples.Length, lpcOrder, 0, 4, FixedCoefficients[lpcOrder], samples);
    }

    private bool DecodeSamplesLpc(int bitsPerSample, int lpcOrder, Span<int> samples)
    {
        for (int i = 0; i < lpcOrder; ++i)
        {
            if (!ReadInt32(bitsPerSample, out int sample)) return false;
            samples[i] = sample;
        }
        if (!ReadUInt8(4, out byte lpcPrecision)) return false;
        if (lpcPrecision == 15) return false;
        lpcPrecision += 1;
        if (!ReadInt32(5, out int lpcShift)) return false; // ma_dr_flac__read_int8
        if (lpcShift < 0) return false;
        var coefficients = new int[32];
        for (int i = 0; i < lpcOrder; ++i)
            if (!ReadInt32(lpcPrecision, out coefficients[i])) return false;
        return DecodeSamplesWithResidual(bitsPerSample, samples.Length, lpcOrder, lpcShift, lpcPrecision, coefficients, samples);
    }

    private static int ILog2(uint x)
    {
        int result = 0;
        while (x > 0)
        {
            result += 1;
            x >>= 1;
        }
        return result;
    }

    private static bool Use64BitPrediction(int bitsPerSample, int order, int precision) => bitsPerSample + precision + ILog2((uint)order) > 32;

    /// <summary>ma_dr_flac__calculate_prediction_32 (wrapping 32-bit arithmetic).</summary>
    private static int Prediction32(int order, int shift, int[] coefficients, Span<int> samples, int i)
    {
        int prediction = 0;
        for (int k = order; k >= 1; k--) prediction += coefficients[k - 1] * samples[i - k];
        return prediction >> shift;
    }

    /// <summary>ma_dr_flac__calculate_prediction_64.</summary>
    private static int Prediction64(int order, int shift, int[] coefficients, Span<int> samples, int i)
    {
        long prediction = 0;
        for (int k = order; k >= 1; k--) prediction += coefficients[k - 1] * (long)samples[i - k];
        return (int)(prediction >> shift);
    }

    /// <summary>ma_dr_flac__decode_samples_with_residual.</summary>
    private bool DecodeSamplesWithResidual(int bitsPerSample, int blockSize, int lpcOrder, int lpcShift, int lpcPrecision, int[] coefficients,
        Span<int> decodedSamples)
    {
        if (!ReadUInt8(2, out byte residualMethod)) return false;
        if (residualMethod != 0 && residualMethod != 1) return false; // PARTITIONED_RICE / PARTITIONED_RICE2
        int pos = lpcOrder;
        if (!ReadUInt8(4, out byte partitionOrder)) return false;
        if (partitionOrder > 8) return false;
        if (blockSize / (1 << partitionOrder) < lpcOrder) return false;
        int samplesInPartition = blockSize / (1 << partitionOrder) - lpcOrder;
        int partitionsRemaining = 1 << partitionOrder;
        bool use64 = Use64BitPrediction(bitsPerSample, lpcOrder, lpcPrecision);
        for (;;)
        {
            int riceParam = 0;
            if (residualMethod == 0)
            {
                if (!ReadUInt8(4, out byte p)) return false;
                riceParam = p == 15 ? 0xFF : p;
            }
            else
            {
                if (!ReadUInt8(5, out byte p)) return false;
                riceParam = p == 31 ? 0xFF : p;
            }

            if (riceParam != 0xFF)
            {
                // ma_dr_flac__decode_samples_with_residual__rice__scalar.
                for (int i = 0; i < samplesInPartition; i++)
                {
                    if (!SeekPastNextSetBit(out uint zeroCount)) return false;
                    if (!ReadUInt32(riceParam, out uint riceParamPart)) return false;
                    uint value = (zeroCount << riceParam) | riceParamPart;
                    value = (value >> 1) ^ (uint)-(int)(value & 0x01);
                    int s = pos + i;
                    if (lpcOrder == 0) decodedSamples[s] = (int)value;
                    else decodedSamples[s] = (int)(value + (uint)(use64 ? Prediction64(lpcOrder, lpcShift, coefficients, decodedSamples, s)
                        : Prediction32(lpcOrder, lpcShift, coefficients, decodedSamples, s)));
                }
            }
            else
            {
                if (!ReadUInt8(5, out byte unencodedBitsPerSample)) return false;
                for (int i = 0; i < samplesInPartition; i++)
                {
                    int s = pos + i;
                    if (unencodedBitsPerSample > 0)
                    {
                        if (!ReadInt32(unencodedBitsPerSample, out int r)) return false;
                        decodedSamples[s] = r;
                    }
                    else decodedSamples[s] = 0;
                    decodedSamples[s] += use64 ? Prediction64(lpcOrder, lpcShift, coefficients, decodedSamples, s)
                        : Prediction32(lpcOrder, lpcShift, coefficients, decodedSamples, s);
                }
            }
            pos += samplesInPartition;
            if (partitionsRemaining == 1) break;
            partitionsRemaining -= 1;
            if (partitionOrder != 0) samplesInPartition = blockSize / (1 << partitionOrder);
        }
        return true;
    }

    // ---- Reading ----

    /// <summary>ma_dr_flac_read_pcm_frames_f32 (the scalar channel decoders).</summary>
    private ulong ReadPcmFramesF32(ulong framesToRead, Span<float> bufferOut)
    {
        if (framesToRead == 0) return 0;
        int unusedBitsPerSample = 32 - _bitsPerSample;
        ulong framesRead = 0;
        int outPos = 0;
        const float factor = (float)(1 / 2147483648.0);
        while (framesToRead > 0)
        {
            if (_pcmFramesRemaining == 0)
            {
                if (!ReadAndDecodeNextFlacFrame()) break;
                continue;
            }
            int channelCount = ChannelCountFromChannelAssignment(_channelAssignment);
            int first = _blockSizeInPcmFrames - _pcmFramesRemaining;
            int count = (int)Math.Min(framesToRead, (ulong)_pcmFramesRemaining);
            ReadOnlySpan<int> s0 = _decodedSamples.AsSpan(first);
            Span<float> o = bufferOut[outPos..];
            if (channelCount == 2)
            {
                ReadOnlySpan<int> s1 = _decodedSamples.AsSpan(_blockSizeInPcmFrames + first);
                int shift0 = unusedBitsPerSample + _wastedBitsPerSample[0];
                int shift1 = unusedBitsPerSample + _wastedBitsPerSample[1];
                switch (_channelAssignment)
                {
                    case ChannelAssignmentLeftSide:
                        for (int i = 0; i < count; i++)
                        {
                            uint left = (uint)s0[i] << shift0;
                            uint side = (uint)s1[i] << shift1;
                            uint right = left - side;
                            o[i * 2 + 0] = (int)left * factor;
                            o[i * 2 + 1] = (int)right * factor;
                        }
                        break;
                    case ChannelAssignmentRightSide:
                        for (int i = 0; i < count; i++)
                        {
                            uint side = (uint)s0[i] << shift0;
                            uint right = (uint)s1[i] << shift1;
                            uint left = right + side;
                            o[i * 2 + 0] = (int)left * factor;
                            o[i * 2 + 1] = (int)right * factor;
                        }
                        break;
                    case ChannelAssignmentMidSide:
                        for (int i = 0; i < count; i++)
                        {
                            uint mid = (uint)s0[i] << _wastedBitsPerSample[0];
                            uint side = (uint)s1[i] << _wastedBitsPerSample[1];
                            mid = (mid << 1) | (side & 0x01);
                            o[i * 2 + 0] = (int)((uint)((int)(mid + side) >> 1) << unusedBitsPerSample) * factor;
                            o[i * 2 + 1] = (int)((uint)((int)(mid - side) >> 1) << unusedBitsPerSample) * factor;
                        }
                        break;
                    default: // ChannelAssignmentIndependent
                        for (int i = 0; i < count; i++)
                        {
                            o[i * 2 + 0] = (int)((uint)s0[i] << shift0) * factor;
                            o[i * 2 + 1] = (int)((uint)s1[i] << shift1) * factor;
                        }
                        break;
                }
            }
            else
            {
                for (int i = 0; i < count; ++i)
                    for (int j = 0; j < channelCount; ++j)
                    {
                        int sampleS32 = (int)((uint)_decodedSamples[_blockSizeInPcmFrames * j + first + i] << (unusedBitsPerSample + _wastedBitsPerSample[j]));
                        o[i * channelCount + j] = (float)(sampleS32 / 2147483648.0);
                    }
            }
            framesRead += (ulong)count;
            outPos += count * channelCount;
            framesToRead -= (ulong)count;
            _pcmFramesRemaining -= count;
        }
        return framesRead;
    }

    /// <summary>ma_flac_get_length_in_pcm_frames.</summary>
    public MaResult GetLengthInPcmFrames(out ulong length)
    {
        length = _totalPcmFrameCount;
        return MaResult.Success;
    }

    /// <summary>ma_flac_read_pcm_frames with the f32 format.</summary>
    public MaResult ReadPcmFrames(Span<float> framesOut, ulong frameCount, out ulong framesRead)
    {
        framesRead = 0;
        if (frameCount == 0) return MaResult.InvalidArgs;
        framesRead = ReadPcmFramesF32(frameCount, framesOut);
        return framesRead == 0 ? MaResult.AtEnd : MaResult.Success;
    }
}
