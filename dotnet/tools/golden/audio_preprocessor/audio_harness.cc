// Golden harness for the C# port of LiteRT-LM's audio preprocessing (dotnet/src/LiteRT.LM/Components/Preprocessor).
//
// Compiles upstream's support/preprocessor/audio_preprocessor_utils.cc and mel_filterbank.cc unmodified (against the
// Abseil stand-ins in shim/ and an AudioPreprocessorConfig header extracted verbatim from audio_preprocessor.h by
// make_audio_preprocessor_golden.py), kissfft 131.1.0's kiss_fftr (as AudioPreprocessorMiniAudio uses it), pffft (as
// AudioPreprocessorPffft uses it) and miniaudio 0.11.22 built with the same options as audio_preprocessor_miniaudio.cc.
// The functions below repeat the bodies of AudioPreprocessorMiniAudio::DecodeAudio / GetDecodedFrameCount /
// PcmFramesToSpectrogram and AudioPreprocessorPffft::PcmFramesToSpectrogram, which need the LiteRT TensorBuffer
// machinery to compile as part of their classes.
//
// Commands (all float data is raw little-endian float32):
//   decode <sample_rate_hz> <audio file> <out.bin>         DecodeAudio (mono), then the GetDecodedFrameCount value
//                                                          is printed to stdout.
//   kissfft <fft_length> <frames.bin> <out.bin>            kiss_fftr power spectra of consecutive frames.
//   pffft <fft_length> <frames.bin> <out.bin>              pffft_transform_ordered power spectra (DC..Nyquist).
//   mel <config> <kiss|pffft> <pcm.bin> <out.bin>          GetWindowedSignalsForFft + FFT power + ToLogMelSpectrogram
//                                                          from a fresh preprocessor state (config: usm, gemma4, slv1,
//                                                          usm_slaney, usm_slaney_power).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "kiss_fftr.h"
#include "pffft.h"
#include "support/preprocessor/audio_preprocessor.h"
#include "support/preprocessor/audio_preprocessor_utils.h"
#include "support/preprocessor/mel_filterbank.h"

// The miniaudio build options of support/preprocessor/audio_preprocessor_miniaudio.cc.
#define MA_API static
#define MA_NO_DEVICE_IO
#define MA_NO_THREADING
#define MA_NO_RUNTIME_LINKING
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MA_DR_FLAC_NO_SIMD
#define MINIAUDIO_IMPLEMENTATION
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#include "miniaudio.h"
#pragma GCC diagnostic pop

using litert::support::AudioPreprocessorConfig;

namespace {

std::vector<char> ReadFile(const char* path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(2); }
  return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::vector<float> ReadFloats(const char* path) {
  std::vector<char> b = ReadFile(path);
  std::vector<float> f(b.size() / sizeof(float));
  std::memcpy(f.data(), b.data(), f.size() * sizeof(float));
  return f;
}

void WriteFloats(const char* path, const std::vector<float>& f) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(f.data()), f.size() * sizeof(float));
}

void Check(const absl::Status& s) {
  if (!s.ok()) { std::fprintf(stderr, "error: %s\n", s.message().c_str()); std::exit(3); }
}

// AudioPreprocessorMiniAudio::DecodeAudio.
int DecodeAudio(const std::vector<char>& audio_bytes, int num_channels, int sample_rate_hz, std::vector<float>& pcm_frames) {
  ma_decoder_config decoder_config = ma_decoder_config_init(ma_format_f32, num_channels, sample_rate_hz);
  ma_decoder decoder;
  ma_result decode_result = ma_decoder_init_memory(audio_bytes.data(), audio_bytes.size(), &decoder_config, &decoder);
  if (decode_result != MA_SUCCESS) { ma_decoder_uninit(&decoder); return decode_result; }
  ma_uint64 frame_count;
  ma_uint64 frames_read;
  ma_result get_count_result = ma_decoder_get_length_in_pcm_frames(&decoder, &frame_count);
  if (get_count_result != MA_SUCCESS) { ma_decoder_uninit(&decoder); return get_count_result; }
  pcm_frames.resize(frame_count);
  ma_result read_frame_result = ma_decoder_read_pcm_frames(&decoder, pcm_frames.data(), frame_count, &frames_read);
  if (read_frame_result != MA_SUCCESS) { ma_decoder_uninit(&decoder); return read_frame_result; }
  if (frames_read != frame_count) pcm_frames.resize(frames_read);
  ma_decoder_uninit(&decoder);
  return MA_SUCCESS;
}

// GetDecodedFrameCount (audio_preprocessor_miniaudio.cc).
long long GetDecodedFrameCount(const std::vector<char>& audio_bytes, int num_channels, int sample_rate_hz) {
  ma_decoder_config decoder_config = ma_decoder_config_init(ma_format_f32, num_channels, sample_rate_hz);
  ma_decoder decoder;
  if (ma_decoder_init_memory(audio_bytes.data(), audio_bytes.size(), &decoder_config, &decoder) != MA_SUCCESS) {
    ma_decoder_uninit(&decoder);
    return -1;
  }
  ma_uint64 frame_count = 0;
  ma_result get_count_result = ma_decoder_get_length_in_pcm_frames(&decoder, &frame_count);
  if (get_count_result == MA_SUCCESS && decoder.converter.hasResampler && decoder.pBackend != nullptr) {
    ma_uint64 internal_frame_count = 0;
    ma_uint64 expected_frame_count = 0;
    if (ma_data_source_get_length_in_pcm_frames(decoder.pBackend, &internal_frame_count) == MA_SUCCESS &&
        ma_data_converter_get_expected_output_frame_count(&decoder.converter, internal_frame_count, &expected_frame_count) ==
            MA_SUCCESS) {
      frame_count = std::min(frame_count, expected_frame_count);
    }
  }
  ma_decoder_uninit(&decoder);
  return get_count_result == MA_SUCCESS ? static_cast<long long>(frame_count) : -1;
}

// The spectrum loop of AudioPreprocessorMiniAudio::PcmFramesToSpectrogram.
void KissPower(int fft_length, const std::vector<std::vector<float>>& frames, std::vector<float>& spectrograms) {
  const int fft_bins = fft_length / 2 + 1;
  kiss_fftr_cfg fft_alloc = kiss_fftr_alloc(fft_length, 0, nullptr, nullptr);
  kiss_fft_cpx* temp_out = (kiss_fft_cpx*)malloc(sizeof(kiss_fft_cpx) * fft_bins);
  for (const auto& frame : frames) {
    kiss_fftr(fft_alloc, frame.data(), temp_out);
    for (int j = 0; j < fft_bins; ++j) spectrograms.push_back(temp_out[j].r * temp_out[j].r + temp_out[j].i * temp_out[j].i);
  }
  free(temp_out);
  kiss_fftr_free(fft_alloc);
}

// The spectrum loop of AudioPreprocessorPffft::PcmFramesToSpectrogram.
void PffftPower(int fft_length, const std::vector<std::vector<float>>& frames, std::vector<float>& spectrograms) {
  PFFFT_Setup* setup = pffft_new_setup(fft_length, PFFFT_REAL);
  if (setup == nullptr) { std::fprintf(stderr, "pffft_new_setup failed\n"); std::exit(4); }
  float* data = static_cast<float*>(pffft_aligned_malloc(fft_length * sizeof(float)));
  float* work = static_cast<float*>(pffft_aligned_malloc(fft_length * sizeof(float)));
  float* in = static_cast<float*>(pffft_aligned_malloc(fft_length * sizeof(float)));
  for (const auto& frame : frames) {
    std::memcpy(in, frame.data(), fft_length * sizeof(float));
    pffft_transform_ordered(setup, in, data, work, PFFFT_FORWARD);
    float first_bin = data[0];
    spectrograms.push_back(first_bin * first_bin);
    for (int i = 2; i < fft_length; i += 2) spectrograms.push_back(data[i] * data[i] + data[i + 1] * data[i + 1]);
    float last_bin = data[1];
    spectrograms.push_back(last_bin * last_bin);
  }
  pffft_aligned_free(in);
  pffft_aligned_free(work);
  pffft_aligned_free(data);
  pffft_destroy_setup(setup);
}

std::vector<std::vector<float>> SplitFrames(const std::vector<float>& flat, int n) {
  std::vector<std::vector<float>> frames;
  for (size_t i = 0; i + n <= flat.size(); i += n) frames.emplace_back(flat.begin() + i, flat.begin() + i + n);
  return frames;
}

AudioPreprocessorConfig ConfigByName(const std::string& name) {
  if (name == "usm") return AudioPreprocessorConfig::CreateDefaultUsmConfig();
  if (name == "gemma4") return AudioPreprocessorConfig::CreateDefaultGemma4Config();
  if (name == "slv1")
    return AudioPreprocessorConfig::Create(16000, 1, 320, 160, 512, 1.0, 0.0, 128, 0.0, 8000.0, 1e-3, false, true, true, false,
                                           true, AudioPreprocessorConfig::FftPaddingType::kCenter);
  if (name == "usm_slaney" || name == "usm_slaney_power") {
    AudioPreprocessorConfig c = AudioPreprocessorConfig::CreateDefaultUsmConfig();
    c.SetSlaneyMel(true);
    c.SetPowerSpectrum(name == "usm_slaney_power");
    return c;
  }
  std::fprintf(stderr, "unknown config %s\n", name.c_str());
  std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return 1;
  std::string cmd = argv[1];
  if (cmd == "decode" && argc == 5) {
    std::vector<char> bytes = ReadFile(argv[3]);
    std::vector<float> pcm;
    int r = DecodeAudio(bytes, 1, std::atoi(argv[2]), pcm);
    if (r != MA_SUCCESS) { std::printf("error %d\n", r); return 0; }
    WriteFloats(argv[4], pcm);
    std::printf("%lld\n", GetDecodedFrameCount(bytes, 1, std::atoi(argv[2])));
    return 0;
  }
  if ((cmd == "kissfft" || cmd == "pffft") && argc == 5) {
    int n = std::atoi(argv[2]);
    std::vector<float> spectrograms;
    auto frames = SplitFrames(ReadFloats(argv[3]), n);
    if (cmd == "kissfft") KissPower(n, frames, spectrograms);
    else PffftPower(n, frames, spectrograms);
    WriteFloats(argv[4], spectrograms);
    return 0;
  }
  if (cmd == "mel" && argc == 6) {
    AudioPreprocessorConfig config = ConfigByName(argv[2]);
    std::vector<float> pcm = ReadFloats(argv[4]);
    // The fresh-state framing of the preprocessors' constructors.
    std::vector<float> input_queue;
    int samples_to_next_step = config.GetFrameLength();
    if (config.GetSemicausalPadding()) {
      samples_to_next_step = config.GetFrameLength() - config.GetHopLength();
      input_queue.resize(config.GetHopLength(), 0.0f);
    }
    auto windows = litert::support::GetWindowedSignalsForFft(config, pcm, input_queue, samples_to_next_step);
    Check(windows.status());
    std::vector<float> spectrograms;
    if (std::string(argv[3]) == "kiss") KissPower(config.GetFftLength(), *windows, spectrograms);
    else PffftPower(config.GetFftLength(), *windows, spectrograms);
    litert::support::MelFilterbank filterbank;
    if (config.GetSlaneyMel()) {
      Check(filterbank.InitializeSlaney(config.GetFftBins(), config.GetSampleRateHz(), config.GetNumMelBins(), config.GetMelLowHz(),
                                        config.GetMelHighHz(), config.GetPowerSpectrum()));
    } else {
      Check(filterbank.Initialize(config.GetFftBins(), config.GetSampleRateHz(), config.GetNumMelBins(), config.GetMelLowHz(),
                                  config.GetMelHighHz()));
    }
    std::vector<float> log_mel;
    Check(litert::support::ToLogMelSpectrogram(config, filterbank, spectrograms, log_mel));
    WriteFloats(argv[5], log_mel);
    return 0;
  }
  std::fprintf(stderr, "bad command\n");
  return 1;
}
