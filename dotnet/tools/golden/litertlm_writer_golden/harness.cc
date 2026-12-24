// Runs upstream's LitertlmWriter (schema/core/litertlm_writer.cc, unmodified) on fixed cases.
#include <cstdio>
#include <string>
#include <vector>
#include "schema/core/litertlm_writer.h"
using namespace litert::lm;
using namespace litert::lm::schema;
#define CHECK(e) do { auto _s = (e); if (!_s.ok()) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, _s.message().c_str()); return 1; } } while (0)
struct Sec { AnySectionDataType t; std::vector<LitertlmWriter::StringItem> items; std::vector<std::string> chunks; std::vector<uint64_t> align_after; uint64_t finish_align; };
int Write(const std::string& path, const std::vector<Sec>& secs, std::vector<LitertlmWriter::StringItem> sys) {
  ScopedFile f = ScopedFile::OpenWritable(path);
  auto w = LitertlmWriter::Create(f); CHECK(w.status());
  for (const auto& s : secs) {
    auto sec = w->BeginSection(s.t, s.items); CHECK(sec.status());
    for (size_t i = 0; i < s.chunks.size(); ++i) { CHECK(sec->Append(s.chunks[i])); if (i < s.align_after.size() && s.align_after[i]) CHECK(sec->AlignTo(s.align_after[i])); }
    CHECK(sec->Finish(s.finish_align));
  }
  CHECK(w->Finish(sys));
  return 0;
}
int main(int argc, char** argv) {
  std::string d = argv[1];
  int r = 0;
  r |= Write(d + "/two_sections.litertlm", {{AnySectionDataType_GenericBinaryData, {{"name", "first"}}, {"hello ", "world"}, {}, 1},
                                           {AnySectionDataType_GenericBinaryData, {{"name", "second"}}, {"!"}, {}, 1}}, {});
  r |= Write(d + "/metadata.litertlm", {{AnySectionDataType_GenericBinaryData, {{"name", "payload"}, {"kind", "test"}}, {"payload bytes"}, {}, 1}},
             {{"producer", "litertlm_writer_test"}});
  r |= Write(d + "/blocks.litertlm", {{AnySectionDataType_GenericBinaryData, {}, {"a"}, {}, 1},
                                     {AnySectionDataType_GenericBinaryData, {}, {std::string(16384, 'b')}, {}, 1},
                                     {AnySectionDataType_GenericBinaryData, {}, {"c"}, {}, 1}}, {});
  r |= Write(d + "/aligned.litertlm", {{AnySectionDataType_GenericBinaryData, {}, {"abc", "de"}, {8}, 1},
                                      {AnySectionDataType_TFLiteModel, {{"model_type", "tf_lite_prefill_decode"}}, {"xyz"}, {}, 64}}, {});
  r |= Write(d + "/no_sections.litertlm", {}, {});
  r |= Write(d + "/empty_last.litertlm", {{AnySectionDataType_GenericBinaryData, {{"name", "empty"}}, {}, {}, 1}}, {});
  r |= Write(d + "/mixed.litertlm",
             {{AnySectionDataType_SP_Tokenizer, {{"model_type", "tf_lite_prefill_decode"}, {"vocab_size", "10000"}}, {"sp model bytes"}, {}, 1},
              {AnySectionDataType_TFLiteModel, {{"model_type", "tf_lite_embedder"}, {"backend_constraint", "cpu"}, {"name", "x"}}, {std::string(40000, 'm')}, {}, 16},
              {AnySectionDataType_LlmMetadataProto, {}, {std::string("\x08\x7b", 2)}, {}, 1},
              {AnySectionDataType_TFLiteWeights, {{"model_type", "tf_lite_embedder"}, {"name", "x"}}, {"w1", "w2"}, {64}, 4096},
              {AnySectionDataType_HF_Tokenizer_Zlib, {{"name", "x"}}, {"zz"}, {}, 1}},
             {{"Authors", "The ODML Authors"}, {"uuid", "my-uuid"}, {"name", "x"}, {"empty", ""}});
  return r;
}
