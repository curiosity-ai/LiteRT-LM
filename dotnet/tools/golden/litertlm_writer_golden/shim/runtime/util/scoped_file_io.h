#pragma once
#include <cstdint>
#include <unistd.h>
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "runtime/util/scoped_file.h"
namespace litert::lm {
inline absl::Status WriteFileAt(const ScopedFile& f, uint64_t off, absl::string_view d) {
  while (!d.empty()) { ssize_t n = ::pwrite(f.file(), d.data(), d.size(), off); if (n <= 0) return absl::InternalError("write"); d.remove_prefix(n); off += n; }
  return absl::OkStatus(); }
inline absl::Status ResizeFile(const ScopedFile& f, uint64_t s) { return ::ftruncate(f.file(), s) == 0 ? absl::OkStatus() : absl::InternalError("resize"); }
}
