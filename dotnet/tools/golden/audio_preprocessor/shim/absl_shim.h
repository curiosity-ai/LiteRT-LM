// Minimal stand-ins for the parts of Abseil / LiteRT that support/preprocessor/{audio_preprocessor_utils,mel_filterbank}.cc
// use, so that the golden harness can compile those upstream files unmodified without building Abseil.
#ifndef AUDIO_GOLDEN_ABSL_SHIM_H_
#define AUDIO_GOLDEN_ABSL_SHIM_H_
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace absl {
enum class StatusCode { kOk = 0, kInvalidArgument = 3, kFailedPrecondition = 9, kUnimplemented = 12, kInternal = 13 };
class Status {
 public:
  Status() = default;
  Status(StatusCode code, std::string message) : code_(code), message_(std::move(message)) {}
  bool ok() const { return code_ == StatusCode::kOk; }
  StatusCode code() const { return code_; }
  const std::string& message() const { return message_; }
 private:
  StatusCode code_ = StatusCode::kOk;
  std::string message_;
};
inline Status OkStatus() { return Status(); }
inline Status InvalidArgumentError(std::string m) { return Status(StatusCode::kInvalidArgument, std::move(m)); }
inline Status InternalError(std::string m) { return Status(StatusCode::kInternal, std::move(m)); }
inline Status FailedPreconditionError(std::string m) { return Status(StatusCode::kFailedPrecondition, std::move(m)); }
inline Status UnimplementedError(std::string m) { return Status(StatusCode::kUnimplemented, std::move(m)); }
inline std::ostream& operator<<(std::ostream& os, const Status& s) { return os << s.message(); }

template <typename T>
class StatusOr {
 public:
  StatusOr(const Status& s) : status_(s) {}
  StatusOr(T v) : value_(std::move(v)) {}
  bool ok() const { return status_.ok(); }
  const Status& status() const { return status_; }
  T& operator*() { return value_; }
  const T& operator*() const { return value_; }
  T* operator->() { return &value_; }
 private:
  Status status_;
  T value_{};
};

template <typename... Args>
std::string StrCat(const Args&... args) {
  std::ostringstream os;
  (os << ... << args);
  return os.str();
}

template <typename T>
class Span {
 public:
  Span() = default;
  Span(T* data, size_t size) : data_(data), size_(size) {}
  template <typename U>
  Span(const Span<U>& o) : data_(o.data()), size_(o.size()) {}
  template <typename U>
  Span(const std::vector<U>& v) : data_(v.data()), size_(v.size()) {}
  template <typename U>
  Span(std::vector<U>& v) : data_(v.data()), size_(v.size()) {}
  T* data() const { return data_; }
  size_t size() const { return size_; }
  bool empty() const { return size_ == 0; }
  T& operator[](size_t i) const { return data_[i]; }
  T* begin() const { return data_; }
  T* end() const { return data_ + size_; }
  Span subspan(size_t pos, size_t len) const { return Span(data_ + pos, std::min(len, size_ - pos)); }
 private:
  T* data_ = nullptr;
  size_t size_ = 0;
};
template <typename T>
Span<T> MakeSpan(std::vector<T>& v) { return Span<T>(v.data(), v.size()); }
template <typename T>
Span<const T> MakeConstSpan(const std::vector<T>& v) { return Span<const T>(v.data(), v.size()); }

template <typename F>
using FunctionRef = std::function<F>;

template <typename C, typename O, typename F>
O c_transform(const C& c, O out, F f) { return std::transform(c.begin(), c.end(), out, f); }

struct NullLog {
  template <typename T>
  NullLog& operator<<(const T&) { return *this; }
};
}  // namespace absl

#define ABSL_LOG(severity) ::absl::NullLog()
#define ABSL_RETURN_IF_ERROR(expr) \
  do { auto _s = (expr); if (!_s.ok()) return _s; } while (0)
#define AUDIO_GOLDEN_CONCAT_INNER(a, b) a##b
#define AUDIO_GOLDEN_CONCAT(a, b) AUDIO_GOLDEN_CONCAT_INNER(a, b)
#define ABSL_ASSIGN_OR_RETURN(lhs, expr) \
  auto AUDIO_GOLDEN_CONCAT(_so_, __LINE__) = (expr); \
  if (!AUDIO_GOLDEN_CONCAT(_so_, __LINE__).ok()) return AUDIO_GOLDEN_CONCAT(_so_, __LINE__).status(); \
  lhs = std::move(*AUDIO_GOLDEN_CONCAT(_so_, __LINE__))
#define LITERT_RETURN_IF_ERROR(expr) ABSL_RETURN_IF_ERROR(expr)
#define LITERT_ASSIGN_OR_RETURN(lhs, expr) ABSL_ASSIGN_OR_RETURN(lhs, expr)

namespace litert {
using Dimensions = std::vector<int32_t>;
}  // namespace litert
#endif  // AUDIO_GOLDEN_ABSL_SHIM_H_
