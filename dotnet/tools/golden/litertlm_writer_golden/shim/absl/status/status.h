#pragma once
#include <string>
#include <string_view>
namespace absl {
enum class StatusCode { kOk = 0, kInvalidArgument = 3, kFailedPrecondition = 9, kInternal = 13, kUnknown = 2 };
class Status { public: Status() = default; Status(StatusCode c, std::string m) : c_(c), m_(std::move(m)) {}
  bool ok() const { return c_ == StatusCode::kOk; } StatusCode code() const { return c_; } const std::string& message() const { return m_; }
 private: StatusCode c_ = StatusCode::kOk; std::string m_; };
inline Status OkStatus() { return Status(); }
inline Status InvalidArgumentError(std::string_view m) { return Status(StatusCode::kInvalidArgument, std::string(m)); }
inline Status FailedPreconditionError(std::string_view m) { return Status(StatusCode::kFailedPrecondition, std::string(m)); }
inline Status InternalError(std::string_view m) { return Status(StatusCode::kInternal, std::string(m)); }
}
