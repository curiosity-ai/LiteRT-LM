#pragma once
#include <optional>
#include "absl/status/status.h"
namespace absl {
template <typename T> class StatusOr { public:
  StatusOr(T v) : v_(std::move(v)) {} StatusOr(Status s) : s_(std::move(s)) {}
  bool ok() const { return s_.ok(); } const Status& status() const { return s_; } T& operator*() { return *v_; } T* operator->() { return &*v_; }
 private: Status s_; std::optional<T> v_; };
}
