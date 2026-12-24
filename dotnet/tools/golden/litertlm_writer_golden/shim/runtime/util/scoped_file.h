#pragma once
#include <fcntl.h>
#include <unistd.h>
#include <string>
namespace litert::lm {
class ScopedFile { public:
  ScopedFile() = default; explicit ScopedFile(int fd) : fd_(fd) {}
  ScopedFile(ScopedFile&& o) noexcept : fd_(o.fd_) { o.fd_ = -1; }
  ~ScopedFile() { if (fd_ >= 0) ::close(fd_); }
  static ScopedFile OpenWritable(const std::string& p) { return ScopedFile(::open(p.c_str(), O_RDWR | O_CREAT, 0644)); }
  bool IsValid() const { return fd_ >= 0; } int file() const { return fd_; }
 private: int fd_ = -1; };
}
