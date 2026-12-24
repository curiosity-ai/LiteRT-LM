#pragma once
#include <sstream>
#include <string>
namespace absl {
template <typename... A> std::string StrCat(const A&... a) { std::ostringstream s; (s << ... << a); return s.str(); }
}
