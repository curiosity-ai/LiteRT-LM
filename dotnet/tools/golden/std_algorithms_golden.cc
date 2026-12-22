// Records libstdc++'s std::sort and std::nth_element results (descending by value, many ties) so that the C#
// ports in src/LiteRT.LM/Internal/StdAlgorithms.cs can be checked against them.
// Build: g++ -O2 -std=c++17 -o /tmp/std_golden std_algorithms_golden.cc && /tmp/std_golden > std_algorithms.json
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

static void PrintVec(const std::vector<int>& v) {
  printf("[");
  for (size_t i = 0; i < v.size(); ++i) printf(i ? ",%d" : "%d", v[i]);
  printf("]");
}

int main() {
  std::mt19937 gen(20261222);
  printf("{\"cases\":[\n");
  bool first = true;
  for (int n : {1, 2, 3, 5, 16, 17, 33, 100, 257, 1000, 5000}) {
    for (int distinct : {1, 3, 50, 1000000}) {
      std::uniform_int_distribution<int> value(0, distinct - 1);
      std::vector<int> values(n);
      for (int& x : values) x = value(gen);
      auto desc = [&](int a, int b) { return values[a] > values[b]; };
      std::vector<int> sorted(n);
      std::iota(sorted.begin(), sorted.end(), 0);
      std::sort(sorted.begin(), sorted.end(), desc);
      for (int k : {0, 1, n / 3, n - 1, n}) {
        if (k < 0 || k > n) continue;
        std::vector<int> nth(n);
        std::iota(nth.begin(), nth.end(), 0);
        std::nth_element(nth.begin(), nth.begin() + k, nth.end(), desc);
        printf(first ? "" : ",\n");
        first = false;
        printf("{\"values\":");
        PrintVec(values);
        printf(",\"k\":%d,\"sorted\":", k);
        PrintVec(sorted);
        printf(",\"nth\":");
        PrintVec(nth);
        printf("}");
      }
    }
  }
  printf("\n]}\n");
}
