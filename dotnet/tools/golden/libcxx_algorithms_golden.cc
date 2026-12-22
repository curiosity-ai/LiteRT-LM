// Records libc++'s std::sort, std::nth_element and heap algorithms on tie-heavy inputs, for the C# port in
// src/LiteRT.LM/Internal/LibcxxAlgorithms.cs (LiteRT-LM's released binaries use libc++). Inputs come from a portable
// LCG (LibcxxAlgorithmsTests reproduces it); comparators are lambdas, as upstream's are.
// Build (libc++ 18: apt-get install libc++-dev):
//   clang++ -O2 -std=c++17 -stdlib=libc++ libcxx_algorithms_golden.cc -o /tmp/libcxx_golden
//   /tmp/libcxx_golden > ../../tests/golden/std/libcxx_algorithms.json
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

static uint32_t state = 2024;
static uint32_t Next() {
  state = state * 1664525u + 1013904223u;
  return state >> 8;
}

static void PrintInts(const char* name, const std::vector<int>& v, bool comma) {
  std::printf("\"%s\":[", name);
  for (size_t i = 0; i < v.size(); ++i) std::printf("%s%d", i ? "," : "", v[i]);
  std::printf("]%s", comma ? "," : "");
}

int main() {
  const int sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 23, 24, 25, 31, 64, 100, 128, 129, 200, 300, 1000, 2000};
  const int ranges[] = {2, 5, 50, 1000000};
  std::printf("{\"cases\":[");
  bool first_case = true;
  for (int n : sizes) {
    for (int range : ranges) {
      std::vector<int> values(n);
      for (int& v : values) v = static_cast<int>(Next() % static_cast<uint32_t>(range));
      int k = static_cast<int>(Next() % static_cast<uint32_t>(n + 1));
      // Descending by value, like upstream's index sorts (ties left to the algorithm).
      auto desc = [&values](int a, int b) { return values[a] > values[b]; };
      std::vector<int> sorted(n);
      std::iota(sorted.begin(), sorted.end(), 0);
      std::sort(sorted.begin(), sorted.end(), desc);
      std::vector<int> nth(n);
      std::iota(nth.begin(), nth.end(), 0);
      std::nth_element(nth.begin(), nth.begin() + k, nth.end(), desc);
      // TopKTokenIds' min-heap: keep the k largest, then sort them.
      std::vector<int> heap;
      int hk = std::max(1, k);
      auto min_heap = [&values](int a, int b) { return values[a] > values[b]; };
      for (int i = 0; i < n; ++i) {
        if (static_cast<int>(heap.size()) < hk) {
          heap.push_back(i);
          if (static_cast<int>(heap.size()) == hk) std::make_heap(heap.begin(), heap.end(), min_heap);
        } else if (values[i] > values[heap.front()]) {
          std::pop_heap(heap.begin(), heap.end(), min_heap);
          heap.back() = i;
          std::push_heap(heap.begin(), heap.end(), min_heap);
        }
      }
      if (static_cast<int>(heap.size()) < hk) std::make_heap(heap.begin(), heap.end(), min_heap);
      std::vector<int> heap_state = heap;
      std::sort_heap(heap.begin(), heap.end(), min_heap);
      std::printf("%s{\"n\":%d,\"range\":%d,\"k\":%d,", first_case ? "" : ",", n, range, k);
      PrintInts("sorted", sorted, true);
      PrintInts("nth", nth, true);
      PrintInts("heap", heap_state, true);
      PrintInts("sort_heap", heap, false);
      std::printf("}");
      first_case = false;
    }
  }
  std::printf("]}\n");
  return 0;
}
