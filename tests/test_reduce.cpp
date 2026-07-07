#include "../src/reduce.hpp"
#include <cmath>
#include <cstdio>
#include <vector>
using namespace redu;

static int fails = 0;
#define CHECK(c) do{ if(!(c)){ printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } }while(0)

int main() {
  // tiny exact case: a=[1,2,3], b=[1,1,1] -> sum = 6, exact in every precision
  {
    std::vector<float> a = {1, 2, 3}, b = {1, 1, 1};
    CHECK(std::abs(reduce_double(a.data(), b.data(), 3) - 6.0) < 1e-12);
    CHECK(std::abs(reduce_fp32(a.data(), b.data(), 3) - 6.0f) < 1e-6f);
    CHECK(std::abs((float)reduce_fp16_naive(a.data(), b.data(), 3) - 6.0f) < 1e-3f);
    CHECK(std::abs((float)reduce_fp16_pairwise(a.data(), b.data(), 3) - 6.0f) < 1e-3f);
    CHECK(std::abs((float)reduce_fp16_kahan(a.data(), b.data(), 3) - 6.0f) < 1e-3f);
  }
  // mechanism: fp16 naive sum of 4096 ones stalls at 2048 (fp16 gap > 1 past 2048)
  {
    std::vector<float> a(4096, 1.0f), b(4096, 1.0f);
    float naive = (float)reduce_fp16_naive(a.data(), b.data(), 4096);
    CHECK(std::abs(naive - 2048.0f) < 0.5f);                 // stalls
    CHECK(std::abs(reduce_fp32(a.data(), b.data(), 4096) - 4096.0f) < 1e-3f);  // fp32 exact
    // pairwise recovers: partial sums stay small enough to keep adding
    float pw = (float)reduce_fp16_pairwise(a.data(), b.data(), 4096);
    CHECK(pw > 3500.0f);                                     // far past the 2048 stall
  }
  // fp32 and double agree on a random same-sign case
  {
    std::vector<float> a, b;
    gen_inputs(a, b, 8192, 12345u, /*same_sign=*/true);
    double oracle = reduce_double(a.data(), b.data(), 8192);
    float f32 = reduce_fp32(a.data(), b.data(), 8192);
    CHECK(std::abs((double)f32 - oracle) / std::abs(oracle) < 1e-3);
    // naive fp16 is much worse than kahan fp16 on this hard case
    double e_naive = std::abs((double)(float)reduce_fp16_naive(a.data(), b.data(), 8192) - oracle) / std::abs(oracle);
    double e_kahan = std::abs((double)(float)reduce_fp16_kahan(a.data(), b.data(), 8192) - oracle) / std::abs(oracle);
    CHECK(e_kahan * 10.0 < e_naive);                         // kahan >= 10x better
  }
  // generator determinism: same seed -> same inputs
  {
    std::vector<float> a1, b1, a2, b2;
    gen_inputs(a1, b1, 256, 7u, false);
    gen_inputs(a2, b2, 256, 7u, false);
    bool same = (a1 == a2) && (b1 == b2);
    CHECK(same);
  }
  if (fails) { printf("%d CHECK(s) failed\n", fails); return 1; }
  printf("all reduce unit tests passed\n");
  return 0;
}
