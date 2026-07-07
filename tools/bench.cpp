// accumfrontier sweep: for each reduction length N (real inference sizes), each
// sign regime, and each accumulation method, compute the relative error of the
// reduction vs a double-precision oracle over many fixed-seed trials, and print
// the median and min/max. Machine-readable lines (parsed by tools/verify.py):
//   N <n> regime <random|same> method <name> median_relerr <v> min <v> max <v>
#include "../src/reduce.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace redu;

namespace {

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

double relerr(double got, double oracle) {
  double den = std::abs(oracle);
  if (den < 1e-30) den = 1e-30;
  return std::abs(got - oracle) / den;
}

void run_cell(int n, bool same_sign, const char* regime) {
  const int trials = 64;
  std::vector<double> e_naive, e_pair, e_kahan, e_fp32;
  e_naive.reserve(trials);
  e_pair.reserve(trials);
  e_kahan.reserve(trials);
  e_fp32.reserve(trials);
  std::vector<float> a, b;
  for (int t = 0; t < trials; ++t) {
    uint32_t seed = 0x1000u + static_cast<uint32_t>(t) * 2654435761u + static_cast<uint32_t>(n);
    gen_inputs(a, b, n, seed, same_sign);
    double oracle = reduce_double(a.data(), b.data(), n);
    e_fp32.push_back(relerr(static_cast<double>(reduce_fp32(a.data(), b.data(), n)), oracle));
    e_naive.push_back(relerr(static_cast<double>(static_cast<float>(reduce_fp16_naive(a.data(), b.data(), n))), oracle));
    e_pair.push_back(relerr(static_cast<double>(static_cast<float>(reduce_fp16_pairwise(a.data(), b.data(), n))), oracle));
    e_kahan.push_back(relerr(static_cast<double>(static_cast<float>(reduce_fp16_kahan(a.data(), b.data(), n))), oracle));
  }
  struct M { const char* name; std::vector<double>* e; };
  M methods[] = {
      {"fp16_naive", &e_naive}, {"fp16_pairwise", &e_pair},
      {"fp16_kahan", &e_kahan}, {"fp32_naive", &e_fp32},
  };
  for (const auto& m : methods) {
    double med = median(*m.e);
    double mn = *std::min_element(m.e->begin(), m.e->end());
    double mx = *std::max_element(m.e->begin(), m.e->end());
    printf("N %d regime %s method %s median_relerr %.6e min %.6e max %.6e\n",
           n, regime, m.name, med, mn, mx);
  }
}

}  // namespace

int main() {
  const int Ns[] = {128, 1536, 8960, 151936};  // head_dim, hidden, ffn, vocab
  for (int n : Ns) run_cell(n, /*same_sign=*/false, "random");
  for (int n : Ns) run_cell(n, /*same_sign=*/true, "same");
  return 0;
}
