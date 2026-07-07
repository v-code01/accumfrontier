#include "reduce.hpp"

#include <cmath>

namespace redu {

namespace {

// xorshift32; returns a float in (0, 1].
struct Rng {
  uint32_t s;
  explicit Rng(uint32_t seed) : s(seed ? seed : 0x9e3779b9u) {}
  uint32_t u32() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
  }
  double unit() {  // (0, 1]
    return (static_cast<double>(u32()) + 1.0) / 4294967296.0;
  }
};

// round a value to IEEE binary16 and back, so all methods share input rounding.
float to_fp16_repr(double v) {
  return static_cast<float>(static_cast<_Float16>(v));
}

}  // namespace

void gen_inputs(std::vector<float>& a, std::vector<float>& b, int n, uint32_t seed, bool same_sign) {
  a.resize(static_cast<size_t>(n));
  b.resize(static_cast<size_t>(n));
  Rng rng(seed);
  for (int i = 0; i < n; ++i) {
    // Box-Muller: two independent standard normals per iteration.
    double u1 = rng.unit(), u2 = rng.unit();
    double r = std::sqrt(-2.0 * std::log(u1));
    double za = r * std::cos(2.0 * M_PI * u2);
    double zb = r * std::sin(2.0 * M_PI * u2);
    if (same_sign) {
      za = std::abs(za);
      zb = std::abs(zb);
    }
    a[static_cast<size_t>(i)] = to_fp16_repr(za);
    b[static_cast<size_t>(i)] = to_fp16_repr(zb);
  }
}

double reduce_double(const float* a, const float* b, int n) {
  double acc = 0.0;
  for (int i = 0; i < n; ++i)
    acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  return acc;
}

float reduce_fp32(const float* a, const float* b, int n) {
  float acc = 0.0f;
  for (int i = 0; i < n; ++i) acc += a[i] * b[i];
  return acc;
}

_Float16 reduce_fp16_naive(const float* a, const float* b, int n) {
  _Float16 acc = 0;
  for (int i = 0; i < n; ++i) {
    _Float16 p = static_cast<_Float16>(a[i]) * static_cast<_Float16>(b[i]);
    acc = acc + p;
  }
  return acc;
}

_Float16 reduce_fp16_pairwise(const float* a, const float* b, int n) {
  if (n <= 0) return static_cast<_Float16>(0);
  std::vector<_Float16> p(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i)
    p[static_cast<size_t>(i)] = static_cast<_Float16>(a[i]) * static_cast<_Float16>(b[i]);
  // iterative pairwise (tree) reduction, each add in fp16
  int len = n;
  while (len > 1) {
    int half = (len + 1) / 2;
    for (int i = 0; i < len / 2; ++i)
      p[static_cast<size_t>(i)] = p[static_cast<size_t>(2 * i)] + p[static_cast<size_t>(2 * i + 1)];
    if (len & 1) p[static_cast<size_t>(half - 1)] = p[static_cast<size_t>(len - 1)];
    len = half;
  }
  return p[0];
}

_Float16 reduce_fp16_kahan(const float* a, const float* b, int n) {
  _Float16 acc = 0;
  _Float16 c = 0;  // running compensation for lost low-order bits
  for (int i = 0; i < n; ++i) {
    _Float16 p = static_cast<_Float16>(a[i]) * static_cast<_Float16>(b[i]);
    _Float16 y = p - c;
    _Float16 t = acc + y;
    c = (t - acc) - y;
    acc = t;
  }
  return acc;
}

}  // namespace redu
