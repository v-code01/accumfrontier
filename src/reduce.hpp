#pragma once
#include <cstdint>
#include <vector>

// A length-N reduction sum_i a[i]*b[i], computed at several accumulator
// precisions on identical fp16-rounded inputs. The double version is the oracle.
// Used to measure where fp16 accumulation error grows and what recovers it.
namespace redu {

// Fill a,b with fp16-representable values (rounded to _Float16 and back) from a
// fixed-seed xorshift PRNG. ~N(0,1) via Box-Muller; |N(0,1)| when same_sign.
void gen_inputs(std::vector<float>& a, std::vector<float>& b, int n, uint32_t seed, bool same_sign);

double reduce_double(const float* a, const float* b, int n);        // oracle
float reduce_fp32(const float* a, const float* b, int n);           // float accumulator
_Float16 reduce_fp16_naive(const float* a, const float* b, int n);  // fp16 acc + products
_Float16 reduce_fp16_pairwise(const float* a, const float* b, int n);  // tree summation
_Float16 reduce_fp16_kahan(const float* a, const float* b, int n);  // compensated fp16

}  // namespace redu
