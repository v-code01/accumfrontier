# accumfrontier: where fp16 accumulation breaks, and why

Every hot reduction in inference is a sum of many terms: a matmul row is a dot
product over `hidden`, an attention score is a dot product over `head_dim`, the
softmax denominator is a sum over `vocab`. The accumulator's precision is a real
choice - fp16 halves the bytes and bandwidth, but a fp16 *accumulator* drops low
bits as the running sum grows. The folk rule is "accumulate in fp32." This maps
the actual error frontier behind that rule: how fast fp16 accumulation error
grows with the reduction length N, whether fp32 is really enough at vocab scale,
whether a smarter summation rescues fp16, and whether the damage is a magnitude
effect or a per-element one. Everything is measured against a double-precision
oracle on identical fp16-rounded inputs, so the dominant variable is the
accumulation (the fp16 methods also round each product to fp16 - a fixed
~3e-4 floor - but the error's growth with N is the accumulation).

The mechanism in one line: a fp16 sum of 4096 ones stalls at **2048**, because
past 2048 the gap between adjacent fp16 numbers exceeds 1 and every `+1` rounds
away. This quantifies that across the reduction sizes a real model uses.

## Pre-registration

Four predictions were committed to git (`PREREG.md`) before the sweep: (P1) fp16
accumulation breaks within inference sizes; (P2) fp32 is enough; (P3) a better
summation algorithm rescues fp16; (P4) it is a magnitude effect (same-sign far
worse than random-sign). **P1, P2, P4 held; P3 held wherever the sum is
fp16-representable** (the one non-representable cell failed instead by a distinct,
newly discovered range wall - see finding 5). The sweep exposed that second
failure mode we did not predict.

## Results

Relative error of a length-N reduction vs a double oracle, median of 64 fixed-seed
trials (the sweep is deterministic - these numbers reproduce exactly). N =
attention head_dim / hidden / FFN intermediate / vocab for Qwen2.5-1.5B.

```
 random-sign N(0,1)          N=128     N=1536    N=8960    N=151936
   fp16 naive               1.2e-03   4.3e-03   9.1e-03   3.4e-02
   fp16 pairwise            4.2e-04   6.7e-04   6.7e-04   7.6e-04
   fp16 kahan               2.5e-04   3.0e-04   3.1e-04   3.5e-04
   fp32 naive               1.6e-07   6.0e-07   1.4e-06   7.0e-06

 same-sign |N(0,1)|          N=128     N=1536    N=8960    N=151936
   fp16 naive               7.5e-04   1.8e-02   2.3e-01   8.5e-01
   fp16 pairwise            2.8e-04   1.8e-04   3.1e-04   inf   (overflow)
   fp16 kahan               2.2e-04   1.0e-04   1.9e-04   nan   (overflow)
   fp32 naive               1.1e-07   4.1e-07   9.1e-07   8.0e-06
```

1. **fp16 accumulation breaks within inference sizes. (P1, held.)** Naive fp16
   error climbs with N in both regimes. For same-sign inputs it passes 1% by
   N=1536 (1.8e-2) and reaches **0.85** at vocab - the reduction is essentially
   meaningless. A fp16 accumulator is not safe for large reductions.

2. **fp32 is enough. (P2, held.)** Naive fp32 accumulation stays below **8e-6**
   everywhere, including the 151936-term vocab reduction - four-plus orders of
   magnitude better than naive fp16, and comfortably under any usable tolerance.
   This is the entire justification for the "accumulate in fp32" rule, measured.

3. **A smarter summation rescues fp16 - where the sum fits in fp16's range.
   (P3, held where representable.)** On the random-sign vocab reduction, pairwise
   summation cuts the error 44x (3.4e-2 -> 7.6e-4) and Kahan compensation cuts it
   96x (-> 3.5e-4). Kahan does not reach fp32 (7.0e-6, ~50x lower): rounding every
   *product* to fp16 is a fixed ~3e-4 floor that no fp16 summation can beat. At
   same-sign N=8960, Kahan is **1235x** better than naive. The naive accumulator's
   problem is the *order* of additions, not fp16 itself.

4. **It is a magnitude effect, not a per-element one. (P4, held.)** Same-sign is
   far worse than random-sign at every N (26x worse at N=8960: 0.23 vs 9.1e-3).
   With random signs the running sum stays near zero, so the fp16 gap stays small;
   with same signs the running sum grows with N, and once it is large the gap
   swallows each small addend. The products are equally accurate in both regimes -
   the difference is entirely the size of the number you are adding into.

5. **The second wall (discovered, not predicted): fp16 runs out of *range*, not
   just precision.** At same-sign vocab scale the true sum (~97000) exceeds the
   largest fp16 value (65504), so the well-behaved summations (pairwise, Kahan),
   which preserve magnitude, **overflow to inf/nan**. Naive fp16 "survives" only
   because it stalls far below the overflow (~15000) and returns a finite but
   0.85-wrong answer. This is exactly the fp16 softmax-denominator scenario (a sum
   of positive `exp` values over the vocabulary), and no fp16 summation algorithm
   escapes it - the fix is a wider accumulator, not a cleverer sum.

## The one-line finding

A fp16 accumulator loses a reduction to its own rounding once the running sum
grows - for a same-sign sum, error reaches 85% at vocab scale and passes 1% by
the hidden dimension - because the growing sum's fp16 gap swallows small addends;
fp32 accumulation (error < 1e-5 everywhere) or, within fp16's range, pairwise or
Kahan summation fixes the precision, but at vocab scale the sum also overflows
fp16's range entirely, so the real fix is a wider accumulator.

## Reproduce

```
./reproduce.sh     # build, unit-test, sweep, lint, and independently verify
```

`tools/verify.py` reproduces the frontier in a **different** fp16 implementation -
NumPy `float16` via `np.add.accumulate` - validating its own fp16 path against the
4096-ones-stall, then re-deriving the error growth, the fp32 bound, and the
same-vs-random gap independently of the C++ `_Float16` code. It also re-reads the
committed `frontier.md` and re-checks every pre-registered threshold. The sweep is
deterministic, so `frontier.md` reproduces byte-for-byte.

## Limitations and falsifiers

- One operation (a length-N reduction), IEEE binary16 vs binary32 vs binary64,
  single-threaded, Apple silicon. No bf16 (which trades mantissa for range and
  would move both walls), no SIMD reassociation, no GPU tensor-core accumulation.
- This measures *why* fp32 accumulation matters; it does not audit any engine.
  llama.cpp accumulates in fp32 on CPU - correctly, per these results.
- **Falsifier (did not fire):** had fp16-naive error stayed below 1% at vocab
  scale, or had fp32 error exceeded 1e-3 anywhere, the "accumulate in fp32" rule
  would be folklore without teeth. Instead fp16 reaches 0.85 and fp32 stays under
  1e-5.

Companion to studies of the softmax reduction and RoPE precision; this isolates
the summation. MIT licensed. The oracle is double precision; all comparisons are
exact. No LLM judgement.
