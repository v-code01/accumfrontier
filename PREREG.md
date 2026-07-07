# Pre-registration: accumfrontier

Committed to git BEFORE the sweep is run. Not edited afterward.

## What is measured

A length-N reduction `sum_i a[i]*b[i]` computed five ways on identical
fp16-rounded inputs, so the only variable is accumulation precision:
fp16-naive (`_Float16` accumulator), fp32-naive (`float`), fp16-pairwise (tree
summation), fp16-kahan (compensated), and double (oracle). Metric: relative error
vs the double oracle. Swept over N in {128, 1536, 8960, 151936} (attention
head_dim, hidden, FFN intermediate, vocab) and two sign regimes: random-sign
(`~N(0,1)`) and same-sign (`|N(0,1)|`). Many fixed-seed trials per cell; report
median relative error and min/max.

## Predictions

**P1 - fp16 accumulation breaks within inference sizes.** fp16-naive median
relative error rises with N; for same-sign inputs it exceeds 1% before N=1536 and
is severe (order 10% or more) by N=151936. *Falsifier:* fp16-naive same-sign
median relative error at N=151936 is below 1%.

**P2 - fp32 accumulation is enough.** fp32-naive median relative error stays below
1e-3 at every tested N up to 151936, in both regimes. *Falsifier:* fp32-naive
median relative error exceeds 1e-3 at any tested N.

**P3 - a better algorithm rescues fp16.** fp16-pairwise and fp16-kahan cut the
error by at least 10x versus fp16-naive at N=151936 (Kahan approaching fp32).
*Falsifier:* neither pairwise nor Kahan beats fp16-naive by 10x at N=151936.

**P4 - it is a magnitude effect.** same-sign fp16-naive error is far larger than
random-sign at matched N, because the growing running-sum magnitude makes the
fp16 gap swallow small addends, not because individual products are less accurate.
*Falsifier:* same-sign fp16-naive error is not larger than random-sign at
N=151936.

## Commitment

P1 (fp16 accumulation breaks at inference-scale reductions) and P4 (the cause is
running-sum magnitude, not per-element error) are the headline. Results are
reported as-is, including any falsified prediction.
