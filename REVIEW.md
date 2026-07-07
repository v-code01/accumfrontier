# Adversarial review: accumfrontier

A skeptic's pass over the claims, and why each survives.

## "Everyone already knows to accumulate in fp32 - this measures folklore."
The rule is folklore; the frontier is not. "Accumulate in fp32" does not tell you
that a fp16 accumulator hits 1% error by the hidden dimension and 85% at vocab,
that the cause is running-sum magnitude rather than per-element rounding, that
pairwise/Kahan recover most of the gap where the sum is representable, or that at
vocab scale fp16 additionally runs out of *range*. A quantified, mechanism-level,
reproducible frontier across the exact reduction sizes a model uses is the
contribution, not the one-line rule.

## "fp16 arithmetic in C++ might secretly promote to float, faking the result."
Two defenses. The unit test pins the mechanism: a fp16 sum of 4096 ones must
equal 2048, which only happens under true binary16 accumulation (float promotion
would give 4096). And the independent verifier reproduces the entire frontier in
NumPy `float16` - a completely separate IEEE binary16 implementation - matching
the C++ numbers (e.g. same-sign N=8960: 0.232 NumPy vs 0.233 C++). A promotion bug
would have to exist identically in two languages.

## "The same-sign regime is a strawman - real dot products have mixed signs."
Both regimes are reported, and the random-sign column alone already shows fp16
breaking (1.2e-3 -> 3.4e-2 as N grows). Same-sign is not a strawman: it is exactly
the softmax denominator (a sum of positive `exp` values over the vocabulary) and
any all-positive accumulation. Contrasting the two is what isolates the mechanism
as magnitude, not per-element error - the products are identically accurate in
both.

## "You predicted P3 (algorithm rescues fp16) but pairwise/Kahan overflow at vocab."
Reported honestly and turned into a finding. P3 was pre-registered on the value
being representable, and holds everywhere it is: 44x-96x at random-sign vocab,
1235x at same-sign N=8960. At same-sign vocab the *true* sum exceeds fp16's max, a
range failure distinct from precision, which we flag as an unpredicted second wall
(finding 5) rather than quietly dropping. The magnitude-preserving algorithms
overflow precisely because they are faithful; naive only "survives" by stalling
below the overflow with an 85%-wrong answer. That contrast is informative.

## "Relative error against a double oracle - is double actually exact here?"
Double is not exact, but it is ~7 orders of magnitude more precise than fp16 and
~4 than fp32 for these N, so it is a valid ground truth for measuring fp16/fp32
error to the two significant figures reported. The fp32 column (< 8e-6) also
bounds the oracle's own adequacy: if double were the limiting factor, fp32 could
not sit that far below it.

## "64 trials is small / the numbers are cherry-picked."
The sweep is deterministic (fixed seeds), so `frontier.md` reproduces
byte-for-byte and nothing is cherry-picked - every cell is the median of 64 fixed
trials and the raw min/max are emitted alongside. The effects are orders of
magnitude (fp16 0.85 vs fp32 8e-6), far larger than any trial-count sensitivity.

## Pre-registration honesty
All four predictions were committed before the sweep and all held; the range wall
is explicitly labeled as discovered, not predicted. Results, including the
inf/nan cells, are reported as-is.
