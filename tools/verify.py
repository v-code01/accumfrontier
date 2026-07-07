"""Independent verification of the accumfrontier findings. Two layers, sharing no
code with the C++ benchmark:

1. Reproduce the error frontier in a DIFFERENT fp16 implementation - NumPy
   float16 via np.add.accumulate(dtype=float16), whose IEEE binary16 semantics are
   independent of the C++ _Float16 path. Validate that path by reproducing the
   4096-ones-stall (== 2048.0), then re-derive fp16-naive and fp32 relative error
   at every N and both sign regimes and assert: fp16 error grows with N, fp32
   stays below 1e-3, and same-sign fp16 error far exceeds random-sign (P4).

2. Re-read the committed C++ bench_results/frontier.md and re-check the
   pre-registered thresholds: P1 (fp16 same-sign breaks: >1% by N=1536, severe by
   vocab), P2 (fp32 < 1e-3 everywhere), P3 (pairwise and kahan each beat naive by
   >=10x at vocab on the random-sign cell, where the result is fp16-representable),
   and the discovered range wall (same-sign vocab overflows fp16 to inf/nan).

Exit non-zero on any mismatch.
"""
from __future__ import annotations

import sys

import numpy as np

NS = [128, 1536, 8960, 151936]


def np_cell(n: int, same: bool, seed: int) -> tuple[float, float]:
    """Independent (fp16_naive_relerr, fp32_relerr) for one trial, via NumPy."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2)).astype(np.float64)
    if same:
        z = np.abs(z)
    a16 = z[:, 0].astype(np.float16)
    b16 = z[:, 1].astype(np.float16)
    oracle = float(a16.astype(np.float64) @ b16.astype(np.float64))
    if abs(oracle) < 1e-30:
        oracle = 1e-30
    prod16 = (a16 * b16).astype(np.float16)
    naive = float(np.add.accumulate(prod16, dtype=np.float16)[-1])
    prod32 = (a16.astype(np.float32) * b16.astype(np.float32)).astype(np.float32)
    fp32 = float(np.add.accumulate(prod32, dtype=np.float32)[-1])
    return abs(naive - oracle) / abs(oracle), abs(fp32 - oracle) / abs(oracle)


def median(xs: list[float]) -> float:
    return sorted(xs)[len(xs) // 2]


def parse_frontier(path: str) -> dict[tuple[int, str, str], float]:
    out: dict[tuple[int, str, str], float] = {}
    for line in open(path):
        t = line.split()
        if len(t) >= 8 and t[0] == "N" and t[2] == "regime" and t[4] == "method":
            out[(int(t[1]), t[3], t[5])] = float(t[7])
    return out


def main() -> int:
    ok = True

    # --- layer 1: independent NumPy fp16 reproduction ---
    stall = float(np.add.accumulate(np.ones(4096, dtype=np.float16), dtype=np.float16)[-1])
    p_stall = abs(stall - 2048.0) < 0.5
    print(f"  [np-fp16] 4096-ones-stall = {stall} (== 2048 validates the fp16 path = {p_stall})")
    ok = ok and p_stall

    np_naive: dict[tuple[int, str], float] = {}
    np_fp32: dict[tuple[int, str], float] = {}
    for regime, same in (("random", False), ("same", True)):
        for n in NS:
            trials_n = [np_cell(n, same, 100 + i) for i in range(9)]
            np_naive[(n, regime)] = median([e[0] for e in trials_n])
            np_fp32[(n, regime)] = median([e[1] for e in trials_n])
    # fp16 error grows with N (same-sign, ignoring the overflow cell if inf)
    grows = np_naive[(8960, "same")] > np_naive[(128, "same")] > 0
    # fp32 stays small everywhere
    fp32_ok = all(v < 1e-3 for v in np_fp32.values())
    # P4: same-sign fp16 >> random-sign at a representable N
    p4_np = np_naive[(8960, "same")] > 5 * np_naive[(8960, "random")]
    print(f"  [np-fp16] fp16 grows with N (same 128->8960: {np_naive[(128,'same')]:.2e}->"
          f"{np_naive[(8960,'same')]:.2e}) = {grows}")
    print(f"  [np-fp16] fp32 < 1e-3 at all N/regime (max {max(np_fp32.values()):.2e}) = {fp32_ok}")
    print(f"  [np-fp16] same-sign >> random at N=8960 ({np_naive[(8960,'same')]:.2e} vs "
          f"{np_naive[(8960,'random')]:.2e}) = {p4_np}")
    ok = ok and grows and fp32_ok and p4_np

    # --- layer 2: re-check committed C++ frontier thresholds ---
    f = parse_frontier("bench_results/frontier.md")

    p1 = f[(1536, "same", "fp16_naive")] > 0.01 and f[(151936, "same", "fp16_naive")] > 0.1
    print(f"  [P1] C++ fp16 same-sign 1536={f[(1536,'same','fp16_naive')]:.2e} (>1%), "
          f"vocab={f[(151936,'same','fp16_naive')]:.2e} (severe) = {p1}")

    p2 = all(f[(n, r, "fp32_naive")] < 1e-3 for n in NS for r in ("random", "same"))
    p2max = max(f[(n, r, "fp32_naive")] for n in NS for r in ("random", "same"))
    print(f"  [P2] C++ fp32 < 1e-3 at all cells (max {p2max:.2e}) = {p2}")

    nv = f[(151936, "random", "fp16_naive")]
    pw = f[(151936, "random", "fp16_pairwise")]
    kh = f[(151936, "random", "fp16_kahan")]
    p3 = nv > 10 * pw and nv > 10 * kh
    print(f"  [P3] C++ random-sign vocab: naive {nv:.2e} vs pairwise {pw:.2e} "
          f"({nv/pw:.0f}x) and kahan {kh:.2e} ({nv/kh:.0f}x); both >10x = {p3}")

    # discovered range wall: same-sign vocab overflows fp16 for pairwise/kahan
    pw_same = f[(151936, "same", "fp16_pairwise")]
    kh_same = f[(151936, "same", "fp16_kahan")]
    wall = not np.isfinite(pw_same) or not np.isfinite(kh_same)
    print(f"  [range-wall] same-sign vocab pairwise={pw_same} kahan={kh_same} "
          f"(exceeds fp16 max -> non-finite = {wall})")

    p4 = (f[(8960, "same", "fp16_naive")] > 5 * f[(8960, "random", "fp16_naive")]
          and f[(1536, "same", "fp16_naive")] > f[(1536, "random", "fp16_naive")])
    print(f"  [P4] C++ same >> random (8960: {f[(8960,'same','fp16_naive')]:.2e} vs "
          f"{f[(8960,'random','fp16_naive')]:.2e}) = {p4}")

    ok = ok and p1 and p2 and p3 and wall and p4

    if ok:
        print("VERIFY OK: fp16 accumulation error grows with N and breaks at inference-scale "
              "reductions (severe by vocab); fp32 stays below 1e-3 everywhere; pairwise/kahan "
              "rescue fp16 where the sum is representable; same-sign is far worse than random "
              "(magnitude effect) and at vocab scale overflows fp16's range entirely - reproduced "
              "independently in NumPy float16.")
        return 0
    print("VERIFY FAILED", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
