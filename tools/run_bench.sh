#!/usr/bin/env bash
# Compile and run the accumulation-error sweep, writing bench_results/frontier.md.
set -euo pipefail
cd "$(dirname "$0")/.."
CXXFLAGS="-std=c++20 -O3 -march=native -Wall -Wextra -Werror"
clang++ $CXXFLAGS tools/bench.cpp src/reduce.cpp -o /tmp/accumfrontier_bench
raw=$(/tmp/accumfrontier_bench)
{
  echo "# accumfrontier frontier (regenerate with tools/run_bench.sh)"
  echo "#"
  echo "# Reduction sum_i a[i]*b[i] over N terms, relative error vs a double oracle,"
  echo "# median of 64 fixed-seed trials per cell. N = attention head_dim / hidden /"
  echo "# FFN intermediate / vocab. regime = random-sign N(0,1) vs same-sign |N(0,1)|."
  echo "# inf/nan at same-sign vocab: the true sum exceeds fp16 max (65504), a range"
  echo "# wall distinct from the precision wall."
  echo
  echo "$raw"
} > bench_results/frontier.md
echo "wrote bench_results/frontier.md"
