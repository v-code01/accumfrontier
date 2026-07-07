#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
fail() { echo "GATE FAIL: $*" >&2; exit 1; }
CXX="clang++ -std=c++20 -O3 -march=native -Wall -Wextra -Werror"

echo "== 1/6 build + unit tests (zero warnings) =="
$CXX tests/test_reduce.cpp src/reduce.cpp -o /tmp/accumfrontier_test || fail build-test
/tmp/accumfrontier_test || fail unit-tests
echo "   ok"

echo "== 2/6 sweep runs and reproduces the committed snapshot byte-for-byte =="
$CXX tools/bench.cpp src/reduce.cpp -o /tmp/accumfrontier_bench || fail build-bench
/tmp/accumfrontier_bench > /tmp/accumfrontier_fresh.txt || fail bench
# the sweep is deterministic (fixed seeds): a fresh run must match the committed
# frontier.md data lines exactly, or the "reproduces byte-for-byte" claim is false
diff <(grep '^N ' /tmp/accumfrontier_fresh.txt) <(grep '^N ' bench_results/frontier.md) >/dev/null \
  || fail "determinism: fresh sweep does not match committed frontier.md"
echo "   ok"

echo "== 3/6 pure-ASCII =="
bad=$(LC_ALL=C grep -rlP '[^\x00-\x7F]' src tests tools scripts README.md claims.toml REVIEW.md PREREG.md bench_results docs 2>/dev/null || true)
[ -z "$bad" ] || { echo "$bad"; fail ascii; }
echo "   ok"

echo "== 4/6 no environment leak =="
pat='/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+/'
[ -f scripts/.leakpatterns ] && pat="$pat|$(grep -vE '^\s*(#|$)' scripts/.leakpatterns | paste -sd'|' -)"
leak=$(grep -rniIE --exclude-dir=__pycache__ --exclude-dir=.venv "$pat" \
  src tests tools README.md claims.toml REVIEW.md PREREG.md reproduce.sh docs 2>/dev/null || true)
[ -z "$leak" ] || { echo "$leak"; fail "leak"; }
echo "   ok"

echo "== 5/6 python lint (ruff + mypy --strict) =="
if [ -x .venv/bin/ruff ]; then RUFF=.venv/bin/ruff; MYPY=.venv/bin/mypy; PY=.venv/bin/python; else RUFF="python3 -m ruff"; MYPY="python3 -m mypy"; PY=python3; fi
$RUFF check tools/verify.py || fail ruff
$MYPY --strict tools/verify.py || fail mypy
echo "   ok"

echo "== 6/6 independent verify =="
$PY tools/verify.py || fail verify
echo "   ok"

echo "ALL GATES PASS"
