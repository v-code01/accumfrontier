#!/usr/bin/env bash
# One command: build, unit-test, sweep, lint, and independently verify (NumPy
# float16) every accumfrontier claim. No server, no model, no network.
set -euo pipefail
cd "$(dirname "$0")"
exec ./scripts/gate.sh
