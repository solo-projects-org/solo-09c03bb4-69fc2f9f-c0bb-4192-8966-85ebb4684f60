#!/usr/bin/env bash
# Run the fast verification suites against a freshly spawned local server.
# The full 4096x64 scale test is run separately: python3 tests/verify_scale.py
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "== package self-test (anchor + FD gradient + state machine + invariance) =="
python3 -m dpo_coordinator.selftest

echo "== HTTP anchor =="
python3 tests/verify_anchor.py

echo "== HTTP lifecycle / invariance / concurrency =="
python3 tests/verify_lifecycle.py

echo "== HTTP robustness (framing / keep-alive / numeric guards) =="
python3 tests/verify_robustness.py

echo "== scale smoke (quick) =="
python3 tests/verify_scale.py --quick

echo "ALL FAST VERIFICATIONS PASSED"
