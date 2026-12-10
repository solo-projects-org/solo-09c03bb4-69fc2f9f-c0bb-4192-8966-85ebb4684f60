#!/usr/bin/env bash
# Run the DPO coordinator directly with the system Python (NumPy required).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export DPO_HOST="${DPO_HOST:-0.0.0.0}"
export DPO_PORTS="${DPO_PORTS:-8080,8000}"
exec python3 -m dpo_coordinator
