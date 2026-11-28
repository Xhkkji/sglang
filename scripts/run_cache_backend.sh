#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec /home/xhk/miniconda3/envs/sglang-strata-a40/bin/python "${SCRIPT_DIR}/run_cache_backend.py" "${@}"
