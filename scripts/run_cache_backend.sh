#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
default_python="$HOME/miniconda3/envs/sglang-strata-a40/bin/python"
if [[ ! -x "$default_python" ]]; then default_python="$(command -v python3)"; fi
exec "${GKV_PYTHON:-$default_python}" "${SCRIPT_DIR}/run_cache_backend.py" "${@}"
