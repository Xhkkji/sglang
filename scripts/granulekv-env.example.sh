# Optional per-user settings. Copy outside Git and use absolute paths.
# Source from the SGLang checkout after activating your environment.
root="$(realpath ..)"
export GKV_PYTHON="$(command -v python)"
export GKV_MODEL_7B="$root/models/Qwen2.5-7B-Instruct"
export GKV_MODEL_14B="/data/xhk/models/Qwen2.5-14B-Instruct-1M"
export GKV_FLASHINFER="$root/dependencies/flashinfer-0.6.18-4401"
export GKV_RESULTS="$root/experiments"
export GKV_INPUTS="$root/datasets/inputs.jsonl"
export GKV_NARRATIVE_QA="$root/datasets/strata_sources/narrative_qa.jsonl"
export GKV_LOOGLE_TP1_DATA="$root/datasets/loogle-tp1"
export GKV_LOOGLE_TP2_DATA="$root/datasets/loogle-tp2"
export SGLANG_GRANULEKV_BRIDGE="$root/dependencies/sglang-granulekv-torch-bridge"
export SGLANG_GRANULEKV_CONFIG="$root/granulekv-local.json"
# export GKV_GPU="GPU-..."  # full UUID of an idle TP1 device
