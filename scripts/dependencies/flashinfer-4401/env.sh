# Source after the experiment's normal conda/CUDA env. No GPU selection here.
# One dependency version for native, Dense and Mix; no policy-specific kernel.
export GRANULEKV_FLASHINFER_ROOT=/home/xhk/llm-inference/dependencies/flashinfer-0.6.18-4401
if [ ! -f "$GRANULEKV_FLASHINFER_ROOT/manifest.json" ]; then
    echo 'FlashInfer #4401 overlay is not prepared; run prepare.py first.' >&2
    return 1
fi
export PYTHONPATH="$GRANULEKV_FLASHINFER_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export FLASHINFER_WORKSPACE_BASE="$GRANULEKV_FLASHINFER_ROOT/workspace"
export MAX_JOBS=4
