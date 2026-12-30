"""Shared preflight for the reviewed g202 SSD. No driver or MPS changes."""

import json
import os
from pathlib import Path
import subprocess
import sys

SG = Path(__file__).resolve().parents[1]
GKV = SG.parent / "GranuleKV"
DEV = "xhk/GranuleKV-sglang-cache-linker"
MULTI = "xhk/GranuleKV-sglang-multigpu"
CONFIDENCE = "xhk/GranuleKV-sglang-confidence-prefetch"
SEMANTIC = "xhk/GranuleKV-sglang-semantic-prefetch"
AGENT_WORKLOADS = "xhk/GranuleKV-sglang-agent-workloads"
COLLAB = "xhk/sglang-main"
# Confidence is an explicit TP1 study. Older releases only support normal runs.
CONFIDENCE_PAIRS = {(SEMANTIC, SEMANTIC), (CONFIDENCE, CONFIDENCE), (DEV, DEV), (COLLAB, "main")}
PAIRS = CONFIDENCE_PAIRS | {
    (MULTI, MULTI), (DEV, "main"), ("main", "main"), (AGENT_WORKLOADS, AGENT_WORKLOADS)
}
TP2_GPUS = (
    "GPU-0529adb3-1539-ef40-052c-5f4e3ed26832",
    "GPU-b5512704-0747-e21a-204b-11eee2cae440",
)


def check_pair(engine, storage, *, confidence=False):
    allowed = CONFIDENCE_PAIRS if confidence else PAIRS
    if (engine, storage) not in allowed:
        raise RuntimeError(
            f"Unreviewed SGLang / GranuleKV branches: {engine!r}, {storage!r}"
        )


def check_checkout(*, confidence=False):
    check_pair(
        *(
            subprocess.check_output(
                ["git", "branch", "--show-current"], cwd=repo, text=True
            ).strip()
            for repo in (SG, GKV)
        ),
        confidence=confidence,
    )
    if not __debug__:
        raise RuntimeError("Run with Python safety checks enabled")
    if Path(os.environ.get("SGLANG_GRANULEKV_ROOT", GKV)).resolve() != GKV:
        raise RuntimeError("Expected the sibling GranuleKV repository")
    ref = Path("/sys/module/libnvm/refcnt")
    if not ref.exists():
        raise RuntimeError("BaM is not ready; ask the operator. No driver changes performed.")
    if ref.read_text().strip() != "0":
        raise RuntimeError("BaM already has a client; do not interrupt it")
    # Run before MPS, without constructing a GPU context or controller.
    subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True)


def check_native():
    sys.path.insert(0, str(GKV / "gids_module"))
    import granulekv
    from granulekv.io import granulekv_native
    from granulekv.multigpu import g202

    native = sys.modules[granulekv_native.GranuleKVIO.__module__]
    build = GKV / "gids_module/build"
    if (
        not Path(granulekv.__file__).resolve().is_relative_to(GKV / "gids_module")
        or not Path(native.__file__).resolve().is_relative_to(build)
        or not (build / "libgranulekv_cuda_ipc.so")
        .resolve(strict=True)
        .is_relative_to(build)
        or not hasattr(native, "SharedController")
        or not hasattr(native.GranuleKVIO, "submit_readv")
        or granulekv.GranuleKV_PROTOCOL_VERSION != 5
    ):
        raise RuntimeError("Rebuild GranuleKV user-space libraries in this checkout")
    if (
        g202.TP1_SCRATCH != (30064775168, 14 << 30)
        or g202.SCRATCH_STARTS != (30065823744, 75161931776)
        or g202.POOL_FIRST != 21845
    ):
        raise RuntimeError("Unreviewed SSD49 lease layout")
    cfg = Path(
        os.environ.get("SGLANG_GRANULEKV_CONFIG", SG.parent / "granulekv-local.json")
    )
    if not cfg.is_file():
        raise RuntimeError(f"Missing approved local SSD config: {cfg}")
    if json.loads(cfg.read_text()) != dict(
        bdf="0000:49:00.0",
        serial="PHAO235601Q31P9EGN",
        ssd_offset=4096,
        ssd_bytes=42 << 30,
    ):
        raise RuntimeError("Expected current g202 SSD49 configuration")


def required_metadata(tp):
    """An ordinary run cannot initialize a pool or grant a new SSD lease."""
    local = SG / "python/sglang/srt/mem_cache/storage/granulekv/local-prefixes"
    yield local / "registry.json"
    if tp:
        name = "qwen25-7b-tp1-loogle-v1" if tp == 1 else "qwen25-14b-tp2-loogle-v1"
        yield local / name / "index.json"


def check_ready(tp):
    for path in required_metadata(tp):
        if not path.is_file() or json.loads(path.read_text()).get("state") != "READY":
            raise RuntimeError(
                f"No READY corpus at {path}. Do not rebuild missing metadata."
            )


if __name__ == "__main__":
    check_native()
