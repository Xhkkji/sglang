"""Pinned real-body inputs and capacity arithmetic for extended Mix gates."""
import os
from pathlib import Path
import hashlib
import json


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def body(root, rows, count):
    if count <= 32768:
        row = next(r for r in rows if r.get('token_sha256') ==
                   '55654d95f05461d73b71de5f9c1756868f3749c1eb8dfc5005f00cd6680b2d26')
        ids = row['input_ids'][:count]
    else:
        from transformers import AutoTokenizer
        source = Path(os.getenv('GKV_NARRATIVE_QA',root/'datasets/strata_sources/narrative_qa.jsonl'))
        record = json.loads(source.read_text().splitlines()[13])
        tokenizer = AutoTokenizer.from_pretrained(os.getenv('GKV_MODEL_7B',str(root/'models/Qwen2.5-7B-Instruct')), local_files_only=True)
        full = tokenizer.encode(record['input'], add_special_tokens=False)
        assert len(full) == 191504
        assert digest(full) == 'ad2c07a352b5e7ca067d49976318a2e85e6a3a047678db200a19423d96bf1358'
        ids = full[:count]
    assert len(ids) == count
    return ids


def capacities(tokens, output, batch):
    if tokens not in (32768, 65536, 131072) or not 1 <= batch <= 4 or output <= 0:
        raise ValueError('extended gate supports 32K/64K/128K and B1–B4')
    host_pages = 4*(tokens//16)+8  # Exactly old vLLM 8200/32776 at 32K/128K.
    working = 965  # Unchanged per-head budget32 / Qwen28 / max Extend1024.
    gpu_pages = max(2135, working*batch)
    # Native scheduler caps output at pool - ceil_page(input) - page - 1.
    # For page-aligned input+output, one extra page is one token too small.
    native_tokens = max(40048, ((tokens+output+32)//16)*16, (gpu_pages+16)*16)
    return dict(host_pages=host_pages, host_gb=(host_pages*16-8)*57344/1e9,
                gpu_pages=gpu_pages, native_tokens=native_tokens,
                kv_bytes=native_tokens*57344,
                ssd_bytes=((tokens//16)+batch*((output+31)//16))*917504)
