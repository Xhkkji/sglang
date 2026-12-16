"""Real CUDA control-copy equivalence; no SSD and no model allocations."""
import json
import os
import subprocess
from pathlib import Path


def main():
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    clients = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    if not gpu.startswith('GPU-') or ',' in gpu or any(
            row.split(',')[0].strip() == gpu for row in clients.splitlines()):
        raise RuntimeError('select one idle physical GPU UUID')
    import torch
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseSelector

    class Reference(SparseSelector):
        def _selected_pages(self, selected):
            return tuple(torch.nonzero(selected).flatten().tolist())

    selector, reference = SparseSelector(), Reference()
    torch.manual_seed(208)
    cases = []
    with torch.inference_mode():
        for pages in (0, 1, 65, 2048, 8192, 17):
            for tokens in (1, 17):
                representatives = torch.randn(pages, 2, 4, 128, device='cuda', dtype=torch.float16)
                query = torch.randn(tokens, 28, 128, device='cuda', dtype=torch.float16)
                expected = reference.select(query, representatives, pages*16+1)
                actual = selector.select(query, representatives, pages*16+1)
                assert actual == expected
                cases.append(dict(pages=pages, query_tokens=tokens, selected=len(actual.attention)))
    # Same buffer must remain writable after leaving inference mode.
    mask = torch.tensor([True, False, True], device='cuda')
    assert selector._selected_pages(mask) == (0, 2)
    path = Path(os.environ['GRANULEKV_TEST_REPORT'])
    path.write_text(json.dumps(dict(status='PASS', cases=cases), indent=2)+'\n')


if __name__ == '__main__':
    main()
