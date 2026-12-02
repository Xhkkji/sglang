"""Replay a captured Qwen failure without rescaling Q, editing KV or loading weights."""

import argparse
import json
from pathlib import Path

import torch
import flashinfer
from flashinfer.jit import env

parser = argparse.ArgumentParser()
parser.add_argument('snapshot', type=Path)
parser.add_argument('result', type=Path)
args = parser.parse_args()
assert not args.result.exists(), 'Preserve prior evidence'
data = torch.load(args.snapshot, map_location='cpu', weights_only=False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(42)
q = data['query'].cuda()
k, v = data['k_pages'].cuda(), data['v_pages'].cuda()
reference = data['reference'].cuda()
workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device='cuda')
wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout='NHD', backend='fa2')
cases = []
for disable_split in (False, True):
    wrapper.plan(
        torch.tensor([0, len(q)], dtype=torch.int32),
        torch.tensor([0, len(k)], dtype=torch.int32),
        torch.arange(len(k), dtype=torch.int32, device='cuda'),
        torch.tensor([data['views'][0]['last_page_len']], dtype=torch.int32),
        q.shape[1], k.shape[2], q.shape[2], 16,
        causal=True, pos_encoding_mode='NONE', sm_scale=data['scale'],
        q_data_type=q.dtype, kv_data_type=k.dtype, non_blocking=False,
        use_fp16_qk_reduction=False, disable_split_kv=disable_split,
    )
    output = wrapper.run(q, (k, v))
    torch.cuda.synchronize()
    torch.testing.assert_close(output.float(), reference, atol=.002, rtol=.002)
    cases.append(dict(disable_split_kv=disable_split,
                      max_abs_error=float((output.float()-reference).abs().max()),
                      head10_nonzero=bool(output[0,10].count_nonzero()),
                      head13_nonzero=bool(output[0,13].count_nonzero())))
args.result.write_text(json.dumps(dict(status='PASS', cases=cases,
    package=flashinfer.__file__, jit=str(env.FLASHINFER_JIT_DIR),
    aot=str(env.FLASHINFER_AOT_DIR), query_rescaled=False), indent=2)+'\n')
print(args.result.read_text())
