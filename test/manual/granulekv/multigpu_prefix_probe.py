"""Compare independent native DCA Prefills without changing model outputs."""
import hashlib
import json
import os
from pathlib import Path


def install():
    from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import TPCoordinator
    from sglang.srt.mem_cache.storage.granulekv.precision import tensor_bytes

    def capture(self, req):
        if self.experiment_phase != "populate" or req.to_finish is not None:
            return
        n = len(req.origin_input_ids)
        row = self.tree.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :n].long()
        digests = {}
        for layer in range(self.pool.layer_num):
            k, v = self.pool.get_kv_buffer(layer)
            keys, values = k[row].cpu(), v[row].cpu()
            for end in (1024, 3072, 4080, 32768, 33792, 34800):
                if n >= end:
                    h = hashlib.sha256(tensor_bytes(keys[:end]))
                    h.update(tensor_bytes(values[:end]))
                    digests.setdefault(str(end), []).append(h.hexdigest())
        path = Path(os.environ["GRANULEKV_TP_GATE_RUN"]) / f"hash-{self.tp_context.rank}.jsonl"
        with path.open("a") as log:
            log.write(json.dumps(digests) + "\n")

    TPCoordinator.capture_populate = capture


def run(engine, control, ids, directory):
    prompts = []
    for n in (4096, 4096, 5120, 32768, 34816, 34816, 35840):
        prompt = ids[:n]
        if prompts and len(prompts[-1]) == n:
            prompt[-1] = (prompt[-1] + 101) % 151000
        prompts.append(prompt)
    outputs = []
    for prompt in prompts:
        assert engine.flush_cache()
        control("populate")
        result = engine.generate(input_ids=prompt, sampling_params=dict(
            temperature=0, max_new_tokens=1, ignore_eos=True))
        control("status")
        outputs.append(result["output_ids"])
    comparisons = []
    for rank in range(2):
        rows = [json.loads(line) for line in
                (directory / f"hash-{rank}.jsonl").read_text().splitlines()]
        assert len(rows) == len(prompts)
        for i, j, end in ((0, 1, 3072), (0, 1, 4080), (0, 2, 3072),
                          (3, 4, 32768), (4, 5, 33792), (4, 5, 34800), (4, 6, 33792)):
            a, b = rows[i][str(end)], rows[j][str(end)]
            assert len(a) == len(b) == 48
            comparisons.append(dict(rank=rank, pair=[i, j], tokens=end,
                                    unequal_layers=[k for k in range(len(a)) if a[k] != b[k]]))
    for item in comparisons:
        if item["tokens"] in (3072, 4080, 33792):
            assert not item["unequal_layers"], item
    return dict(outputs=outputs, comparisons=comparisons)
