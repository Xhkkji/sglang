"""HiCache one-layer IO bandwidth and attention-kernel interference microbench.

Uses the upstream register/TMA dispatch, not a new copy kernel. The compute
workload is SDPA prefill/decode attention, NOT a full model forward or HTTP test.
All operands stay alive until both streams drain; correctness is outside timing.
"""

import argparse
import json
import statistics
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", type=int, nargs="+", default=[1024, 8192])
    p.add_argument("--pages", type=int, nargs="+", default=[1, 32])
    p.add_argument("--quotas", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if args.output.exists():
        p.error("output must be new")
    if (
        min(args.tokens + args.pages + args.quotas + [args.iterations, args.repeats])
        < 1
    ):
        p.error("all sizes must be positive")
    import torch
    from sglang.kernels.ops.kvcache.hicache import transfer_hicache_one_layer

    device = torch.device("cuda")
    torch.manual_seed(42)
    copy_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.Stream()
    report = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        compute="torch SDPA attention only; Qwen7B head geometry, FP16",
        layout="one layer, K and V separate contiguous token rows, fragmented page permutation",
        iterations=args.iterations,
        repeats=args.repeats,
        results=[],
    )

    def timed(copy, compute):
        torch.cuda.synchronize()
        gate = torch.cuda.Event(enable_timing=True)
        gate.record()
        ce, cf = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        qe, qf = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start = time.perf_counter()
        if copy:
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(gate)
                ce.record()
                for _ in range(args.iterations):
                    copy()
                cf.record()
        if compute:
            with torch.cuda.stream(compute_stream):
                compute_stream.wait_event(gate)
                qe.record()
                for _ in range(args.iterations):
                    compute()
                qf.record()
        copy_stream.synchronize()
        compute_stream.synchronize()
        overlap_ms = (
            max(
                0.0,
                min(gate.elapsed_time(cf), gate.elapsed_time(qf))
                - max(gate.elapsed_time(ce), gate.elapsed_time(qe)),
            )
            if copy and compute
            else 0.0
        )
        return dict(
            copy_ms=ce.elapsed_time(cf) if copy else None,
            compute_ms=qe.elapsed_time(qf) if compute else None,
            overlap_ms=overlap_ms,
            wall_ms=(time.perf_counter() - start) * 1000,
        )

    for n in args.tokens:
        host = [
            torch.randn((n, 512), dtype=torch.float16).pin_memory() for _ in range(2)
        ]
        gpu = [torch.empty_like(x, device=device) for x in host]
        # Prefill bounded to 1024 query tokens; decode has one. Same 8K history.
        k = torch.randn((1, 4, 8192, 128), device=device, dtype=torch.float16)
        v = torch.randn_like(k)
        queries = {
            name: torch.randn((1, 28, qlen, 128), device=device, dtype=torch.float16)
            for name, qlen in [("prefill", 1024), ("decode", 1)]
        }

        def compute_for(name):
            return lambda: torch.nn.functional.scaled_dot_product_attention(
                queries[name], k, v, enable_gqa=True, is_causal=False
            )

        compute_base = {}
        for name in queries:
            fn = compute_for(name)
            for _ in range(3):
                fn()
            compute_base[name] = statistics.median(
                timed(None, fn)["compute_ms"] for _ in range(args.repeats)
            )
        for page in args.pages:
            if n % page:
                raise ValueError("tokens must be divisible by page size")
            order = torch.randperm(n // page)
            page_order = order.tolist()
            src_cpu = (order[:, None] * page + torch.arange(page)).flatten()
            dst_cpu = torch.arange(n)
            src_idx = src_cpu.to(device)
            dst_idx = dst_cpu.to(device)
            for direction in ["h2d", "d2h"]:
                src, dst = (host, gpu) if direction == "h2d" else (gpu, host)
                if direction == "d2h":
                    for x in gpu:
                        x.normal_()
                expected = [
                    x.detach().cpu().index_select(0, src_cpu).clone() for x in src
                ]
                for backend, quota in [("direct", None)] + [
                    ("kernel", q) for q in args.quotas
                ]:

                    def copy():
                        if backend == "kernel":
                            transfer_hicache_one_layer(
                                dst[0],
                                dst[1],
                                dst_idx,
                                src[0],
                                src[1],
                                src_idx,
                                element_dim=512,
                                block_quota=quota,
                                page_size=page,
                            )
                        else:
                            for i, s in enumerate(page_order):
                                for target, source in zip(dst, src):
                                    target[i * page : (i + 1) * page].copy_(
                                        source[s * page : (s + 1) * page],
                                        non_blocking=True,
                                    )

                    for _ in range(3):
                        copy()
                    torch.cuda.synchronize()
                    for actual, want in zip(dst, expected):
                        assert torch.equal(actual.cpu(), want), "copy changed KV bytes"
                    solo = [timed(copy, None) for _ in range(args.repeats)]
                    solo_ms = statistics.median(x["copy_ms"] for x in solo)
                    for name in queries:
                        both = [
                            timed(copy, compute_for(name)) for _ in range(args.repeats)
                        ]
                        cm = statistics.median(x["copy_ms"] for x in both)
                        qm = statistics.median(x["compute_ms"] for x in both)
                        result = dict(
                            tokens=n,
                            page=page,
                            direction=direction,
                            backend=backend,
                            quota=quota,
                            threads=1024 if quota else None,
                            compute=name,
                            bytes_per_submission=n * 512 * 2 * 2,
                            solo_copy_ms=solo_ms,
                            concurrent_copy_ms=cm,
                            solo_compute_ms=compute_base[name],
                            concurrent_compute_ms=qm,
                            compute_slowdown=qm / compute_base[name] - 1,
                            overlap_observed=all(x["overlap_ms"] > 0 for x in both),
                            solo_GBps=n * 512 * 4 * args.iterations / solo_ms / 1e6,
                            concurrent_GBps=n * 512 * 4 * args.iterations / cm / 1e6,
                            samples=both,
                            correctness="byte_equal",
                        )
                        report["results"].append(result)
                        args.output.write_text(json.dumps(report, indent=2) + "\n")
                        print(
                            json.dumps(
                                {
                                    key: value
                                    for key, value in result.items()
                                    if key != "samples"
                                }
                            ),
                            flush=True,
                        )
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
