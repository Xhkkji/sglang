# A40 short comparison with paper-aligned route boundaries

This report separates the paper's GPU-only SGLang, memcpy SGLang-HiCache,
IO-only control, and full Strata. All use the frozen modern engine, not the
paper's historical SGLang v0.4.5. No engine algorithm was changed in this phase;
full Strata includes the accepted Bubble correction in b3c4d5e571.

| Identity | CLI | Cache / IO | Scheduling |
| --- | --- | --- | --- |
| SGLang GPU-only | native / none | GPU radix, page1, no HiCache | FCFS |
| SGLang-HiCache (memcpy) | native / memcpy-hicache | CPU+GPU, page32, direct/layer_first | FCFS |
| Strata-IO, modern upstream implementation | strata / io-only | CPU+GPU, page1, kernel/page_first | FCFS |
| Full Strata | strata / none | CPU+GPU, page1, kernel/page_first | balanced + delay-hit + corrected Bubble |

Every server passed a runtime configuration check before replay. Manifests
record comparison roles and the actual IO, page size, layout and policy. The
legacy native/kernel-hicache CLI remains an alias labeled **IO ablation** in
results. `--comparison paper` selects the three main systems; `paper-io` adds
IO-only; `scheduling` holds kernel IO fixed. Kernel IO is not counted as part of
the paper's original SGLang baseline. Native memcpy still retains its real
layer-wise load/compute overlap.

## Configuration and limits

One idle A40 by UUID, serial runs; Qwen2.5-7B-Instruct FP16, TP1, FlashInfer,
context32768, GPU65536 tokens, max-running16, chunk1024, client concurrency cap128.
HiCache routes use 128 decimal GB Host and write_through. All routes disable
CUDA graphs and overlapping scheduler execution. Layer-wise H2D/compute overlap
remains enabled. Strata uses load/compute ratio87 and delay-hit threshold100.
The fixed GPU KV budget is a controlled experiment, not the A40 maximum.

LooGLE Wikipedia frozen trace seed42, first32 requests, 26 documents, 640826 input
tokens and 415 output tokens. Poisson arrival rate is 0.2582295013 req/s, derived
from the earlier accepted GPU-only pilot. Each run uses the same trace, warms
compilation, flushes cache, then replays all32 requests on an ordinary HTTP server.
There is no diagnostic event wrapper, artificial IO delay, SSD access or driver
change. Strata's own bounded runtime cost observations remain active.

Paper differences are explicit: modern engine/Qwen7B/A40, smaller controlled
cache budget, and shared write-through rather than the paper's default selective
write-through threshold2. Comparing memcpy/page32 with kernel/page1 is a package
comparison including layout/page-size changes, not a clean IO-only attribution.
This single-rate single-seed sample has no confidence interval. P99 with32
requests is the maximum under nearest-rank calculation, not a population tail.
No claim is made about full-dataset QA accuracy, peak throughput, multi-GPU,
or performance against a graph-enabled fully tuned modern deployment.

## Accepted results

| Arrival req/s | Route | Time s | Output token/s | Mean TTFT s | P99 TTFT s | Text matches GPU-only |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.2582 | SGLang GPU-only | 116.88 | 3.551 | 10.54 | 16.69 | 32/32 |
| 0.2582 | SGLang-HiCache (memcpy) | 109.99 | 3.773 | 9.46 | 17.29 | 31/32 |
| 0.2582 | Strata-IO (modern upstream kernel HiCache) | 109.86 | 3.778 | 9.30 | 17.19 | 32/32 |
| 0.2582 | Strata (IO + scheduling) | 109.92 | 3.775 | 8.92 | 17.21 | 32/32 |

All four accepted runs completed32/32, passed runtime route verification, exited
with code0, and released their owned GPU workers. There were no retraction
messages. Full Strata and IO-only match GPU-only text on32/32; memcpy/page32
matches31/32. The one difference is “For example” versus “For instance” at trace
index11, also seen in the earlier page32 pilot. Input/output lengths match;
this is recorded without claiming bitwise equivalence across page sizes or
changing numerical tolerances. Raw texts are retained in the JSON artifact.

Full Strata versus GPU-only: mean TTFT improves15.39%, output throughput6.33%.
Versus memcpy HiCache: mean TTFT improves5.72%, output throughput0.06% (effectively
unchanged). Versus IO-only: mean TTFT improves4.13%, output throughput-0.06%
(effectively unchanged). No confidence interval or universal speedup is claimed.
GPU-only P99 is lower in this sample; mean latency gains are not improvements
for every request. GPU-only has0 Host-hit tokens; memcpy66976, IO-only66978,
full Strata66978. The short cold trace has only six repeated-document queries;
these results do not establish the IO-heavy steady-state gains in the paper.

## Runtime deviation and preserved evidence

The initial plan had eight runs at two rates. Host-pool startup took longer than
estimated. While reducing the matrix, termination of the outer dispatcher also
interrupted the next Strata client's single-run process, whose server was in
its own session. That partial run has no accepted request result and is retained
under `interrupted-strata-rate1`. Its cache was flushed and its owned HTTP server
was requested to exit; the server supervisor retired its workers before restart.
No other user's process was signalled. The Strata point was then rerun cleanly.

Only the four common-rate points above are accepted; no second-rate results are
claimed. Total wall time from initial launch through final drain was **29.28
minutes**, exceeding the requested15–25 minute window because of startup and
this orchestration interruption. This is a disclosed execution failure, not
hidden as successful timing or an engine/model failure. For the next invocation,
choose the four-run scope at the start instead of resizing an active matrix.

## Reproduce

Use the dedicated `sglang-strata-native-a40` conda with its existing compiler and
CUDA environment. On an idle GPU:

```bash
python benchmark/hicache/strata/run_matrix.py \
  --pilot /results/accepted-gpu-only-pilot \
  --trace-dir /results/loogle-qwen7b --output /new/paper-routes \
  --gpu GPU-<idle-uuid> --port 30126 --host-gb 128 \
  --comparison paper-io --num-prompts 32 --seeds 42 --rate-factors 1
```

Inspect the printed plan, then add `--execute`. The accepted pilot supplies the
model path, token budget, client cap and rate; this run uses pilot throughput
0.2582295013req/s. Run only one matrix dispatcher. `paper_routes_short_results.json`
contains canonical definitions, raw-result hashes, output checks and contrasts.
Raw logs, server-info, manifests, interrupted evidence and orchestration plans
are under `/home/xhk/llm-inference/experiments/strata_paper_routes_20261206`.

Verification:19 recipe/data tests passed, including mislabeled kernel-vs-memcpy
rejection and legacy alias compatibility; formatter/lint/diff checks passed.
The four runtime configuration gates additionally verify actual server selection.
Engine source, GranuleKV, SSD drivers and MPS are unchanged in this phase.
