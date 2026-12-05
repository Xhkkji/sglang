# A40 native Strata pilot

Run date: 2026-12-06 (Asia/Shanghai).

This is a local scaled reproduction checkpoint, not a reproduction of H200
absolute performance or a completed paper workload sweep. Results below come
from the ordinary HTTP server, without CUDA-event/logit probe patches.

## Frozen setup

- Upstream base: `2b71d22d6a0acd96b045d87c8e71de2c1cc9a4a7`.
- Scheduling implementation: `d8dc3d8e7753b4eb00ccab0528eef5b92d6e2bc5`.
- Reproduction branch: `xhk/sglang-strata-reproduction`.
- One idle A40, Qwen2.5-7B-Instruct FP16, TP1, FlashInfer, context 32768.
- GPU budget 65536 tokens, max-running 16, chunk 1024, memory fraction 0.80.
- This token cap is about 3.5 GiB of Qwen7B KV; it is a controlled cache budget,
  not the maximum KV capacity of an A40 or a fully tuned deployment.
- Prefill/decode CUDA graphs and the overlapping scheduler disabled on all routes.
- Software: torch 2.14.1, FlashInfer 0.7.5.post1, transformers 5.19.0, Triton 3.8.0, NVIDIA driver 590.48.01.
- Host-enabled routes: 128 decimal GB (119.21 GiB), write_through.
- Native: page1, no HiCache. Memcpy HiCache: page32/direct/layer_first.
- Kernel HiCache and Strata: page1/kernel/page_first.
- Strata: initial load/compute ratio 87, delay-hit 100, bubble filling enabled.
- LooGLE frozen trace seed 42, first 64 requests, Poisson requested rate 1/s,
  max client concurrency 128, one compilation warmup, then cache flush.
- 46 complete documents, 18 repeated-document queries, mean 20298 input tokens,
  maximum 31236, total 1299043 input tokens, 747 generated tokens.
- Each route is run serially on the same GPU. An unrelated GPU may be in use;
  no other process is stopped or modified. CPU/PCIe noise is not controlled.

## Acceptance and interpretation

All 64 requests must succeed and the owned server/CUDA workers must be released.
The model numerical gate remains separate: real H2D bytes, emitted raw logits
and cancellation/flush checks are described in README.md. Exact generated-text
comparison is an additional pilot check, not a replacement for those gates.

Rate 1/s overloads this small configuration. Report actual completed throughput
and HTTP TTFT including server queuing; do not call rate 1/s achieved throughput.
Client semaphore waits are reported separately and are negligible at 64/128.
This single-seed pilot has no confidence interval. Gains over GPU-only native
include CPU-cache effects; scheduling gains require the kernel HiCache control.

## Initial single-seed results

| Route | Time (s) | req/s | Mean TTFT (s) | P99 TTFT (s) | Host-hit tokens | Exact text vs native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU-only native | 247.84 | 0.2582 | 93.62 | 190.38 | 0 | 64/64 |
| Native memcpy HiCache (page32) | 189.51 | 0.3377 | 77.89 | 132.03 | 320928 | 63/64 |
| Native kernel HiCache (page1) | 188.01 | 0.3404 | 77.22 | 130.54 | 322093 | 64/64 |
| Balanced only | 189.14 | 0.3384 | 73.37 | 131.89 | 246542 | 64/64 |
| Balanced + delay-hit | 189.56 | 0.3376 | 62.88 | 132.57 | 88080 | 63/64 |
| Full Strata | 188.82 | 0.3389 | 61.31 | 131.65 | 73744 | 64/64 |

All six runs completed 64/64 requests. Against native kernel HiCache, full Strata
changed mean TTFT from 77.22s to 61.31s (about 20.6% lower), while total duration and
throughput were effectively unchanged in this single run. Balanced-only mean
TTFT was 73.37s; adding delay-hit brought it to 62.88s. The additional difference
with bubble filling is small and lacks repeated-run evidence. These observations
suggest delay-hit is the larger contributor to the pilot's mean-latency change;
they do not establish a statistically significant bubble-filling speedup.
Host-hit counts alone are not benefit scores: ready GPU-prefix reuse can reduce
host loads, so read them together with device hits, total work and latency.

## Pilot output checks

GPU-only native, native kernel HiCache, balanced-only and full Strata generated
identical text on 64/64 requests. The page32/direct HiCache control and no-bubble
ablation both matched 63/64: the same answer
used “For instance” where the other routes used “For example”; all requested
output lengths matched. This records a wording difference across page and batch
configurations; bitwise identity across page sizes is not established. The
earlier direct/page1 versus kernel/page1 diagnostic
and fixed-tolerance raw-logit gates remain the IO/numerical attribution evidence.
Semantic answer accuracy across the full dataset has not been evaluated.

## CPU policy cost diagnostic

Outside the HTTP performance run, the transient delay-hit index was measured on
actual tokenized LooGLE requests, one CPU torch thread, 30 iterations after warmup.
Median per-call costs for cold/fully-ready prefixes were respectively 1.10/1.40 ms
at queue 16, 3.97/6.48 ms at queue 64, and 7.06/15.97 ms at queue 128. These include
rebuilding the transient tree; they are not whole-scheduler or model timings.
The current pass-local ownership is simple, but this cost should not be described
as free. Optimize only after matched ablations identify a useful target.

## Remaining scope

The full filtered cohort has 2206 queries. At native pilot achieved throughput
0.25823 req/s, all six recipes, three seeds and five relative arrival rates need
about 382.7 hours just for their trace arrival spans when run serially. A 64-query
scheduling-only matrix needs about 3.62 hours of arrival time; startup and drain
add to both estimates. Reduced-cohort results must be labeled accordingly.
The next accepted scope is smaller: native kernel HiCache versus full Strata,
32 requests, seed42, at 0.5 and 1.25 times the native pilot completion rate
(approximately 0.1291 and 0.3228 requests/s). This is four runs with about ten
minutes of trace arrival spans, plus server initialization and final drain.
It is a short trend check; the expanded 90-run matrix is not required to complete
this initial local baseline.
Full curves, broader cost calibration, multiple GPUs/ranks, enabled graphs and
the complete paper workload set are not established by this pilot.

The latest upstream check reached `79969d18d0`: eight commits after the frozen
base included a media-hash build isolation fix, but no new balanced-batch,
delay-hit or bubble-filling implementation. The local base was not upgraded.
