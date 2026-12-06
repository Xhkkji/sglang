# A40 native Strata pilot

Historical labels below use “Native kernel HiCache” for modern upstream code.
That route already includes GPU-assisted IO and is an **IO-only control**, not
the paper's unmodified SGLang baseline. See `PAPER_ROUTES_SHORT.md` for the latest
rerun with explicit GPU-only / memcpy HiCache / Strata-IO / full Strata roles.
The measurements below remain unchanged and precede the Bubble correction.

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

## Completed short end-to-end load check

The selected four-run scope completed on the same idle A40: native kernel
HiCache versus full Strata, first 32 requests of seed 42, at 0.5 and 1.25 times the
original native pilot completion rate. All common settings above were retained.
These 32 requests cover 26 documents, 640826 input tokens and 415 output tokens.
Each rate uses identical arrival timestamps and request content across routes.
The ordinary server was used, without synchronized diagnostic instrumentation.

| Nominal arrival (req/s) | Route | Completed | Time (s) | Achieved req/s | Mean TTFT (s) | P99 TTFT (s) | Text match within rate |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1291 | Native kernel HiCache | 32/32 | 214.09 | 0.1495 | 4.44 | 8.81 | 32/32 |
| 0.1291 | Full Strata | 32/32 | 214.09 | 0.1495 | 4.41 | 9.22 | 32/32 |
| 0.3228 | Native kernel HiCache | 32/32 | 106.01 | 0.3019 | 18.44 | 26.10 | 32/32 |
| 0.3228 | Full Strata | 32/32 | 106.53 | 0.3004 | 18.20 | 26.49 | 32/32 |

All 128 requests succeeded. At each rate, both routes produced identical text on
32/32 requests, had equal input/output lengths, and their servers exited with
code 0 and released the owned CUDA workers. The low-rate total times are limited
by arrival pacing. A finite Poisson trace can have a realized arrival/completion
rate above its nominal rate; these columns use different definitions.

Mean TTFT differed by about 0.6% at low rate and 1.3% at the higher rate. Throughput
was essentially equal at low rate and about 0.5% lower for Strata at the higher
rate. These single-seed small differences do not establish a performance gain.
Together with the 64-request overloaded pilot, the evidence suggests the larger
mean-latency change appears with heavier queueing and prefix reuse; this is a
hypothesis to test, not a demonstrated universal advantage.

The 32-request points use a smaller cohort than the 64-request rate 1 pilot; do not
plot them as one fixed-workload curve. P99 in these tables uses nearest rank;
at 32 or 64 samples it is the maximum observed latency, not a reliable population
tail estimate. Full request measurements are retained in the local evidence.
The short check does not establish seed variance, full-cohort QA accuracy or
multi-rank/graph compatibility. No additional full 90-run matrix was launched.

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
The completed short scope is smaller: native kernel HiCache versus full Strata,
32 requests, seed 42, at 0.5 and 1.25 times the native pilot completion rate
(approximately 0.1291 and 0.3228 requests/s). This is four runs with about ten
minutes of trace arrival spans, plus server initialization and final drain.
It is a short trend check; the expanded 90-run matrix is not required to complete
this initial local baseline.
Full curves, broader cost calibration, multiple GPUs/ranks, enabled graphs and
the complete paper workload set are not established by this pilot.

The latest upstream check reached `79969d18d0`: eight commits after the frozen
base included a media-hash build isolation fix, but no new balanced-batch,
delay-hit or bubble-filling implementation. The local base was not upgraded.
