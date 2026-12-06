# Strata graph and overlap compatibility

This is lifecycle/graph validation, not a new performance result. Work proceeds
in order: Decode graphs, Prefill graph load dependencies, overlap scheduling.
Native FCFS and the original integration repositories are unchanged.

Current supported combination: **TP1 full attention, full Decode CUDA graphs,
breakable Prefill CUDA graphs, overlap scheduler, balanced/delay-hit/Bubble**.
All three implementation stages below have passed the bounded hardware gates.
This is not a claim of full paper-scale reproduction or complete QA equivalence.

## Decode graphs

The initial blanket graph rejection is narrowed to Prefill graphs. Decode graphs
use the existing engine runner. Bubble's CUDA timing surrounds the forward on
the normal stream and therefore observes graph execution too; no graph capture,
cache allocation or sampling implementation is replaced.

On2026-12-07, GPU0 A40, Qwen2.5-7B FP16 TP1, FlashInfer, page1/kernel,
65536 GPU tokens,8GB Host, chunk1024, max-running16, ratio87/delay100/Bubble
enabled: eager and Decode-graph runs each passed two real LooGLE B2 Host restores
(31197 and22225 Host tokens per request), concurrent96-token Decode, leader
cancellation with two surviving followers, flush and subsequent generation.
All restored and independent Decode token IDs match the eager reference across
both repetitions. Instrumentation observed318 Decode graph executions and266
eager Prefill executions in the graph run.71 related CPU tests passed.

No Bubble retention occurred in this workload: this does not certify a positive
retained-prefill case under graphs. Model-output equivalence is limited to these
cases, not the previously observed64-query quality differences. Instrumentation
adds events/logging and is not used for performance claims.

Evidence: `/home/xhk/llm-inference/experiments/strata_graph_overlap_20261207/`,
`eager-ready` and `decode`; the first `eager` attempt stopped before testing when
flush raced startup warmup. The orchestrator now waits for `/ready`.
Both successful runs drained and released their owned GPU processes.

Latest upstream checked at `0a5ee7bdd41fc7f0544d14210a7f212e98c8d67b`.
No upstream graph/Strata adaptation replaces this work. The newer fixes
`158debeb65` (host-pool retraction backup) and `ee138137bf` (allocators whose frees
immediately change page state) were reviewed. This validation uses ordinary MHA
allocation with neither PD retraction backups nor unified/SWA state pools; those
changes were not broadly imported to enable this path. There is no engine upgrade.

The experiment runner now defaults to the validated `--execution overlap` on
every route. `--execution eager` reproduces the old graph-disabled configuration;
the old result files are unchanged. The matrix inherits its pilot's actual
execution profile, including old manifests without a named profile.

## Breakable Prefill graphs

The full-attention breakable runner calls `RadixAttention._eager_attention` at
each graph break. It executes the ordinary attention backend and the KV pool
accessors, which wait on the current batch's native layer transfer counter.
`TpModelWorker` installs the batch's consumer index before every forward.
Thus capture does not freeze an old load event into this Attention path.
No new event implementation or whole-load wait was introduced.

Full and tc_piecewise Prefill graphs remain rejected for Bubble: Full's
whole-load barrier is a different pipeline from the one priced by the current
Bubble policy; tc_piecewise has not been validated. This restriction is local
to Bubble, not applied to the native route or to balanced-only scheduling.

The `prefill` run used the same hardware/workload as Decode validation, with
breakable Prefill and full Decode graphs. All266 Prefills and318 Decode forwards
used graphs. Real Host restores recorded waits for all28 layers; both repetitions
matched the eager reference's restored and concurrent Decode token IDs.
Cancellation, surviving followers, flush and followup passed. As before, this
two-load sample did not trigger retention; the next stage supplies that coverage.

## Overlap scheduler lifecycle

The native result queue, forward isolation, WAR barriers, KV ownership and
result-processing order remain intact. Only the explicit Strata path adds:

- `inflight_prefills` borrows both native owner lists and queued Prefill result
  snapshots. A Prefill merged into Decode before its result is processed remains
  visible to delay-hit. The observation expires when the native result retires;
  it never publishes ready KV or maintains another ownership registry.
- Next-Decode cost shapes include `Req.inflight_steps`, so CPU output lag does
  not choose the previous history bin. Real forward samples use actual batch
  metadata and run inside `forward_stream_ctx`, including Graph replay.
- Consumed `strata_bubble_load` observations are cleared after submission,
  before later Decode merges or event-slot reuse. A held Prefill still blocks
  a second Prefill and remains visible to native cancellation and idle checks.

The `overlap` gate ran four real B2 restores, using two completed H2D samples
before making measured Bubble decisions. It recorded510 Prefill and593 Decode
graph executions, with waits on all28 layers. Every restored request and all
four independent96-token Decode sequences matched the eager reference.
The third and fourth loads naturally retained/resumed Prefill: their H2D windows
were127.41/127.43ms, overlapping Decode windows by118.27/117.13ms and resumed
Prefill by8.76/9.89ms. No artificial IO delay, simulated transfer, forced readiness
or overridden scheduling decision was used. CUDA windows include launch gaps;
they do not prove continuously simultaneous SM instructions or a speedup.

The independent `overlap-cancel` gate repeated four real restores and cancelled
one request during the final retained Prefill. The diagnostic abort hook observed
`graph-held-3-0` **still retained when the scheduler handled abort**, not merely
at client-send time. That request returned abort; its B2 partner and independent
Decode completed correctly. Native flush/followup and cancellation of a computing
leader with two surviving followers passed. All owned GPU processes drained.

Five successful instrumented runs took134.62/126.89/131.91/191.67/191.40 seconds
including startup and shutdown.150 CPU tests and12 subtests passed, covering
Strata, graph gates, queued-result ownership, history-bin boundaries, chunked
abort races, held-row admission, idle/flush and native write-back ordering.
The recipe subset passed again after adding historical-pilot inheritance checks.
One initial CPU extension build failed under the shell's default compiler;
rerunning with the established GCC13/CUDA environment passed all32 tests in that
group. Ruff's133 existing scheduler diagnostics and42 field-annotation F722
diagnostics were not introduced or broadly reformatted by this change; modified
helpers/tools pass normal lint and the two legacy files pass with those existing
categories excluded. Diff whitespace checks passed.

## Uninstrumented HTTP regression

Two ordinary servers used the same32-row LooGLE trace, seed42,3req/s,
65536 GPU tokens and16GB Host. Both ran full Decode graphs, breakable Prefill
graphs and overlap scheduling, with the same execution settings. The memcpy
baseline retained page32/direct/FCFS and no Strata mechanisms; full Strata used
page1/kernel and its own policy. Both completed32/32 without client errors,
passed actual-backend verification, shut down normally and released the GPU.

| Route | Output token/s | Mean HTTP TTFT s | Nearest-rank P99 s | Host tokens |
| --- | ---: | ---: | ---: | ---: |
| memcpy HiCache | 15.33 | 18.897 | 22.473 | 242464 |
| Strata | 16.10 | 15.784 | 25.846 | 22943 |

These are bounded regression observations, not a new performance curve or a
paired graph-on/off speedup experiment. Input/output lengths match32/32; text
matches31/32. The differing answer at index20 begins `undertook several missions
and` versus `had several key activities`. Exact strings remain in
`graph_overlap_results.json`. Earlier64-query year/answer differences are not
certified resolved by this smaller run. No tolerance or quality criterion was
relaxed to accept the graph/lifecycle implementation.

## Reproduce and remaining scope

Use the dedicated conda, GCC13 and its CUDA13 toolchain. The ordinary experiment
entry uses `--execution overlap` by default; choose `eager`, `decode-graph` or
`graphs` explicitly for execution ablations, keeping it identical across routes.
For lifecycle diagnostics start `attribution_server.py` with the corresponding
ordinary server arguments and a new `STRATA_ATTRIBUTION_OUTPUT`, then run:

```bash
python benchmark/hicache/strata/check_bubble_batch.py \
  --base-url http://127.0.0.1:PORT --model /models/Qwen2.5-7B-Instruct \
  --trace /datasets/loogle/trace-42.json --output /new/bubble.json \
  --repeats 4 --cancel-retained /new/events.jsonl
```

Wait for `/ready` before running the client. Cancellation requires an actually
retained batch and fails visibly if hardware timing does not expose one.
Evidence and exact local commands are retained in the directory above; a compact
machine-readable summary is committed as `graph_overlap_results.json`.

Remaining scope includes multi-rank/PD, other models/attention families, Full or
tc_piecewise Prefill Bubble semantics, broader quality/fairness evaluation,
graph-enabled cost calibration and paper-aligned selective write-through and
load curves. The single-rank/ordinary-generation restrictions remain explicit.
GranuleKV integration, SSD drivers, MPS and other users' processes were untouched.
