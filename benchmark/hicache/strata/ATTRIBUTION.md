# Short native HiCache / Strata attribution (A40)

This is a diagnostic of the frozen local implementation, not a paper throughput
benchmark. No scheduler, IO or allocator logic was changed for this experiment.
The results below precede the decision correction documented in `BUBBLE_FIX.md`;
they remain the original regression evidence, not measurements of the new rule.

## Reproduce

Use the same local model/environment as A40_PILOT.md, TP1/full attention,
page 1/kernel/page_first/write_through, GPU budget 32768 tokens, host size 8 decimal
GB, chunk 1024, and disabled overlap scheduler/prefill/decode graphs. This smaller
pool intentionally permits natural eviction with two complete documents.
Use an idle GPU and a dedicated local server. No SSD, driver or MPS is involved.

Run three ordinary servers serially: native kernel HiCache; balanced+delay-hit
with Bubble disabled; full Strata. For Strata use ratio 87 and delay threshold 100.
For each server run:

```bash
python benchmark/hicache/strata/check_attribution.py \
  --base-url http://127.0.0.1:30000 --model /models/Qwen2.5-7B-Instruct \
  --trace /results/loogle/trace-42.json --output /new/results/responses.json
```

The client repeats two cases three times: warm one complete LooGLE prompt,
execute a distinct long prompt to evict its GPU KV, then restore the first
prompt either alone or during an independent 96-token Decode. It requires real
Host hits above half the prompt, drains both requests, flushes, and checks a
final follow-up. It introduces no artificial transfer delay or private eviction.

Repeat native and full Strata with the same server arguments, replacing
`python -m sglang.launch_server` by:

```bash
STRATA_ATTRIBUTION_OUTPUT=/new/results/events.jsonl \
python benchmark/hicache/strata/attribution_server.py <same server arguments>
```

Then summarize each trace:

```bash
python benchmark/hicache/strata/summarize_attribution.py \
  --events /new/results/events.jsonl --output /new/results/summary.json
```

The opt-in wrapper records H2D/D2H completion events, native per-layer wait
intervals, actual forward batch membership, Bubble retention/resumption, and
scheduler wall/thread-CPU time. No forward synchronization, logits/KV readback
or alternative IO path is installed. Event readiness is queried in later
scheduler passes and finished event references are released. JSON output and
queries run outside the scheduler CPU timer, but can still perturb execution.
Use the ordinary-server HTTP measurements for the latency comparison.

CUDA intervals include host kernel-launch gaps. Forward/H2D interval overlap
proves overlapping stream windows, not continuous simultaneous SM execution.
A bracket around `wait_event` includes event/launch overhead: it is a diagnostic
wait-window bound, not a hardware stall-cycle counter. Multiple accesses to a
layer are retained; the summary uses interval unions and separates Prefill from
later Decode waits. Match every H2D submission to its resolved event before
accepting a run; the final follow-up lets outstanding measurements drain.

## What was actually checked

Single A40, Qwen2.5-7B-Instruct FP16, native base 2b71d22d6a, local engine
implementation d8dc3d8e77 (subsequent commits only changed benchmark tooling).
Every restore hit 14224 Host tokens and 3072 GPU tokens. Total transferred KV is
approximately 778 MiB (28 layers, four KV heads, head dimension 128, FP16 K+V).
Every measured restore Prefill was B1 with one uncached input token. Therefore
this case diagnoses load/compute ordering and Bubble filling, not the benefits
of forming a larger balanced batch or avoiding a queued delay hit.

All native/full-Strata ordinary and instrumented restore/decode output IDs
matched. All 12 instrumented H2D submissions had resolved event records. Flush,
follow-up and owned-server shutdown passed; diagnostics were removed by exiting
those separately launched servers. Three repetitions are too few for confidence
intervals, and the first restore includes remaining lazy initialization effects.

## HTTP medians and diagnostic perturbation

| Server | Solo restore TTFT (ms) | Restore TTFT during Decode (ms) | Independent Decode E2E (ms) |
| --- | ---: | ---: | ---: |
| native-plain | 73.43 | 81.17 | 2926.27 |
| strata-no-bubble-plain | 73.50 | 80.46 | 2922.06 |
| strata-plain | 73.38 | 108.44 | 2918.34 |
| native-trace | 76.44 | 84.33 | 2933.69 |
| strata-trace | 78.08 | 109.90 | 2937.01 |

The no-bubble run keeps balanced admission and delay-hit enabled. Disabling only
Bubble brings concurrent restore TTFT back to native (80.46 vs 81.17 ms), while
full Strata is 108.44 ms. Its independent Decode E2E improves by only about 8 ms
out of 2.93 seconds compared with native in this scenario. This does not establish
an overall throughput win and does establish a restore-latency cost here.

Instrumentation increased native median TTFT by about 3 ms and full-Strata solo
TTFT by about 5 ms; it preserves the direction of the concurrent result. Use the
plain runs for latency attribution. No claim of zero measurement overhead is
made. All 30 restore outputs and all 15 independent Decode outputs matched IDs
across repetitions/routes, including no-bubble; no retractions were reported.

## Event results

- Native H2D: 33.43–35.37 ms. Its stream window overlapped the restore Prefill
  window by 31.74–33.44 ms. Decode overlap was zero in these restores.
- Native restore Prefill wait windows: 0.22–0.72 ms total across all 28 layers,
  including repeated KV access/event overhead. Host-side `query()` often still
  saw loads pending, but the queued GPU compute reached them later.
- Strata solo restore followed the same path, with no Bubble retention.
- All three Strata concurrent cases retained and resumed the Prefill once.
  H2D took 36.30–37.51 ms and overlapped independent Decode windows by
  34.53–35.73 ms. Prefill began after loading, with zero H2D/Prefill overlap.
  Native wait calls were preserved; their summed Prefill windows were 0.22–0.23 ms.
- Typical nonempty scheduler thread-CPU time was 0.293 ms native and 0.302 ms
  Strata. H2D submission CPU time was about 0.73 ms on both. Whole-run totals
  include cold warmup and initialization; do not treat their maximum as steady
  state. The extra retain/admission round took about 4.1 ms. A resumed Prefill
  schedule excludes this previous round, so its isolated CPU time is misleading.
- In this tiny queue, delay-hit and candidate-snapshot medians were about 0.007
  and 0.004 ms. This does not invalidate the larger-queue CPU costs in A40_PILOT.md.

## Interpretation and next implementation boundary

Actual IO and events work; full Strata does not silently fall back to native.
However, the current Bubble rule admits independent Decode whenever the whole
load is unfinished and capacity allows it. It does not predict the residual
stall of an immediately started, layer-pipelined Prefill, nor price the delay of
running an additional non-preemptive Decode step first. Thus it can replace
useful H2D/Prefill overlap with H2D/Decode overlap, increasing that request's TTFT.
This is a scheduling tradeoff/decision-quality issue, not evidence of corrupted
KV or a broken asynchronous IO API. More overlap alone is not an objective.

A focused next change should gate Bubble filling on predicted net benefit using
residual layer readiness and local Prefill/Decode costs, with an explicit latency
tradeoff, and retain the exact native ownership/waits. This experiment does not
implement that change or alter the accepted baseline. GPU-active timelines and
larger balanced batches remain separate validation work if needed.

The upstream read-only check reached 291fbfccf2. Recent #54289/#54292 concern
retraction backup and write-back/free ordering; the present non-overlap cases
had no retractions and do not exercise those fixes. No whole-engine update was
performed. The paper's GPU-assisted IO uses register-copy kernels; SM90 TMA is
an additional current-upstream path, not a requirement for that paper mechanism.
