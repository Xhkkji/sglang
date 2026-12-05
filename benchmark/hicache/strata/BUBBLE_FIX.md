# Bubble admission and early Prefill resumption on A40

This corrects the decision regression in `ATTRIBUTION.md`. It is a targeted
correctness/performance regression check, not a paper throughput reproduction.
The paper (§4.3) limits Bubble filling to batches still loading-bound after
balanced batching. An unfinished whole-load event alone does not establish a
stall: native Prefill can already overlap H2D one layer at a time.

## Behavior

The opt-in Bubble path now requires native Decode capacity, the configured paper
load/compute ratio, and observed timing suggesting one whole Decode fits the
remaining pipeline stall. The pure estimate and service-local observations live
in `strata_bubble_cost.py`, separate from scheduler ownership. A held Prefill is
re-evaluated after each Decode and can resume before the last layer finishes.
Native per-layer waits, reservations, cancellation/drain and release are retained.
The native/no-bubble routes collect none of these new observations. Existing
launch switches are unchanged.

Compute observations distinguish Prefill/Decode, exact per-request suffix
lengths and 4K history bins. Prefill with pending H2D is excluded from compute
calibration. Two observations of the relevant shapes and actual native loads
are needed; unknown shapes use native Prefill. The model never converts a
chunk1024 throughput measurement into a one-token Prefill prediction. Bounded
samples use event queries on later scheduler passes, with no added synchronize,
GPU readback, fabricated IO delay or private eviction. Every filling Decode is
measured to learn co-running costs; other known shapes refresh sparsely.

The uniform per-layer slack model is our local adaptation, **not a formula
provided by the paper**. Faster observed IO and slower observed compute make it
conservative, but history bins, CPU launch gaps and concurrent interference mean
it is not a latency guarantee. In particular, a Decode co-running with H2D can
take longer than solo Decode. These short runs do not establish a throughput win.

## Matched ordinary HTTP regression

Single A40, Qwen2.5-7B-Instruct FP16, TP1, page1/kernel/page_first/write_through,
GPU32768 tokens, Host8 decimal GB, context32768, chunk1024, max-running16,
overlap scheduler and CUDA graphs disabled; Strata ratio87/delay-hit100.
Both routes use identical additional GPU-hot reference requests before natural
eviction, giving the small-suffix cost model clean compute samples. Each performs
three solo and three concurrent restores, with a 96-token independent Decode.

| Route | Solo restore TTFT median | Concurrent restore TTFT median |
| --- | ---: | ---: |
| Native kernel HiCache | 70.36 ms | 78.88 ms |
| Corrected Strata, ordinary server | 69.93 ms | 81.56 ms |

All six restore and three Decode output-token sequences match between routes;
there are no retractions. Each restore hits 14224 Host tokens and 3072 GPU tokens.
The earlier approximately 108 ms Bubble regression is no longer observed. Three
repetitions do not establish statistical equivalence or a general speedup.

A separate instrumented Strata server resolves all six H2D submissions. Each
restore is B1/one uncached token. It rejects all three concurrent Bubble
opportunities with real measurements available: roughly 31.6 ms clean Prefill,
29 ms steady solo Decode, and only about 1.4–1.5 ms estimated residual slack.
H2D takes 33.08–33.44 ms and overlaps Prefill by 31.27–31.63 ms. Recorded Prefill
wait windows total 0.58–0.66 ms. These are CUDA stream windows including launch
gaps/event overhead, not continuous GPU-active intervals or stall counters.

The final sampling refinement only forces observation of an actually filling
Decode. This B1 regression has no filling Decode; its control flow is unchanged.

## Real loading-bound B2 gate

`check_bubble_batch.py` uses the same model/IO settings with GPU65536 tokens.
It selects four distinct LooGLE contexts from the first 32 seed42 requests.
Two source contexts fit together; two other documents naturally evict their GPU
KV. GPU-hot B2 references calibrate the two-token Prefill shape independently of
loading. Three restores each run alongside an independent Decode. Their output
tokens must equal the GPU-hot references, with zero retractions, successful
flush and a final follow-up request. See `bubble_fix_results.json` for measured
event decisions and completion evidence, including early resumption while H2D
is still pending. This gate tests both sides of the decision; it is not an A/B
throughput claim.

The final run uses source lengths 31236/29432 and pressure lengths 28888/28848.
Each restore transfers 53422 actual Host tokens. The first two rounds use native
Prefill while load samples accumulate; the third retains once and resumes once
with only 15/28 layers ready. That H2D window is 126.49 ms, overlapping Decode by
66.66 ms and then Prefill by 56.14 ms. The actual filling Decode costs 66.85 ms
in the worker timing and is present in the next decision's samples, replacing
the prior assumption of approximately 29 ms solo Decode. At resumption, estimated
slack is 16.86 ms, so no second Decode is inserted. All six restored output-token
sequences match their GPU-hot B2 references. Both insufficient-sample fallback
and actual Bubble/early-resumption paths were therefore exercised on real IO.

## Reproduce and scope

Start ordinary servers using the configuration above and run:

```bash
python benchmark/hicache/strata/check_attribution.py \
  --base-url http://127.0.0.1:30000 --model /models/Qwen2.5-7B-Instruct \
  --trace /results/loogle/trace-42.json --output /new/responses.json \
  --warm-gpu-reference
```

For the positive B2 gate, launch `attribution_server.py` instead of the ordinary
entry point, set `STRATA_ATTRIBUTION_OUTPUT` to a new file, use GPU65536 tokens,
and replace the client with `check_bubble_batch.py` (same arguments, omit
`--warm-gpu-reference`). Summarize events with `summarize_attribution.py`.

CPU acceptance: 83 tests, including capacity/cancellation/held ownership,
unknown-shape fallback, paper ratio gating, early resumption, bounded samples,
and learning the actual co-running Decode duration. These tests use fake events
only for policy/ownership contracts; GPU evidence uses real native transfers.

Local raw evidence: `experiments/strata_bubble_fix_20261206_062258` under
`/home/xhk/llm-inference`. Upstream was checked at `291fbfccf2`; the frozen engine
base remains unchanged. This work does not modify GranuleKV, SSD/driver/MPS,
Delay-hit implementation, D2H backend, cache write policy or the paper workload
coverage. Broader scheduling/performance validation remains separate.
