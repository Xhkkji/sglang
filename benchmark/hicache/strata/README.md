# Strata on native SGLang: reproducible inputs and IO measurements

This work uses a frozen upstream revision, not the GranuleKV integration tree.
The current checkpoint supplies input preparation, trace replay, IO measurements
and an explicitly experimental balanced-batch stage. It does **not** claim a
completed paper reproduction. Full-model experiments use native HiCache paths.

## Prepare a dataset once

Obtain `data/shortdep_qa.jsonl` and `data/longdep_qa.jsonl` from
[bigainlco/LooGLE](https://huggingface.co/datasets/bigainlco/LooGLE), pinned to
`4b50b4cb9333b48b3f7ddfd307c1d13369be5d1e`. The corresponding LFS SHA256 values are:

- short QA: `8951521e8c8340a4e6aa5ffcb2e8f058cca154251915acf946e721fcf001e8c7`
- long QA: `6c047bc6e904e5fd632e44a2f2624d75e85fe0f871c6b74bcfffa918bf2f3624`

The GitHub repository's `LooGLE-testdata` directory only contains samples.
Source data is CC-BY-SA-4.0 according to its dataset card; keep attribution with
prepared artifacts. Dataset contents and model weights are not committed here.

```bash
python benchmark/hicache/strata/prepare_loogle.py \
  --short-qa /data/loogle/shortdep_qa.jsonl \
  --long-qa /data/loogle/longdep_qa.jsonl \
  --source-revision 4b50b4cb9333b48b3f7ddfd307c1d13369be5d1e \
  --model /models/Qwen2.5-7B-Instruct --output /results/loogle-qwen7b
```

Preparation takes the short-QA document cohort, then joins long-QA by exact
context content. The split-local `doc_id` values differ; joining by ID loses the
long questions. Titles alone are not sufficient identity. This source yields
105 contexts / 1951 short + 459 long queries, matching the paper's 105 / 2410
counts. This is evidence for the intended cohort, not proof of the authors'
original sample identities or timestamps; the source has no explicit per-row
Wikipedia provenance field. The manifest preserves that limitation.

Apply the local tokenizer's chat template to a constant instruction, complete
document and question. Reject prompts that cannot reserve 256 output tokens
within 32768; never truncate the document. Output lengths are reference-answer
lengths clamped to [1, 256]. This is our controlled performance convention, not a
claim about unpublished author generation parameters. The local Qwen7B tokenizer
yields 96 documents / 2206 queries, rejecting 204 queries. Preparation emits one
content-addressed bundle and three deterministic, shuffled Poisson traces
(seeds 42/43/44, rate 1 request/s). Body text is stored once per document.

## Replay using the existing HTTP benchmark

```bash
python -m sglang.benchmark.serving --backend sglang \
  --model /models/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 30000 \
  --dataset-name frozen-prefix --dataset-path /results/loogle-qwen7b/trace-42.json \
  --num-prompts -1 --use-trace-timestamps --max-concurrency 128 \
  --warmup-requests 1 --flush-cache --output-details \
  --output-file /results/native.jsonl
```

Replay verifies the bundle digest, document identities, chat template and every
actual token sequence, then sends token IDs through the existing SGLang backend.
It neither resamples nor downloads. `--num-prompts 4` provides a short smoke test.
Use `--mooncake-slowdown-factor 2` for 0.5 request/s; this existing generic trace
option scales timestamps despite its historical name. `--request-rate` is not
the rate control when replaying timestamps. Standard performance requests ignore
EOS; `--disable-ignore-eos` is for separate correctness runs.

Clear GPU and host cache after compilation warmup for the cold LooGLE run.
This differs from NarrativeQA CPU prewarming and GranuleKV SSD cold restore.
The existing HTTP TTFT is retained and excludes client-side semaphore wait.
With `--output-details`, `client_queue_waits`, `ttfts_with_client_queue`, and
`latencies_with_client_queue` additionally record local admission delay (seconds).
For multi-turn sessions this delay is charged only to the first turn. These
fields still exclude offline tokenization and trace preparation. Include them
when interpreting saturated load points.

## A40 starting configurations

Common: Qwen2.5-7B-Instruct, FP16, TP1, FlashInfer, context32768,
max-total-tokens65536, max-running-requests16, chunked-prefill-size1024,
mem-fraction-static0.80, seed42. Use the same values across comparisons.
Initial correctness smoke disables overlap and prefill/decode CUDA graphs using
the current separate flags. Final matched performance configurations must report
whether overlap and graphs are enabled; the smoke is not final performance.

| Recipe | HiCache | page | IO | host layout |
| --- | --- | --- | --- | --- |
| native | off | 1 | — | — |
| memcpy-hicache | on | 32 | direct | layer_first |
| kernel-hicache | on | 1 | kernel | page_first |

HiCache write policy is write_through and size starts at `--hicache-size 128`.
The upstream allocator interprets this as **128 decimal GB** (119.21 GiB), not
128 GiB. Keep the actual byte budget in reports. This CPU cache is scaled from
the paper; it is not the paper's 1 TB configuration. No SSD or driver switch is
needed. The complete Strata route remains unavailable pending the lifecycle gates
below; the balanced-batch stage has its own explicit experimental policy.

## IO and attention interference

```bash
CUDA_VISIBLE_DEVICES=<idle-GPU-UUID> python benchmark/hicache/strata/bench_io.py \
  --tokens 1024 8192 --pages 1 32 --quotas 1 2 4 --iterations 20 --repeats 3 \
  --output /results/io.json
```

This invokes the upstream one-layer KV transfer kernel and a page-by-page
PyTorch nonblocking copy-engine reference. It is not the exact full HiCache
submission pipeline. K and V are separate row buffers; source pages are shuffled.
FP16 SDPA uses Qwen7B head geometry with 8192 history tokens and either 1024
prefill-like query tokens or one decode query token. These are **attention-only
workloads**, not full Qwen forward timings or a literal reproduction of Figure 5.

Byte equality is checked outside timing. CUDA events record copy and compute
windows, their observed overlap, and separate solo/co-running durations. Host
wall time is retained. The small CPU submission loop affects direct-copy timing;
report this rather than calling it the hardware bandwidth limit. On A40 the
kernel dispatch uses the register implementation, not sm90+ TMA. Quota sweep
results must not be used as full-model scheduling calibration by themselves.

## Next validation gates

1. Extend numerical coverage beyond the completed single-rank native/direct/kernel
   smoke, actual host restore and controlled balanced-batch cases.
2. Retained-prefill/decode bubble filling; delay-hit has passed its initial
   same-prefix, in-flight and leader-cancellation lifecycle checks.
3. Broaden the initial local model cost calibration across batch shapes.
4. Matched LooGLE rate sweep and mechanism ablations; quality and lifecycle gates
   precede claims of speedup. Pending GPU gates remain explicit.

Keep dataset/benchmark commits separate from pure scheduling and engine adapters.
These first utilities can be reviewed without GranuleKV, local machine paths,
model weights or generated data. No upstream PR has been submitted.

## Isolated full-model calibration and correctness

`profile_server.py` forwards all arguments to `sglang.launch_server` and records
CUDA-event durations around actual model forwards and native complete H2D loads.
It deliberately synchronizes streams: use a dedicated idle GPU, disable overlap,
and never use its HTTP times as performance results. This is separate from the
attention-only `bench_io.py` measurement. Recalibrate after changing model, dtype,
chunk size, page/layout, device or IO settings; the ratio is not a universal fit.

`check_host_restore.py` runs distinct complete LooGLE documents until their KV
exceeds twice the declared GPU token budget, then replays the first query. It
requires real host-hit counters and compares generated IDs/logprobs. No private
force-eviction or fake IO is used. Run only against a dedicated server: it flushes
the server cache. Save each run to a new output path.

```bash
python benchmark/hicache/strata/check_host_restore.py \
  --base-url http://127.0.0.1:30000 --trace /results/loogle-qwen7b/trace-42.json \
  --model /models/Qwen2.5-7B-Instruct --gpu-token-budget 32768 \
  --output /results/restore-direct.json
```

For IO attribution, repeat with kernel IO and `--reference` pointing to a saved
**direct IO run at the same page size**. This requires identical output token IDs
and logprobs at every recorded phase, matching cache-tier counts and key runtime
configuration. A failed cold/hot numerical check remains in the reference report;
passing IO parity does not overwrite that finding. Page32 is a paper baseline,
not an interchangeable numerical reference for page1.

Local A40 evidence: direct/page32 passed cold-vs-host checks. On page1, direct and
kernel produced exactly equal token IDs/logprobs throughout cold, device-hit,
eviction and host-restore phases. Both showed the same maximum cold-vs-host
logprob delta 0.0014176 (one of eight generated tokens exceeded the strict 1e-3
check). Diagnostic actual-model H2D checks passed byte equality on all 28 layers.
These observations exclude a kernel-specific copy difference in this case; they
do not claim general bitwise invariance across different attention batch shapes.

## Experimental balanced-batch stage

Add `--schedule-policy strata-balanced --strata-load-compute-ratio <measured>`
to the kernel HiCache recipe. Default FCFS is unchanged. This stage requires
TP/PP/DP=1, ordinary autoregressive full attention, native L1/L2 cache, and
`--disable-overlap-schedule`; unsupported external storage, auxiliary KV, LoRA,
priority scheduling and speculative paths are rejected. This is an experiment
selector, not the complete `sglang -> strata` product route.

The policy yields FIFO head, shared-host bundle hits, compute-balancing candidates,
and deferred FIFO backfill. Every proposal still goes through native PrefillAdder
capacity/readiness/locking/load-back. The adapter counts only successful
admissions and their actual chunk lengths. Native `Req.init_next_round_input`
provides the prefix and logprob/tail boundary; unrestricted ranking probes must
not be used as admission snapshots. Queue, KV ownership and release stay native.

Initial A40/Qwen7B/FP16/page1/chunk1024 calibration measured about 192 ms per
1024-token model chunk and 37 ms for a 17258-token, 28-layer H2D load. Ratio87 is
a local starting point (B1, 13K–30K LooGLE contexts, two H2D samples), not a
universal or performance-optimized setting. Controlled real A/B host + C cold
requests produced an A+C prefill, deferred B, then completed all three requests.
Generated tokens matched native FCFS, and the emitted top8 raw logits passed the
existing fixed `atol=0.03, rtol=0.01` criterion. A separate 16-request HTTP replay
completed with real host hits. These are correctness checks, not speedup claims.

### Delay-hit lifecycle stage

Add `--strata-delay-hit-threshold 100` to enable the paper's transient-prefix
threshold; omit it for the balanced-only ablation. The side index reuses native
RadixKey namespaces and CPU simulated radix matching, never physical KV. Each
pass borrows the engine's waiting, chunked and prefill-launched memberships;
there is no separate ownership or stale registration to clean up. Native ready
prefix lengths exclude already-available L1/L2 data from the transient match.
Only more than 100 still-uncomputed shared tokens cause deferral. Deferred
followers move to the front for the next round, while the selected leader stays
eligible in this round. Completed and cancelled owners disappear with native
queue transitions. Tests cover cancellation, request-ID reuse, namespace
separation, short incidental prefixes and ready host bundles.

The initial real-model gate ran three complete LooGLE questions sharing one
document, then cancelled an in-flight leader while two followers waited. The
followers completed, cache flush succeeded, and a subsequent request completed.
This does not yet include retained-prefill/bubble cancellation or final rate
curves. The transient tree is rebuilt per pass for clear lifetime boundaries;
larger-queue CPU profiling remains part of the performance acceptance.
