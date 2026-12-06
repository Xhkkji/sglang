# Strata on native SGLang: reproducible inputs and IO measurements

This work uses a frozen upstream revision, not the GranuleKV integration tree.
The current checkpoint supplies input preparation, trace replay, IO measurements
and experimental balanced-batch, delay-hit and bubble-filling mechanisms. It does **not** claim a
completed paper reproduction. Full-model experiments use native HiCache paths.

The current execution compatibility is documented in [GRAPH_OVERLAP.md](GRAPH_OVERLAP.md):
full Decode graphs, breakable Prefill graphs and the overlapping scheduler are
supported together on the validated TP1/full-attention path. Earlier reports
remain measurements of their original graph-disabled configurations.
[GRAPH64.md](GRAPH64.md) repeats the earlier64-query cohort with graphs and
overlap enabled on both memcpy HiCache and Strata, retaining the tail-latency
regression and unresolved year difference alongside the throughput result.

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
needed. The experimental Strata route combines kernel IO, balanced admission,
delay-hit and bubble filling. Performance acceptance remains separate from the
initial lifecycle and numerical gates below.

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
2. Broaden the completed initial delay-hit and retained-prefill/bubble lifecycle
   checks to the matched larger-budget workload.
3. Broaden the initial local model cost calibration across batch shapes.
4. Broader matched LooGLE rate sweeps and mechanism ablations. The initial
   six-recipe/64-request pilot and two-rate/32-request native-kernel versus
   Strata check are complete (see A40_PILOT.md); they do not establish seed
   variance or general speedup. Pending GPU/configuration gates remain explicit.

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
TP/PP/DP=1, ordinary autoregressive full attention and native L1/L2 cache.
Both normal and overlap scheduling are supported; unsupported external storage, auxiliary KV, LoRA,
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
Retained-prefill/bubble cancellation is covered separately below; final rate
curves remain pending. The transient tree is rebuilt per pass for clear lifetime boundaries;
larger-queue CPU profiling remains part of the performance acceptance.

### Retained-prefill bubble filling

Add `--enable-strata-bubble-filling` to the balanced/delay-hit recipe. This first
implementation requires independent decode and disabled or breakable prefill CUDA graphs.
Decode graphs and overlap scheduling are supported. It retains at most one already-prepared native
prefill batch while its **real** HiCache completion event is pending. Independent
decode must pass native capacity checks, the paper's load/compute ratio, and a
service-local estimate that a complete Decode fits the remaining loading stall.
When the load completes, or no independent Decode fits capacity or remaining
slack, Prefill resumes with its original per-layer waits intact. It need not wait
for the last layer to load. No second prefill can reuse its completion counter.

`strata_bubble_cost.py` keeps this decision separate from KV ownership. It learns
bounded, nonblocking CUDA-event observations in this server only, separated by
forward mode, exact per-request extend length and 4K history-length bins. Prefill
samples with pending H2D are excluded, so an IO stall cannot be learned as compute.
Native GPU hits provide small-suffix Prefill samples. H2D uses existing native
completion timings and actual submitted tokens, not a sum of shared request hits.
Unknown shapes or fewer than two observations use native Prefill; chunk1024
throughput is never extrapolated to a one-token restore. After initial sampling,
forward timings refresh sparsely. No calibration file or additional launch flag
is needed. Actual filling Decode steps are always sampled to learn interference
from co-running H2D. Native and the no-bubble ablation collect none of these observations.

The estimate uses ordered layer-event readiness and a uniform per-layer pipeline
model to decide whether one whole Decode fits exposed load slack. This is our
conservative A40 adaptation, **not a formula specified in the paper**, and is not
a latency guarantee. Timing windows include CPU launch gaps; varying layer costs,
within-bin shapes and concurrent interference can still change the prediction.
The paper's ratio remains a required condition, not a substitute for this check.
See `BUBBLE_FIX.md` for the targeted regression and validation boundary.

Native request lists, allocations and locks remain authoritative. A retained
unexecuted chunk cannot be checkpointed or retired by cancellation; it is visible
to abort handling and prevents an idle/flush decision. After execution/drain,
normal native result and abort handling release it. The default native scheduler
has no retained-batch object and uses its original selection path.

The initial A40/Qwen7B/FP16 gate used 32768 GPU tokens, 8 decimal GB host cache,
page1/kernel IO, chunk1024 and real LooGLE host restore concurrent with a 96-token
independent decode. Normal completion, held-chunk cancellation, drain, flush and
follow-up requests passed. CPU/native scheduler regression: 61 tests and eight
subtests passed. A diagnostic CUDA-event sample measured 37.01 ms H2D and
34.98 ms overlap with decode; another retained batch had zero device overlap
because H2D completed before decode reached the GPU. Retention alone therefore
does not prove actual overlap or a throughput improvement.

`probe_server.py` records real load/decode intervals and per-request raw logits
when launched with `STRATA_PROBE_OUTPUT=/new/results/logits.jsonl`. It deliberately
synchronizes and copies logits to CPU, so **never use its HTTP times as serving
performance**. Capture top16 to compare fixed reference top8 token IDs: a tie at
the eighth position can change the returned token set without a numerical error.
The existing raw-logit tolerance stays `atol=0.03, rtol=0.01`; the stricter,
separate cold-vs-host logprob finding above is not reclassified by this gate.
The matched native reference passed for all eight restored output positions,
96 independent decode positions, and eight follow-up positions. Restored and
follow-up raw logits were identical; decode maximum absolute delta was 0.078125
and passed the unchanged combined absolute/relative criterion. Greedy argmax
matched at every compared position. This is initial shape coverage, not a
general claim of bitwise batch invariance.

## Matched HTTP experiment entry

`run_experiment.py` keeps the product choice at `--route native|strata`.
The optional `--ablation` is only an experiment control:

| Route | Ablation | Report identity | Enabled mechanisms |
| --- | --- | --- | --- |
| native | none (default) | SGLang GPU-only | GPU radix cache, no HiCache, FCFS, page1 |
| native | memcpy-hicache | SGLang-HiCache (memcpy) | FCFS, page32/direct/layer_first, native layer overlap |
| strata | io-only | Strata-IO (modern upstream kernel HiCache) | FCFS, page1/kernel/page_first, native layer overlap |
| strata | balanced-only | Strata-IO + balanced batching | kernel HiCache + balanced admission |
| strata | no-bubble | Strata without Bubble | kernel HiCache + balanced admission + delay-hit |
| strata | none (default) | Strata (IO + scheduling) | kernel HiCache + balanced admission + delay-hit + corrected Bubble |

The historical `native --ablation kernel-hicache` command remains compatible,
but its canonical manifest identity is `strata-io`, with role `io_ablation`.
It must not be called the paper's unmodified SGLang baseline. Paper §5.1 uses
SGLang v0.4.5: GPU-only SGLang/page1, author-built memcpy HiCache/page32, and
Strata/page1. §5.3.1/Figure9 separately isolates IO and scheduling. Our routes
approximate these mechanism boundaries on a frozen **modern** engine; this
does not claim the exact historical source/layout/kernel implementation.

Every manifest records a canonical `definition` (identity, comparison role,
IO/layout/page, scheduler, delay-hit and Bubble). Before HTTP replay the runner
checks `/server_info` against that definition; a label/config mismatch fails.
FCFS is explicit for both native baselines and the IO-only control.

All use the same FP16/TP1 model, context32768, GPU token budget65536,
max-running16, chunk1024 and mem-fraction0.80. The shared `--execution` profile
defaults to `overlap` (full Decode graphs, breakable Prefill graphs and overlap
scheduler enabled) on **every** route. `graphs` disables only overlap scheduling,
`decode-graph` also disables Prefill graphs, and `eager` reproduces the original
reports with all three disabled. This is a benchmark execution control, not a
new product policy. Actual resolved backends are checked to reject silent graph
disablement. Matrix runs inherit the accepted pilot's execution configuration.
Host-enabled routes use 128 decimal GB and write_through. This intentionally
matched initial configuration is not the fully tuned upstream native server.
The page32 direct control preserves the paper's page choice; use `strata/io-only`
to isolate scheduling effects from both IO and page-size changes. Comparing
memcpy/page32 to full Strata measures the package, not IO alone: page size and
host layout also change. Host write-through is shared to retain the accepted
local comparison; it differs from the paper's default selective-write-through
threshold2. Ratio87 is
the initial local A40 calibration, not a claim of optimal scheduling at B16.

```bash
python benchmark/hicache/strata/run_experiment.py \
  --route strata --model /models/Qwen2.5-7B-Instruct \
  --trace /results/loogle-qwen7b/trace-42.json \
  --gpu GPU-<idle-device-uuid> --port 30000 \
  --num-prompts 64 --rate 1 --output /results/strata-pilot
```

The default prints the exact commands; add `--execute` to run. Use the installed
checkout's Python and existing compiler/CUDA environment. The runner refuses a
busy GPU, occupied port or existing output directory, records the GPU UUID, git
revision/status, trace digest, configuration and relevant environment, and owns
only its newly launched local server. It invokes the ordinary unpatched server
and existing HTTP client; it does not load GranuleKV or touch SSDs/drivers/MPS.
After warmup the client flushes the native cache, then replays the frozen trace.
Trace-rate scaling uses `trace.request_rate / requested_rate`, without resampling.

`manifest.json`, `server-info.json`, `server.log`, `client.log`, `requests.jsonl`
and `summary.json` retain configuration, lifecycle and results. Every request
must complete without client errors; a partial result is marked failed. The
summary reports HTTP TTFT and TTFT including client semaphore wait separately,
plus achieved throughput and real host-hit tokens. No synchronized diagnostic
server is used. Successful HTTP replay is not by itself a semantic QA accuracy
or broad model-numerical proof.

First run the same 64 rows/seed/rate through the three native controls and full
Strata. Use the native pilot's achieved completion rate to set subsequent common
arrival points at 0.25/0.5/0.75/1/1.25 times that rate; preserve all common budgets
and do not call an overloaded requested rate achieved throughput. Repeat matched
traces for seeds42/43/44, then balanced-only and no-bubble ablations. Use
`--num-prompts -1` for full filtered-cohort runs. The pilot and reduced-cohort
curves must remain labeled separately from full 2206-query measurements.

`run_matrix.py --pilot /results/native-pilot --trace-dir /results/loogle-qwen7b
--gpu GPU-<uuid> --output /results/matrix` expands those six recipes, three seeds
and five relative rates into 90 serial runs. It reads the **achieved** original
native throughput, inherits that pilot's model/GPU token/client concurrency
budgets, and requires a fully successful pilot. Default output is a plan with
the sum of trace arrival spans; it does not start servers. Add `--execute` to
execute the matrix, or `--num-prompts 64` for explicitly reduced-cohort curves.

Matrix comparison groups are explicit: `--comparison paper` selects GPU-only,
memcpy HiCache and full Strata; `paper-io` adds the IO-only control; `scheduling`
compares IO-only with full Strata. `all` retains the six-route mechanism ablation.
The short rerun in `PAPER_ROUTES_SHORT.md` uses `paper-io`, 32 requests,
seed42, and rate factor1 (four accepted runs). The second rate was dropped to
limit work; an interrupted Strata client is preserved separately and excluded.
The report discloses actual elapsed time and the orchestration interruption.
This is not the full multi-seed paper sweep.

`REUSE_SHORT.md` reports the subsequent bounded high-reuse diagnostic: six real
long LooGLE documents, 24 distinct questions each, three IO/scheduling routes at
two arrival rates. `prepare_reuse_trace.py` selects and hashes this cohort without
changing prompts or output budgets. It starts cold, uses a16GB Host pool, and
is explicitly separate from the paper's original cohort and CPU-prewarm recipe.
Read mean/throughput gains together with P99 regression and output differences.
`PAPER_BOUNDARY_64.md` adds a three-route GPU-only/memcpy/full comparison with
explicit runtime checks excluding Strata mechanisms from the native baselines.
It reports the A40 adaptation limits, retained native optimizations, a7.53-minute
execution and two output differences; it is not an exact historical reproduction.
Slow arrival points can take many hours even without engine work, so report the
planned duration and sample count rather than silently accelerating the trace.
Execution stops at a failed point and preserves evidence; there is no automatic
retry, forced GPU cleanup or background git push.
`--comparison scheduling` restricts the matrix to native page1/kernel HiCache
versus full Strata (30 runs), leaving all rates/seeds/budgets unchanged. This is
the direct scheduling comparison; it does not substitute for the other controls
or claim that the full mechanism ablation matrix has run.

For a short trend check, restrict the same entry to one seed, two rates and
32 requests per route. This is four runs, with unchanged model/cache settings:

```bash
python benchmark/hicache/strata/run_matrix.py \
  --pilot /results/native-pilot --trace-dir /results/loogle-qwen7b \
  --gpu GPU-<idle-device-uuid> --output /results/short-curve \
  --comparison scheduling --num-prompts 32 --seeds 42 --rate-factors 0.5 1.25
```

Inspect the printed plan, then add `--execute`. This checks load-dependent
trends; it does not establish seed variance or full-cohort accuracy. The full
90-run grid is an expanded local experiment design, not a mandatory paper
reproduction requirement. See [the local A40 pilot](A40_PILOT.md) for completed
results and limits.

## Short performance attribution

[ATTRIBUTION.md](ATTRIBUTION.md) records a small real-Host-restore comparison of
native kernel HiCache, full Strata and no-bubble, plus separate event-instrumented
runs. The opt-in `attribution_server.py` records H2D, per-layer wait windows,
Bubble decisions, batch composition and scheduler thread-CPU time without
forward synchronization or KV/logit readback. `check_attribution.py` supplies
natural-eviction solo/concurrent-Decode cases and `summarize_attribution.py`
aggregates the recorded intervals without double-counting overlap.

The gate found working transfers and real overlap, but a local Bubble decision
weakness: an unfinished whole load is not necessarily a remaining Prefill stall.
In this small case the native layer pipeline already overlaps useful work; full
Strata postpones Prefill for Decode and increases restore TTFT. The no-bubble
ablation isolates this tradeoff. This is a diagnostic result, not a scheduling
fix or a replacement for the unchanged baseline measurements.
