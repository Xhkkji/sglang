# Paper baseline boundaries: bounded A40 comparison

This run separates the three system roles in Strata §5.1: GPU-only SGLang,
cudaMemcpy-based SGLang-HiCache, and full Strata. It checks these boundaries on
the frozen modern engine; it is **not an exact historical-paper reproduction**.
The hardware, engine, write policy and execution limitations below remain.
No engine or policy code was changed for this experiment.

## What each route enables

| Route | Host KV cache | Transfer / layout | Page tokens | Scheduler | Delay-hit / Bubble |
| --- | --- | --- | ---: | --- | --- |
| SGLang GPU-only | off | none | 1 | FCFS | off / off |
| SGLang-HiCache | on | direct / layer_first | 32 | FCFS | off / off |
| Strata | on | kernel / page_first | 1 | strata-balanced | 100 / on |

Both baseline routes have no Strata load/compute ratio; full uses87 and the
existing service-local measurements. GPU-only may report default kernel/layout
fields in server-info, but `enable_hierarchical_cache=False` makes those dormant:
its measured Host hits are zero. Modern kernel HiCache is not labeled as the
paper's native baseline.

The direct route selects `transfer_kv_direct` in
`python/sglang/srt/mem_cache/pool_host/mha.py`. Its installed Python wrapper calls
the sgl_kernel direct operator. The repository implementation in
`python/sglang/kernels/aot/csrc/kvcacheio/transfer.cu` groups contiguous indices
and calls `copy_(non_blocking=true)` in `transfer_page_direct`. This is the
asynchronous-copy path, not the assisted KV transfer kernel or batch-copy API.
This is configuration/source-level evidence, not a CUDA API trace proving the
installed binary's implementation. Contiguous coalescing is retained; it may
make this modern baseline better than historical per-page copies.

Native Radix prefix caching and HiCache per-layer loading/compute overlap remain
enabled. They are baseline features and must not be removed to inflate gains.
The overlap **scheduler** is a different facility: it and Prefill/Decode CUDA
Graphs are disabled on all routes because of current local Strata support.
The paper does not prescribe disabling them; these are shared local limits,
not evidence of a comparison against fully optimized modern SGLang.
Mixed chunks, speculative decoding, HiSparse, LMCache, external storage and
single/two-batch overlap are off on all routes. Actual saved server-info passed
the strengthened route validator after the experiment; the original validator
also passed during each run. Original manifests have not been rewritten.

## Workload and timing

One idle A40 GPU0 (`GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c`),
Qwen2.5-7B-Instruct FP16 TP1, FlashInfer, context32768, GPU65536 tokens,
max-running16, chunk1024 and client concurrency128. Both Host routes use16
decimal GB and write-through. CPU/SSD/driver/MPS configurations are untouched;
this is the native GPU/CPU cache experiment, with no GranuleKV or SSD IO.

The selector chooses four longest eligible16K–31K documents with at least16
questions, then16 distinct original questions per document. No prompts or
output budgets are changed. All64 rows use the same seed42 Poisson trace at
3req/s. Median input29029.5 tokens; total input1860483/output1003 tokens.
The approximately116K-token document working set exceeds the65536-token GPU
pool and fits Host. Each route starts cold after compilation warmup and flush.
This is a selected reuse diagnostic, not the paper's complete LooGLE cohort.

All three runs completed64/64 (192 total), without HTTP errors or retraction
log messages. Owned servers exited0 and released the GPU. Total execution,
including server start/shutdown, was **451.63s (7.53 minutes)**, below the
requested30-minute ceiling. No extra runs were added to fill the20-minute budget.

## Results

| Route | Output token/s | Request/s | Mean HTTP TTFT s | P99 HTTP TTFT s | GPU+Host hit | Host tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGLang GPU-only | 5.52 | 0.352 | 74.801 | 155.857 | 57.72% | 0 |
| SGLang-HiCache memcpy | 24.84 | 1.585 | 17.876 | 22.501 | 93.57% | 660352 |
| Strata | 29.03 | 1.852 | 15.765 | 31.843 | 93.62% | 103007 |

P99 here follows the existing runner's nearest-rank summary: with64 observations
it is the maximum. The client's linearly interpolated P99 values are155.808,
22.463 and31.320s respectively, also retained in the JSON. HTTP TTFT includes
server queueing; client semaphore waits average less than10 microseconds.

Full versus memcpy improves output throughput**16.86%** and mean TTFT**11.81%**,
but worsens nearest-rank P99**41.52%** (linear P99**39.43%**). Both Host routes
have almost identical aggregate hit fractions. Full shifts reuse toward GPU:
GPU hits rise from1080416 to1638825, while Host hits fall from660352 to103007.
This supports a scheduling/reuse contribution; it does not isolate the benefit
of GPU-assisted IO or Bubble. There is no IO-only ablation in this three-route
run. The roughly5.26x gain over GPU-only includes the addition of Host caching
and must not be presented as the paper's speedup over SGLang-HiCache.

## Correctness and comparison limits

Input and output token lengths match for all64 requests across routes.
GPU-only and memcpy texts match64/64; full matches memcpy62/64. The two full
differences are preserved with query IDs in `paper_boundary64_results.json`:

- Arrival index9: `In September 1998,` becomes `In September 1999,`.
- Arrival index20: the answer beginning with `had several key activities`
  becomes `undertook several missions and` within the same output budget.

The year change is substantive. It is not accepted as equivalent or attributed
to rounding without evidence. This run measures performance; it does not
certify semantic QA equivalence, full numerical correctness or a new policy
implementation. No numerical threshold was relaxed. Investigating these
differences requires a separate bounded quality/numerical check.

The paper uses SGLangv0.4.5 and default selective-write-through threshold2;
this run uses the existing modern frozen engine and shared write-through.
A40/Qwen7B, the selected64-query workload, budgets and graph/scheduler limits
also differ. One seed and one rate provide neither uncertainty estimates nor
maximum sustainable throughput at matched TTFT. These results show useful
mean/throughput gains with worse tails, not the paper's multi-fold HiCache
speedup or proof that H200 versus A40 causes the difference.

## Reproduce and audit

Engine HEAD: `237bb8a95314de42daf2d93378092ec93189d0ba`. Only the cohort selector
was modified when the runs started; route validation was strengthened afterward.
The selector now accepts `--documents 4 --questions 16`, while its default6×24
cohort remains unchanged. Use the dedicated `sglang-strata-native-a40` conda:

```bash
python benchmark/hicache/strata/prepare_reuse_trace.py \
  --bundle /datasets/loogle-strata-qwen7b-v1/bundle.json \
  --documents 4 --questions 16 --output /new/trace-42.json
```

Run `run_experiment.py` serially for `native/none`, `native/memcpy-hicache`,
`strata/none` with the same trace, model and idle GPU UUID, `--num-prompts 64
--rate 3 --host-gb 16 --gpu-tokens 65536 --execution eager`, and distinct output directories.
Exact commands, source hashes, raw client/server output, actual flags, timing,
trace and collector are under
`/home/xhk/llm-inference/experiments/strata_paper_strict_20261206`.
The directory's historical name does not imply exact-paper fidelity.
The compact committed JSON retains configuration, output differences and both
P99 definitions. Twenty recipe/data CPU tests passed; strengthened saved-route
audits passed for all three runs. No original integration repository was changed.
