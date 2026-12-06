# Short high-reuse LooGLE diagnostic on A40

This tests whether increasing repeated long-prefix queries exposes the IO and
scheduling benefits missing from the earlier mostly-cold32-request sample.
It is a selected high-reuse workload, not the paper's complete shuffled LooGLE
trace and not the NarrativeQA CPU-prewarm experiment. Every route starts cold
following the ordinary compile warmup and cache flush.

## Fixed cohort and configuration

`prepare_reuse_trace.py` chooses six documents deterministically from the accepted
frozen LooGLE bundle: at least24 distinct questions, median input16K–31K, ordered
by longest median then document identity. For each it selects the first24 query
IDs without modifying prompts, answers, output budgets, tokens or document text.
The144 unique questions are shuffled with seed42 and share one Poisson trace;
rate scaling changes arrival times only. Document medians are approximately
29430,29103,28879,28827,27564,27438 tokens. Total input4110529/output2671 tokens.
The other138 document queries after six first occurrences offer reuse; they
are distinct questions, not copies of an identical response request.

One idle A40 GPU0 by UUID, Qwen2.5-7B-Instruct FP16 TP1, FlashInfer,
context32768, GPU65536 tokens, Host16 decimal GB, max-running16, chunk1024,
client concurrency cap128, write-through, CUDA graphs/overlap scheduler off.
The approximately170K-token document working set exceeds GPU capacity but fits
Host; all three routes use the same budgets. The reduced Host allocation avoids
paying for an unnecessary128GB pool at every server start. Real native IO only;
no fake SSD, artificial delays, private eviction, or GPU/driver/MPS modification.

Three routes: memcpy HiCache/page32/direct/layer_first/FCFS; Strata-IO/page1/
kernel/page_first/FCFS; full Strata/same kernel IO plus balanced, delay-hit100,
and corrected Bubble with ratio87 and service-local measurements. The engine
implementation is7779d3da5a (including Bubble correction b3c4d5e571); no engine
logic is changed for this diagnostic. Runtime server-info must match the route.

Six runs were fixed before launch: three routes at0.75req/s, then at3req/s,
serially on the same GPU. Arrival spans are205.10s and51.27s respectively.
Each uses a fresh server and a cold replay. There is no synchronized diagnostic
wrapper. HTTP TTFT includes server queueing. The last120-request statistics
exclude the first24 arrival positions within the same replay; they are descriptive
warm-tail statistics, not a separately prewarmed experiment.

## Results

| Arrival req/s | Route | Output token/s | Mean TTFT s | P99 TTFT s | GPU+Host hit | Host/input | Text match memcpy |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.75 | SGLang-HiCache (memcpy) | 12.98 | 2.161 | 17.613 | 95.7% | 50.1% | 144/144 |
| 0.75 | Strata-IO (modern upstream kernel HiCache) | 12.98 | 2.197 | 17.791 | 95.7% | 50.7% | 139/144 |
| 0.75 | Strata (IO + scheduling) | 12.98 | 1.794 | 17.269 | 95.8% | 46.7% | 139/144 |
| 3 | SGLang-HiCache (memcpy) | 34.18 | 29.339 | 35.129 | 95.7% | 50.7% | 144/144 |
| 3 | Strata-IO (modern upstream kernel HiCache) | 34.97 | 28.871 | 34.995 | 95.7% | 50.4% | 142/144 |
| 3 | Strata (IO + scheduling) | 41.21 | 19.557 | 48.363 | 95.7% | 12.2% | 140/144 |

All six routes completed144/144 (864 total) with no HTTP errors or retraction
messages. Runtime route definitions were verified, all owned servers exited0
and released GPU0. The fixed six-run execution took **21.32 minutes** including
startup and shutdown. A task on another GPU was left untouched.

At0.75req/s the205.1s arrival span controls completion duration (~205.7s), so
throughput is essentially equal. Full Strata reduces mean TTFT16.97% relative
to memcpy; IO-only changes mean TTFT by-1.64% (slightly worse). After the first24
arrivals, mean TTFT is225.0/225.2/205.0ms for memcpy/IO-only/full respectively.
These tail figures include the workload's own history and do not isolate pure
H2D cost. No confidence interval is available.

At3req/s all requests arrive in51.27s, but completion takes78.14/76.38/64.81s.
Full Strata versus memcpy improves output throughput**20.56%** (1.206x) and
reduces mean TTFT**33.34%**. IO-only improves throughput**2.30%**, mean TTFT1.59%.
Full versus IO-only improves throughput about17.9% and reduces mean TTFT about
32.3%. This is evidence of a useful scheduling benefit on this selected high-
reuse workload, not evidence of the paper's multi-fold IO speedup.

The high-rate full route substantially shifts prefix reuse to GPU: Host-hit
input tokens decrease from2084128 (memcpy) /2070959 (IO-only) to503423, while
GPU hits increase from about1.85M/1.86M to3.43M. Total hit rates stay around95.7%.
This supports reduced Host-loading pressure through scheduling/reuse; this run
has no per-policy ablation or event trace, so it cannot attribute the improvement
to one mechanism, or claim that Bubble specifically caused it. Hardware-stall
or peak-PCIe-bandwidth attribution is not measured here.

**The tail-latency tradeoff matters:** high-rate P99 TTFT worsens from35.13s
(memcpy) /35.00s (IO-only) to48.36s (full), about37.7% above memcpy. Faster mean
and aggregate throughput do not mean every request benefits. This can be
consistent with cache-aware reordering, but needs a separate fairness/SLO
analysis before any policy change; no scheduling logic is modified here.

## Output comparisons and acceptance boundary

All input/output lengths match within each rate. Relative to memcpy, IO-only
text matches139/144 at low rate and142/144 at high rate; full matches139/144 and
140/144. Full versus IO-only matches142/144 and140/144 respectively. Some changes
are longer answer reformulations or truncation continuations, not just synonyms.
All differing texts are preserved in `reuse_short_results.json`; no claims of
semantic equivalence or full QA accuracy are made. This experiment accepts the
performance measurement and reports its correctness limits; it does not replace
prior numerical gates or loosen a numerical threshold. No newly changed engine
logic is being certified from text-match counts alone.

## Relation to the paper

The diagnostic reaches roughly95.7% aggregate GPU+Host input-token hit rate,
which removes the mostly-cold limitation of the previous32-query trace. This
is our explicitly calculated hit fraction, not a claim of identical paper
accounting or sample distribution. The direction of scheduling gains is now
clearer, but a1.206x throughput result at one arrival rate is not the paper's
up-to3.9x Qwen14B comparison at matched TTFT. IO-only remains close to memcpy;
A40/Qwen7B, chunking, page/layout, fixed small GPU pool and modern-engine
implementations differ. Write-through is shared rather than paper selective
write-through2. Three short points per rate are not a maximum sustainable-load
curve; results have one seed and no repeat variance. The high-rate tail regression
and text differences must accompany any claim of improvement.

## Reproduce

On the current checkout, add `--execution eager` to `run_experiment.py` to
reproduce this historical graph-disabled configuration; its new default enables
graphs and overlap. The raw manifests below retain the original switches.

Use the dedicated conda and existing compiler/CUDA environment. First create the
trace from the accepted bundle (new output path):

```bash
python benchmark/hicache/strata/prepare_reuse_trace.py \
  --bundle /datasets/loogle-strata-qwen7b-v1/bundle.json \
  --output /new/trace-42.json
```

For each rate0.75/3, run `run_experiment.py` serially with route/ablation pairs
`native/memcpy-hicache`, `strata/io-only`, `strata/none`, the same model and GPU,
`--num-prompts 144 --host-gb 16 --gpu-tokens 65536`, rate and new output folder.
The ordinary client still flushes before each cold replay. Exact commands,
source/trace hashes and logs are in
`/home/xhk/llm-inference/experiments/strata_reuse_short_20261206/plan.json`.

Twenty data/recipe CPU tests passed, including deterministic selection of real
rows, exact source-object preservation, insufficient-cohort rejection and route
configuration boundaries. Formatter/lint/diff checks passed. No engine, driver,
SSD, MPS or GranuleKV code was changed. Further measurements or policy changes
are outside this bounded run.
