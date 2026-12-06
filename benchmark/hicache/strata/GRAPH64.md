# Matched64-query comparison with graphs and overlap

This bounded rerun uses exactly the frozen64-request trace from
[PAPER_BOUNDARY_64.md](PAPER_BOUNDARY_64.md). Both routes now enable full Decode
CUDA graphs, breakable Prefill CUDA graphs and the overlap scheduler. No model,
scheduler, IO or benchmark implementation was changed for this run.

## Configuration and acceptance

Source commit `907d7a1211aaa3085f4a707ea43c121662e6ea46`, dedicated
`sglang-strata-native-a40` conda, GCC13 and its CUDA13 toolkit. One idle A40 GPU0
(`GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c`), Qwen2.5-7B-Instruct FP16/TP1,
FlashInfer, context32768,65536 GPU token slots,16 decimal GB Host,
max-running16, chunk1024, mem-fraction0.80, client concurrency128.

Same four LooGLE documents ×16 distinct questions, original prompts and output
budgets, seed42,3req/s and cold cache after compile warmup/flush. Trace SHA256:
`8f5ca457ebccbae58b512804185b2395ccaf1fadfd02b830e0f4ef812aebb17b`.
Total input1860483/output1003 tokens; input/output lengths match the old run
and each other exactly. The collector checks these facts and all common budgets
against the saved historical server-info, not just command-line intent.

- Native HiCache: page32/direct/layer_first/write_through/FCFS; no Strata policies.
- Full Strata: page1/kernel/page_first/write_through; balanced, delay-hit100,
  Bubble, load/compute ratio87 and existing service-local observations.

Both use `--execution overlap`, ordinary uninstrumented HTTP servers and the
existing trace client. Saved server-info passed the route/backend gates, and
logs report actual graph execution in both Prefill and Decode. Both completed
64/64 without HTTP errors or retraction messages, exited0 and released the GPU.
Two runs, including startup/shutdown, took **228.26s (3.80 minutes)**. No rate
matrix, extra repetitions or new model/driver/SSD/MPS operations were performed.

## Results

| Execution | Route | Output token/s | Mean HTTP TTFT s | Nearest-rank P99 s |
| --- | --- | ---: | ---: | ---: |
| Historical eager | memcpy HiCache | 24.84 | 17.876 | 22.501 |
| Historical eager | Strata | 29.03 | 15.765 | 31.843 |
| Graphs + overlap | memcpy HiCache | 24.71 | 17.552 | 22.155 |
| Graphs + overlap | Strata | 29.57 | 14.901 | 31.019 |

In the new matched comparison, Strata improves output throughput **19.65%** and
reduces mean TTFT **15.10%**, but worsens P99 **40.01%**. Request throughput is
1.577 versus1.887req/s; replay completion takes40.59 versus33.92s. Requested
arrival3req/s is not achieved sustainable throughput. With64 observations,
nearest-rank P99 equals the maximum; the JSON also preserves linear P99.

The earlier64-query run had16.86% throughput gain,11.81% mean-TTFT reduction
and41.52% P99 regression. This rerun still shows a useful aggregate/mean benefit
with a tail-latency cost. It does not reproduce the paper's multi-fold advantage
over HiCache. Compared with the earlier32-request graph regression's5% gain,
the64-request result demonstrates why cohort size must remain matched.

The historical eager run used commit237bb8a953; the new run uses907d7a1211 with
the graph/overlap lifecycle adaptation. Same workload/budgets make the historical
numbers informative, but this is **not a contemporaneous same-commit factorial
ablation** of the three execution features. Single runs cannot establish the
causal benefit or statistical significance of each flag.

Host-hit tokens drop from653088 in memcpy to73760 in Strata. Total GPU+Host hits
remain approximately93.6%; Strata increases GPU reuse. This is consistent with
a scheduling/reuse contribution, not an isolated measurement of GPU-assisted IO
or Bubble. No event hooks ran in these performance servers.

## Output and reproduction limits

Texts match63/64. At arrival index9, query
`shortdep_qa:2349b965-9c22-4ab9-b4c5-9ec20a2ef817`, memcpy returns
`In September 1998,` and Strata returns `In September 1999,`.
This repeats the previously disclosed substantive year difference. Its cause
and QA correctness are unresolved; equal token counts are not semantic equality.
No numerical threshold was relaxed, and no code correctness claim rests only
on HTTP success. Exact strings and historical comparisons remain in
`graph64_results.json`.

The selected small cohort, A40/Qwen7B, modern engine and shared write_through
remain adaptations from the paper. No multi-seed uncertainty, maximum sustainable
load curve, full QA evaluation or A40-versus-H200 causal attribution is claimed.

Reproduce with `run_experiment.py`, the trace above, route/ablation pairs
`native/memcpy-hicache` and `strata/none`, and common options:

```bash
--execution overlap --num-prompts 64 --rate 3 --host-gb 16 --gpu-tokens 65536
```

Supply the same model, an idle GPU UUID and separate new output directories.
Exact commands, manifests, server-info, raw outputs, timing and collector:
`/home/xhk/llm-inference/experiments/strata_graph64_20261207`.
Only this report and compact results are added to the repository; engine and
test code are unchanged, so no redundant model/test suite rerun was needed.
