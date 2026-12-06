# Strata graph and overlap compatibility

This is lifecycle/graph validation, not a new performance result. Work proceeds
in order: Decode graphs, Prefill graph load dependencies, overlap scheduling.
Native FCFS and the original integration repositories are unchanged.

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
No upstream graph/Strata adaptation replaces this work. Retraction-backup and
immediate-free ordering fixes are reviewed separately before enabling overlap;
there is no wholesale engine upgrade.

The existing paper experiment runner still uses its explicitly documented
legacy graph-disabled configuration until the remaining stages are accepted.
