# Strata on native SGLang: reproducible inputs and IO measurements

This work uses a frozen upstream revision, not the GranuleKV integration tree.
The current checkpoint supplies input preparation, trace replay and an IO
microbenchmark. It does **not** enable Strata scheduling or claim a completed
paper reproduction. Full-model experiments use existing native HiCache paths.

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
needed. Strata policy selection remains unavailable until its model validation.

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

1. Native + kernel + direct HiCache HTTP smoke and true host-hit numerical checks.
2. Full-model loading/compute measurements and calibrated balanced batching.
3. In-flight delay-hit lifecycle, then retained-prefill/decode bubble filling.
4. Matched LooGLE rate sweep and mechanism ablations; quality and lifecycle gates
   precede claims of speedup. Pending GPU gates remain explicit.

Keep dataset/benchmark commits separate from pure scheduling and engine adapters.
These first utilities can be reviewed without GranuleKV, local machine paths,
model weights or generated data. No upstream PR has been submitted.
