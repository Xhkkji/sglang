# GranuleKV Sparse 单层 backend 原型验收（2026-12-03）

后续进展：请求级全层模型与真实49盘1K/8K、B1/B2同步过渡验收已通过，
见[最新验收记录](GRANULEKV_SPARSE_TRANSITION.md)。下文保留本检查点当时的边界。

本检查点只完成独立 backend 接口及模型层回放，不接生产 serving。
生产 native、Dense 和固定层 mix 保持原样，没有新增启动开关。

## 接口与隔离

`storage/granulekv/sparse_backend.py::GranuleKVSparseBackend` 接受引擎已经
建立的 `SparseRequestState`、同步执行器和逐层计划回调。它独立处理 eager
metadata 初始化与 forward，不读取或初始化原生 req_to_token/out_cache_loc。
仅支持 B1、普通 FP16 GQA、page16、EXTEND/DECODE；拒绝 CUDA graph metadata
入口、特殊 Attention、取消请求、过期步骤及重复层。当前不由 factory 注册。

调用顺序：模型已完成 RoPE 的 Q/K/V → RadixAttention → 专用 backend →
外部逐层计划 → SynchronousSparseExecutor → 历史 H2D/新 KV 写入 →
CompactAttention → 完成事件 → 新 KV D2H → 解除工作集 → 二维输出。
backend 不复制选块或 I/O 策略；执行器保留 owner/generation/step、有效性、
完成票据和回收职责。未来 Strata 的预取时机不能绕过这些完成约束。

## 本轮验证

环境：xhk 的 sglang-strata-a40，已有 FlashInfer #4401 私有修复副本。
GPU0 UUID：GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c；启动前确认无计算客户端。

- GranuleKV CPU 回归 149 项通过，包含无原生 metadata 访问、非法执行模式、
  过期步骤及重复完成检查。
- Qwen2.5-7B-Instruct FP16，1024-token 输入，第 27 层真实 Q/K/V，B1。
- 8 个场景：历史 1024/1025/1026 的单 token Decode，以及历史 1008 的
  16-token Extend，各运行全块和 Sparse 两种回放。
- Sparse 测试使用 budget=1，以确保确实删选历史；保留 9–11 页，原历史加
  本次 token 为 64–65 页。该预算仅用于测试，没有改生产默认值。
- 完整 CPU 历史作为显式测试 fixture；每次回放使用独立 GPU/CPU 池及租约，
  GPU 页初始填 NaN、物理槽顺序反转。真实 Sparse H2D 和本次 KV 写入发生在
  本次原生 Attention 之前，CPU 备份以及选中 GPU KV 逐元素完全一致。
- 通过 SGLang ForwardContext 和 RadixAttention 调用原型；回放 batch 访问
  未声明字段直接报错，不能偷偷依赖原生完整页表。原生请求行、历史及本次
  写入目标在回放前后完全一致（未初始化 NaN 按相同 NaN 处理）。
- 全块输出对照原生输出；所有场景对照按原逻辑位置建立因果遮罩的 FP32
  参考。沿用 atol=rtol=0.002，最大绝对差 0.00752449；此为绝对与相对
  联合容差通过，不宣称绝对误差全部小于 0.002。
- 每个场景结束时 CPU/GPU 分配器全部回收，无残留 tickets/reservations；
  测试退出后 GPU 无计算客户端。无 SSD I/O，无 MPS/驱动操作。

入口：`test/manual/granulekv/run_sparse_backend_gate.py`。
测试只在测试子进程 monkey-patch 原生 backend 用来提取 fixture 并对照；
计算后的模型继续使用原生输出。第 27 层被映射到独立单层池的第 0 层，
因此不代表跨 28 层的完整请求生命周期已验收，也不代表模型整体 Sparse 生成。
未落盘任何权重或 KV 快照，证据仅日志和 JSON：
`../../experiments/sparse_backend_20261203/result.json`、`layers.json` 与
`../../experiments/sparse_backend_20261203.log`。

复验方式（选择当时空闲的 GPU UUID，使用新的证据目录）：

```bash
source /home/xhk/llm-inference/experiments/strata_a40_20261128_071856/env.sh
source scripts/dependencies/flashinfer-4401/env.sh
export CUDA_VISIBLE_DEVICES=<空闲GPU的UUID>
export GRANULEKV_TEST_RUN=<新的绝对目录>
python test/manual/granulekv/run_sparse_backend_gate.py
```

## 下一项

按既定顺序完善整请求多层状态传递与 Prefill 交接，验证每层不同映射、摘要
更新以及请求完成/取消后排空；之后再接 scheduler 准入和真实 pool 预留。
本阶段没有调整 host 容量策略，尚未启用动态 mix 或 Strata 异步预取。
