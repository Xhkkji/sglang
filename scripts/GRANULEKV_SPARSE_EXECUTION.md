# Sparse 同步执行器检查点（2026-12-02）

后续进展：请求级全层模型与真实49盘1K/8K、B1/B2同步过渡验收已通过，
见[最新验收记录](GRANULEKV_SPARSE_TRANSITION.md)。下文保留本检查点当时的边界。

本检查点属于原计划的同步 Sparse 阶段，完成**独立执行器及真实 I/O 验证**。
尚未接入 SGLang serving 的准入、分配、批处理和请求撤回，不能宣称完整阶段 2
或 GPU_CPU Mix 已完成。生产 `mix` 仍为固定层混合，native / Dense 未修改。

## 调用与 Strata 边界

`SparseSelector` 产出选集 → `SynchronousSparseExecutor.run_layer` 保留实际工作集
→ 缺失页从 CPU/SSD 恢复 → 写入本次 K/V → `CompactAttention` → 新页 D2H
→ 解除本层工作集 → 所有层完成后推进请求逻辑进度。

- CPU→GPU 使用原生 `L2TransferEngine` / `L2Transfer.layer_mapper`，选择本层搬运。
- SSD→GPU 使用已有 `GranuleKVRuntime.read_sparse_async`；SSD 写入仍从 CPU 发起。
- `acknowledge` 只在实际完成后发布页就绪；超时、异常保留 tickets 与目标，
  拒绝重复及跨层/代次完成，不能将超时当成 DMA 已结束。
- `LayerExecution` 返回 owner/generation、step、layer、实际选集和各来源页数；
  后续 Strata 调度可以利用这些信息安排预取。选块策略和数据搬运相互独立。
- SSD key 使用 `namespace + content identity` 的稳定摘要；请求 owner 不参与 key，
  同一完整前缀可共享，而不同模型或 KV 格式不会碰撞。
- 不把稀疏选集映射成原生完整 radix 前缀，不推进原生 `LayerDoneCounter`。
  当前全同步等待是正确性阶段的选择，尚未实现计算/搬运重叠或性能优化。
- `persist` 要求所有层的同一完整页都有 CPU 副本，再用现有全层写回接口提交；
  未满尾页不会写入 SSD。运行时仍负责已审核范围和 SSD 目录租约。

## 验收

在 xhk 的 `sglang-strata-a40` 环境、FlashInfer #4401 私有修复副本上：

- CPU 回归 **140 项通过**，包含未知完成、跨层代次、重复完成、命名空间隔离和
  admission budget 契约。
- 模拟 SSD 和真实 49 SSD 各完成 **32 个层步骤**，两层、两个共享前缀请求
  交替推进；每层 GPU 租约仅 **10 页**，历史持续增长，实际发生驱逐和恢复。
  这是执行器级双请求测试，不等于 serving 的并发 B2 模型验收。
- 覆盖 1/16/17/33 Query、部分尾页、GPU 命中/CPU 恢复/SSD 恢复、完整页
  CPU 写回和 SSD 独立目标读回、结束后所有 CPU/GPU 页及 DMA 的回收。
- KV 恢复和写回读回逐字节一致；独立原逻辑位置/因果遮罩 FP32 Attention
  对照通过 `atol=rtol=0.002`，最大绝对误差约 0.000479。
- 真实最终运行 CPU WRITE **262144 bytes**，SSD→GPU **278528 bytes**，
  SSD→CPU 校验读回 **131072 bytes**，历史 H2D **57344 bytes**。
  与前三项实际 I/O 分开统计，不能因 runtime 的旧统计口径漏记 H2D。
- 只使用 BDF `0000:49:00.0`、序列号 `PHAO235601Q31P9EGN` 已审核区间
  `[4096,2147487744)`；没有切驱动。最终 DMA close、私有 MPS stop 完成，
  49 保持 BaM，c9/cb/cc 保持 nvme。
- 首次小测试池多了原生保留页，导致存储长度不满足已有 64KiB DMA 约束；
  在任何 SSD 操作前被拒绝。改为 496+16 个物理 token 的测试池后通过，
  没有放宽 Layout 的对齐检查；保留首次日志。

证据：`../experiments/sparse_execution_20261202/summary.json`、
`mock-final/result.json`、`real49-final/case/result.json`、`cpu-final.log`。
本轮不是 Qwen serving 验收；此前 Qwen 1K/8K 测的是 native resident KV 上的
Attention 适配，不能与本轮小池 I/O 测试拼成完整模型链路已通过的结论。

## 正式接线发现的计划遗漏：请求撤回

本机 `schedule_batch.py::release_req` 在 PD 混合场景下调用
`release_kv_cache(..., is_insert=False)`，随后 `Req.reset_for_retract()` 清空
prefix 与 committed 进度，重新排队计算；只有 PD decode 的特定分支保存恢复副本。
这与取消后结束不同：撤回的请求还需要继续输出。

参考 vLLM GPU_CPU `worker.py::_prepare_host_backing_forward` 明确拒绝
`computed < previous[1]`（request rewind），要求 fresh request generation，
并在准入时检查 prompt+max-output 的完整 CPU backing 容量。
因此不能以“vLLM 已跑通”推定现有 Sparse 状态机支持 SGLang 原生撤回重算。
直接接入会让原生逻辑进度归零，而 Sparse 的私有尾页、逐层映射和完成代次仍在。

已核对最新上游 `80cd98f56c`：有 `RequestRetirer` 等生命周期重构，但这不是
本接入的逐层 Sparse 恢复实现。通用 `SparseCoordinator` 的 host 释放仍有 TODO；
`qwen_sparse_attn_backend.py` 面向带 indexer 的 Qwen4-Exp，并非当前 Qwen2.5 GQA。
没有整体升级或回移这些大范围重构。

用户已确认本轮采用专用准入预留：容量不足的新请求等待，单请求超过机器支持
上限则明确拒绝；已接纳 Sparse 请求保留生命周期资源，不走原生 release-and-recompute
撤回。native/Dense 的撤回策略不变。当前新增 `SparseAdmissionController` 仅实现
GranuleKV 私有的容量预算、generation 检查和释放契约，尚未接入 scheduler，
也还未绑定真实 pool 分配，因此不能宣称准入预留已经在服务中生效。

下一步只在 GranuleKV 专用适配层接入这个契约：候选请求不满足容量时留在原生
waiting queue；实际 admission 成功后才创建 Sparse owner/leases；finished/abort
排空后释放；若调度器要求撤回已接纳 owner，则拒绝 release-and-recompute 路径。
不改变 SGLang 前缀匹配、批次排序、chunk 规则及 native/Dense 实现；生产 `mix`
语义等完整 serving 模型门禁通过后再统一启用。
