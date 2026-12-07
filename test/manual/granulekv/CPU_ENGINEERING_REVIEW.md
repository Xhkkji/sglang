# CPU 工程审查（2026-12-04）

2026-12-07续审见 [MIX_CPU_OVERLAP.md](MIX_CPU_OVERLAP.md)：下文列出的首次建页
二次唯一性扫描、逐缺页重扫LRU、无用CPU补集及每次新建页表缓冲已修正；层后
备份/收尾事件化，原生overlap与32K B4生命周期已验收。下文保留为当时审查记录，
不代表这些旧热点仍存在。Attention plan、真实Q控制依赖和部分必要同步仍保留。

审查基线：SGLang `c038515a8a`、GranuleKV `7ebaa2c`，均在
`xhk/GranuleKV-sglang-cache-linker`；只读参考 vLLM `82816c75c`，
分支 `xhk/bam-GranuleKV-GPU_CPU`。本轮不改生产调度、原生路径或 Dense。

结论：vLLM 曾修复的主要二次成员查询、重复 backing 分类、历史消费者轮询、
逐 transfer 全表清理问题，在当前共享恢复路径已有对应机制，或没有同构的旧实现。
这不表示 vLLM 的所有优化均已逐项移植，也不表示当前 CPU 开销可以忽略。
已确认的 reservation 热点在 `2bb5560180` 修复并通过真实 SSD 验收；本次审查
未找到必须阻止正式计时的另一个同量级热点。先完成原计划的性能边界，不重写调度器。

## 与已有 vLLM 的对应关系

vLLM 以下函数位于 `vllm/worker/worker.py`；SGLang 文件位于
`python/sglang/srt/mem_cache/storage/granulekv/`。

| vLLM 已验证的优化 | 当前 SGLang 对应 | 判断与限制 |
| --- | --- | --- |
| `_reserve_gpu_slots`：wanted set，确需淘汰时才扫描 candidates | `sparse_residency.py::reserve_working_set`，有序 tuple + 一次 key_set，free 不足才扫 victims | 命中/空闲路径已对齐；淘汰候选消费方式仍有差异，见下文 |
| `ad0dcd32d`：`_back_up_layer` 先排除已有 backing，避免每步 canonical 分类 | `sparse_mix_policy.py::VllmMixPrefetch._arm` 的 backed_layers，初次遍历历史，之后只检查预测集；`sparse_execution.py`/`sparse_session.py` 只备份新 KV/更新新增完整页摘要 | 机制对应；仍有预测集和窗口补集构造开销 |
| `ad0dcd32d`：`_poll_host_cache_uses` 只轮询实际在途 H2D，完成即移除 | `sparse_mixed.py` 的 active/groups/completions，`runtime.py` 的 active_reads，完成即退出在途集合 | 不扫描历史消费者；完成票据仍必须逐页校验/发布 |
| `1592f6648`：一次 copy 事件查询复用、CPU source 每实际 copy 释放一次 | `MixedRestore.completions` 按 copy 组管理，shared ledger 标记唯一 pending；共享 waiter 等已有传输 | 没有为每个历史页创建 event/query；仍有同步等待，不等同 vLLM 全异步 fences |
| `352706575`/`eff6fd22b`：物理编号/请求层映射直接查询，避免逐块排序和反向找 owner | `sparse_shared.py` 的 host_indices、`LayerResidency.pages`、`SparsePoolLease` 的物理页列表 | 身份→页状态直接 dict 查找；admission 仍有一次 Tensor 拼接/逐层绑定 |
| `401f4416b`：结束 transfer 一次收集，避免逐项 fence 全表快照/GC | `SharedSparseResourceManager.retire` 每层一次收集 request keys，清理一次 owner；没有旧 vLLM region-fence 全表循环 | 没有照搬无对应结构的补丁；仍有 O(请求历史页×层数) 的退出检查 |
| `38ce4f7eb`：读取准备/READY 使用局部集合消除二次成员查询 | host_only frozenset、页映射 dict、工作集 key_set，按本次票据发布完成 | 保留提交顺序；不为了加索引引入第二套缓存目录 |

## 仍有开销，但本轮不盲改

- `LayerResidency.acquire` 首次插入页会扫描现有页以防 host_slot 重复，批量
  建立目录有 O(N²) 检查；原生 host pool 本身采用切片分配/延迟归还合并，
  没有 vLLM 旧版空闲槽列表的二次成员查找，但本地 ledger 的额外唯一性检查
  仍存在。它发生在 admission/首次建页，不是每层每步恢复；不能称已全部线性化。
- `_allocate_gpu` 在池满时每分配一个缺页都会重新扫描/选择 LRU，未像 vLLM
  一次 reservation 消费同一候选迭代器。当前32K历史加B2/512私有尾页总数
  小于2135槽，不是这轮固定容量下的主要路径；更大上下文/更小缓存前应复核。
- `sparse_batch.py` 每层等待一次 Attention 完成，`sparse_session.py` 的尾部备份
  和 `sparse_mix_policy.py` 的 backing 建立也有同步点；`sparse_attention.py` 在
  复用 wrapper/metadata 前再等待。这比 vLLM 的事件/fence 调度保守，但负责保护
  reader、目的槽、backing 与摘要的实际可见性，不能只删 synchronize。
- `CompactAttention.run` 每层建立 indptr/page indices、复制页表并重新 plan；
  目前是 eager 正确性路径，未接 CUDA graph 或稳定 metadata buffer 复用。
- `plan_window` 仍生成预测并集/历史补集；已建立 backing 时虽然不重复读取补集，
  仍有线性 Python 元数据工作。`_wait_pending` 只在遇到 pending 页时查找当前
  活跃窗口；不是每次轮询扫描全部历史，但也不是全局 O(1) 反向索引。
- runtime 的 0.5/1ms 查询/队列等待可能贡献延迟；它只查 daemon 共享状态，
  不运行原生 CQ poll。暂无依据另造 IO 调度器或忙轮询。

这些差异先用真实服务时间判断必要性。正式计时期间不注入 profiler、逐层参考或
回读；若需要分项采样，另跑诊断并明确不混入正式样本。一次测量不能证明稳定加速。

正式GPU测试全部结束后，独立CPU小测使用实际 `LayerResidency.acquire`，
2047个共享历史页、28层、3次重复：首次建立目录耗时2.311/2.265/2.243秒，
第二owner共享绑定0.0467/0.0459/0.0456秒。证据为
`../experiments/mix_formal_32k_512_20261204/acquire_cpu_probe.{py,json}`。
这只测ledger绑定，不是完整admission，也不能把两个独立实验时间直接相减归因。
它证明首次唯一性扫描仍有可见成本，值得后续冷TTFT优化；但该段不在持续decode
每层每步重复。本轮96.53秒cold B1与167.51秒cold B2已通过，不为这段开销扩展
持久索引或改变生命周期；更大上下文之前必须重新评估其二次增长。

## 上游与 Strata 边界

本次 fetch 后 upstream/main 为 `7432aea115`。相对此前 `b584b00bcc` 的新增
提交为 NPU 测试与 ModernBERT 支持，没有解决本地 GranuleKV Sparse 专用路径
的 CPU 热点；本轮不升级或回移不相关提交。已有 HiCache File/KVCR storage
backend 也不能替代实际 Q 驱动的 Sparse 页引用/预取生命周期。

`MixWindowPlan`/`plan_layer` 负责逻辑选块与放置计划；
`prepare_layer`/`finish_layer` 和 `sparse_batch.py` 负责执行、事件及请求进度；
`MixedSparseTransport`/runtime 负责真实数据搬运，daemon 使用原有 submit/status/complete。
这些边界留给 Strata 的窗口/预取时机/放置决策适配。
当前共享恢复工厂仍直接构造 `VllmMixPrefetch`，**不是已经完成可切换的 Strata 实现**。
后续只在计划/工厂边界接入经核实的 Strata 策略；不让策略接管 owner/refcount/DMA，
不把原生 SGLang 策略混入 GranuleKV，也不新增用户策略开关。

正式计时方法与结果记录在 [MIX_REPRODUCTION.md](MIX_REPRODUCTION.md)。
