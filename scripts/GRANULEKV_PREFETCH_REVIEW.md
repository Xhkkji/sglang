# 层级预取与 GPU_CPU 复现接口审查（2026-12-03）

## 范围与版本

当前同步Sparse验收基线为SGLang `3d10c0df70`，GranuleKV `6423405`，
均已在远端`xhk/GranuleKV-sglang-cache-linker`。本轮不升级工作分支整体依赖。
旧vLLM参考：`xhk/bam-GranuleKV-GPU_CPU`，`82816c75c`。
上游已通过SSH获取到`1aef836149b2604c9127abc020a897c46748c14f`；HTTPS连接失败，
未改remote配置。检查了该版本L2TransferEngine、HiCache控制器及新增HiCache提交。
本轮新增的KVShard File backend、AMD GTT容量限制、测试端口隔离等不提供
请求级Sparse预测/实际纠错/页引用生命周期的替代实现，不为此大范围回移。

## 旧 GPU_CPU 的实际语义（纠正前次口头规划）

旧`vllm/worker/worker.py::_correct_hierarchical_layer_one`明确执行：
GPU常驻命中 → CPU staging/backing命中后H2D → SSD缺页纠正 → GPU Attention。
`_correct_bounded_batch`先预留实际工作集，恢复backing，再构造GPU逐层物理页表。
CPU在这条链路中承担缓存、中转和写回源；没有CPU Attention/GPU Attention的
部分结果合并。vLLM树内通用MLA merge kernel不等于GPU_CPU调用链使用了它。
因此复现目标应为混合SSD目的地 + CPU缓存/H2D + GPU Attention，不新增CPU
Attention或LSE结果合并。历史交接中“CPU/GPU计算结果合并”不是已验证旧路径，
应以本次调用链审查为准。

`solidattention.py::predict_restore_blocks`使用上一轮实际选择缓存或上一轮Q：
候选页数量/预算不变时复用实际反馈；变化后以上一轮Q重算最新min/max摘要。
`hierarchical_io/sparse_policy.py::build_sparse_restore_plan_feedback`把无历史预测
表示为空选集，实际消费路径补取，不能把它解释成Dense。
`worker.py::_wait_for_hierarchical_layer`在层窗口边界提前提交下一窗口，再检查实际
块驻留；CPU拷贝、GPU槽复用及dirty写回均依赖完成事件。

## SGLang 与 Strata 边界

- 原生L2TransferEngine已经提供layer_mapper、独立搬运流及完成事件；CPU/H2D
  阶段复用它，不复制传输内核。
- GranuleKVRuntime已有read_sparse_async，可携带每层GPU/CPU目标，沿用其
  DMA完成Future；目标页/SSD引用仍由引擎所有。
- 原生LayerDoneCounter代表原生完整层恢复，不适合直接标记Sparse子集。
  Sparse保持owner/generation/step/layer/epoch完成票据，未来Strata只调度这些工作。
- 前缀匹配、页/分块规则与scheduler优先级不变。具体预测与调度放在
  storage/granulekv/sparse_prefetch.py，通过专用会话注入，不新增生产开关。

## 下一阶段验收约定

固定window4/lead1，先仅SSD→GPU。预测命中/漏取/多取不改变当前Q实际选集。
预测I/O结束前禁止回收；误取页需完成后释放预留，实际选集随后可淘汰它，
避免预测+实际要求两倍GPU容量。纠错读取优先于排队的预测读取。
取消先排空，未知DMA状态保留目标与租约。上一轮Q的固定缓冲计入准入预算。

正常驻留可能让预测块全部已在GPU，不能把这些命中算作预取I/O收益。记录
resident_predictions、submitted_pages、transferred_hits/extras、实际同步补取量。
无CPU backing裁剪、无PD分离、无CUDA graph扩展。当前总开关与dense/mix不变；
动态GPU_CPU正确性验收后才启用生产mix。
