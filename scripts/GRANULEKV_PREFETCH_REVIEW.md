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

## SSD→GPU层级预取实现及短序列验收

`LayerWindowPrefetcher`按window4/lead1提交当前与下一窗口，只在scheduler线程发布
owner/step/layer/epoch票据。前一步选集候选边界不变时直接复用；新增整页时，
`SparseSession`以上一步Q与最新摘要重新评分，固定Q缓冲计入准入预算。
当前层仍独立生成实际选集，预测完成后释放预留再交由同步执行器补取，避免
预测与实际两份工作集要求两倍容量。预取读为队列priority1，需求读priority0；
已在设备上执行的I/O不强行中止。未知完成状态保留所有票据/目标。

注入仍只在测试组合入口使用，没有新生产开关，GranuleKV核心无改动。
常驻命中并不构成预取收益：自然驻留1K案例预测页全部仍在GPU，实际提交预取为0。
测试另以`GRANULEKV_TEST_EVICT_PREDICTIONS=1`模拟step间干净整页被逐出（只在测试中，
检查全部DMA/消费已结束，不改变生产LRU），强制覆盖实际预测读与误预测纠错。

验收：xhk sglang-strata-a40 + 既有FlashInfer overlay；170项CPU回归通过，
包括窗口边界、不重复提交、超限跳过、取消排空、错误Future、跨层陈旧票据整组拒绝、
代次拒绝、需求/预测优先级。28层合成持续追加通过。
真实Qwen模拟SSD自然驻留与强制缺页均通过，B1/B2实际选集摘要和生成token与
同步参考完全一致；部分尾页、chunked Prefill、只生成1 token、运行中取消、排队、
超限拒绝均通过。自然驻留证据：`experiments/sparse_prefetch_model_20261203_1k/`；
强制缺页：`experiments/sparse_prefetch_cold_20261203_1k/`。

真实49盘`experiments/sparse_prefetch_real_20261203_1k/case/result.json` PASS：
1K/32 B1/B2 +上述生命周期，5,404次请求层执行，实际选集及输出同同步参考。
1,295个预测窗口、69,130个预测读取页，其中56,280页命中实际选集、12,850页多取；
需求路径另有15,941页SSD同步读取。每请求最多预留8层（当前/下一窗口），全部预测
窗口在消费检查时完成。此统计仅证明提前完成，不证明GPU kernel时间重叠或加速。
647个写回整页全部独立CPU读回相同，严格内存检查、DMA关闭、MPS停止均通过。
仅49的已批准2GiB区间；不切驱动，不触及保护盘。8K/512仍待独立验收。

## 8K/512独立长序列验收

`experiments/sparse_prefetch_real_20261203_8k/comparison.json` PASS。
真实49盘B1/B2与独立同步模拟SSD参考的生成token、逐层实际选集SHA256完全相同。
42,924次请求层执行；10,710个预测窗口、724,801页实际预测读取，
482,583页命中、242,218页多取，需求路径245,033页同步补取。
每请求最多预留8层；1,629个写回整页（1,494,614,016字节）全部读回一致。
真实I/O共SSD→GPU 31,779,520,512字节，使用测试强制逐出制造缺页，不作为性能结果。
严格内存门禁通过，DMA关闭、退出码0、自有MPS停止、前后驱动状态相同。
49仍为BaM，其他三个保护盘仍为nvme。该阶段实现完成，继续固定层GPU_CPU恢复。
