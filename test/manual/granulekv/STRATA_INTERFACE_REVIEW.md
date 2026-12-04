# Strata 与现有 Mix 的接口核对（2026-12-05）

同日后续：用户将目标明确为A40上复现Strata并与GranuleKV并行接入。
最新上游审查（`95fd43809d`）、OSDI正式版核对、两级路线与PR判断见
[Strata基线与路线说明](../../../scripts/STRATA_BASELINE_AND_ROUTES.md)。
`balanced_batch`现已原样抽到`sglang.srt.managers.strata_policy`，旧GranuleKV
路径兼容导出；原生适配无需依赖Sparse生命周期。仅整理入口和代码归属，未启用
实际调度。下文“两个开关不变/没有Strata入口”等为此前阶段记录。

## 结论与本轮交付

现有 vLLM GPU_CPU 主链路已经迁移到 SGLang：原生 Prefill → 全历史写 SSD →
清 GPU/CPU → 动态窗口预测并集到 GPU、补集到 CPU → 实际 Q 纠错/H2D →
批量 GPU Attention → 新 KV 写回/排空/释放。32K/512、B1/B2、cold/hot 的
正确性和正式 Engine 服务计时已有验收。CPU 不执行 Attention。
尚缺的受控小 GPU 池压力覆盖已改进工具，真实 GPU 运行待补，不阻塞独立代码开发。

本轮实现 `storage/granulekv/strata_policy.py` 的三个纯接口：

- `snapshot_pages`：从现有 LayerResidency 复制不可变视图，不申请页，不发布就绪。
- `batch_cost`：按 ledger（层/池）和完整 PageKey 去重 GPU/CPU/SSD 历史页；
  私有 owner/generation、namespace/salt 均保留，在途与缺失单独计数。
- `balanced_batch`：论文 Algorithm 1 的请求选择顺序；容量、bundle-hit、
  loading-bound 由调用者以只读 predicate 提供。首请求优先、共享上下文优先、
  加载重请求先延后再填余量；每次加入都检查容量，未选队列保持 FIFO。

另实现 `strata_adapter.py` 的共享restore候选适配与影子批次提案：输入必须是
已有匹配结果（record/history/tail），不重新定义prefix命中。catalog-only页检查
目录valid状态和原有catalog租约，再生成SSD来源视图；有ledger时读取实际状态。
只读核算共享host页去重、私有tail/output页、SSD可回收槽、已活动GPU工作集和
完整Sparse池能否申请；quarantine、未知populate staging、pending页均拒绝提案。
`propose_batch`把这些约束接入纯策略，返回候选/保留队列，不调用try_acquire。

这些接口在 CPU 上验证，**未启用实际调度策略，默认 Mix 不变**。
不是 Strata 全部接入或性能验收；没有新增生产开关，没有修改 GranuleKV 核心。
没有把“只读元数据”说成真实SSD验收。GPU/CPU放置仍由现有 `MixWindowPlan`
和 `VllmMixPrefetch` 决定；批次选择与逐层取块是不同策略层。

## 版本与上游现状

审查基线：SGLang `b113f44d87`，GranuleKV `8fe6588`；均为
`xhk/GranuleKV-sglang-cache-linker`。vLLM只读参考为
`xhk/bam-GranuleKV-GPU_CPU` / `82816c75c231ccf26873d81b881627f4630139e3`。
本次获取并审查的上游快照为 `3f85a4d36a`，没有整体合并上游。

| 上游机制 | 复用判断 |
| --- | --- |
| [异步外部查找 #48820](https://github.com/sgl-project/sglang/commit/485bbd3f9093d691f7b35443a31eec39885c605e) | `submit_lookup`、lookup/load两个Future、取消后等待terminal再释放anchor。可参考生命周期；本机GranuleKV目录是本地元数据，没有理由照搬额外远程lookup线程。 |
| 排序时每请求只查一次外部缓存 `a75edb3f14` / #51502 | 适合未来候选视图缓存，避免每轮重复昂贵查找；当前新策略尚不进入热路径。 |
| `SchedulePolicy._compute_prefix_matches` | 用waiting queue临时radix树标记相同未缓存前缀的后续请求。保留现成匹配；不等于论文同时覆盖in-queue/in-flight的transient节点生命周期。 |
| SPF/UniBoost `99e4233f63` / #35637及相关修复 | 按剩余prefill工作、到达时间、老化/尾延迟排序，部分复用队列前缀去重；并非Algorithm 1的聚合加载/计算比、bundle-hit及deferred补批。不能改名冒充Strata。 |
| `PrefillDelayer` | 已有周期/聚合/TTFT/等待上限等延后机制；没有证明它与当前GranuleKV真实pending IO相连，不能直接当作bubble filling。 |
| L2TransferEngine、layer completion events | 继续复用已有搬运和完成事件。Sparse子集不能伪装成原生整层/完整前缀已就绪。 |

## 论文要求与具体差距

依据：[Strata v1](https://arxiv.org/html/2508.18572v1)，§4.3.1–4.3.3、Algorithm 1。
本地原文快照位于 `../experiments/strata_interface_review_20261205/`。

1. **Delay hit**：论文以in-queue/in-flight transient节点记录即将生成的KV，命中
   超阈值者延后到下一轮前部。当前Mix的实验先populate，再restore，正文已经在
   SSD，不再有这一阶段的正文Prefill计算；因此不能把“等待SSD DMA”直接称为
   同一种delay hit。未来面向真实服务的混合cold-miss/restore队列需要原生匹配
   与真实完成事件，不能在第二套策略里再发明前缀命中规则。
2. **Balanced batch**：本轮纯策略顺序已实现。仍要由engine提供候选只读视图、
   层页去重、查询/计算量和容量预估；估算GPU/CPU/SSD各条路径的实际成本。
   论文默认ratio100依赖硬件/模型，不能直接当A40的字节/时间阈值。
   CPU/SSD页数仅是来源统计，不能无视Mix目的地和CPU补集的实际搬运。
3. **Bubble filling**：等待prefill加载时选择安全的decode批次执行。
   当前Mix仍在forward内按层检查就绪/纠错；只有独立daemon并不自动产生这种
   scheduler级重叠。必须先让候选prefetch在forward外拥有真实完成句柄和资源保留，
   才能调度另一个batch填空。删除synchronize或仅调整window不是该机制。

论文模型为Llama3.1-8B、Qwen2.5-14B-1M、Llama70B（TP4）；H200和GH200测试。
本机Qwen2.5-7B/A40先验证机制和已有链路，不能直接宣称复现论文性能数值。

## 生命周期与后续接入点

策略只接收只读视图，返回请求顺序/逻辑页决策。视图不是租约或完成票据；执行时
必须重新检查代次、状态和容量。底层snapshot只接受已有ledger中的页；新adapter
解析catalog-only候选时必须核对现有catalog租约，不能从裸SSD字节猜测可用前缀。

| 职责 | 保留的实现/约束 |
| --- | --- |
| 原生token匹配、page边界、尾部重算 | 原生请求prefix规则 + SparsePrefixCatalog既有身份；不重写radix |
| 请求排序/批次平衡 | 新独立纯策略；adapter仅接GranuleKV共享restore队列 |
| 每层实际选择、预测窗口/目的地 | SparseSelector、MixWindowPlan、VllmMixPrefetch；保留vLLM反馈语义 |
| GPU/CPU/SSD容量与共享引用 | SharedSparseResourceManager、SparseBlockStore；预测不能绕过准入 |
| 在途目标保护/完成发布/取消排空 | LayerResidency、MixedSparseTransport、SparseSession；scheduler线程发布 |
| 实际SSD IO | 现有GranuleKVClient → 独立daemon → 原executor；不新增IO调度器 |

`SparseEngineCoordinator.prepare_restore_batch`当前显式构造VllmMixPrefetch，
而构造函数的`prefetch_factory`用于旧路径；后续为共享路径提供独立注入点，
不能直接把旧factory接过去导致策略意外回退。原生和Dense路径不参与新排序。
保留两个产品开关：native/granulekv、dense/mix；本轮没有添加Strata开关。

下一阶段顺序：

1. 候选adapter与影子提案、实验scheduler观察点均已完成CPU验收；下一步运行
   真实模型观察准入/释放和来源统计。观察只扫描队列前64个候选，仅在restore
   批次准备处执行，不在每层decode重建全队列，不改变默认执行。
2. 成本与候选正确后，在独立实验入口注入balanced batch，真实B1/B2/共享及不同
   前缀/容量不足/取消门禁后，再决定默认接入。尚未实现上述scheduler注入。
3. 再处理in-flight依赖和bubble filling；可继续现有异步IO，不重写GranuleKV。
   前两步不能冒称论文整套已完成。真实GPU压力与这部分集成验收在GPU空闲后补齐。

CPU验收：27项策略和18项适配测试通过，包括原ledger快照无副作用、层/namespace/私有代次
隔离、pending不当作ready、完成前后混合视图拒绝、算法顺序、容量和20组固定随机
队列的无丢失/无重复/FIFO性质。适配测试使用真实SparseBlockStore/LayerResidency
类，验证目录失效/丢租约、各级容量不足、活动请求、pending完成前后状态和无分配/
无pin副作用。这不是模型输出或加速结果。

## 实验观察连接（同日继续完成）

新增 `test/manual/granulekv/strata_shadow.py`，通过实验runner的
`--strata-shadow`显式安装观察器。只允许restore阶段，拒绝污染performance阶段。
观察器读取待运行队列、原生`_compute_max_prefix_len`及同一catalog匹配函数，
输出 `strata-shadow.jsonl`：候选、提案、真实batch、是否相同、逐请求/批次来源
计数、容量快照、观察耗时。保留真实batch返回值，提案不同也不改队列。

为避免复制匹配规则，仅把原`prepare_restore_batch`中的catalog匹配原样抽成
`SparsePrefixCatalog.match_restore`，原路径与观察器共用；没有更改token/page
规则或匹配结果。20组固定随机种子、400个案例对照原内联逻辑，记录选择完全一致。
另3项观察器测试覆盖：无请求初始化/分配副作用、unsupported只记录不自行拒绝、
提案不同仍返回原batch。此前已完成的45项纯策略/adapter测试保持通过。

影子模式没有加载/计算成本标定，`loading_bound`固定false，只观察容量和bundle
顺序，明确标记`calibrated=false`；不能将其当作balanced batch已改善性能。
GPU空闲后的短压力门禁可追加 `--strata-shadow` 合并收集观察，测试入口仍使用
真实SSD。默认脚本和生产factory没有启用此观察器；两个产品开关不变。

后续用真实候选与服务trace标定成本，验证实际排序及取消/排空，再接delay-hit/
bubble filling。当前没有为追进度编造A40阈值或移除层级完成屏障。
