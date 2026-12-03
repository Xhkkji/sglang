# 固定层 GPU_CPU Sparse 恢复检查点（2026-12-03）

最新结论：正式`granulekv --policy mix`已通过本文件末尾列明的门禁并接入。
以下按验收阶段记录；阶段中的“未启用”仅描述当时状态。

## 已实现的边界

沿用原计划的分阶段验收：SSD→GPU层窗口预取的1K及8K门禁已通过，
本检查点只增加固定层目的地与CPU缓存/H2D，不引入CPU Attention或结果合并。
原生前缀、分块、scheduler排序没有改动；GranuleKV核心未修改。
生产factory仍保持既有native/Dense/固定层mix。新路径通过测试组合入口注入，
不增加生产开关，不宣称动态GPU_CPU或完整Strata已完成。

- `sparse_placement.py`：独立FixedLayerPlacement，优先GPU命中、有效CPU命中；
  真正SSD缺页才按层选择SSD→GPU或SSD→CPU。验证采用偶数层直达GPU、奇数层CPU，
  因而每个4层窗口能包含两种目的地。这不是原生产mix的“前4层直达”策略。
- `sparse_mixed.py`：引擎所有的两阶段状态机，一批GranuleKV读取可混合CPU/GPU
  描述符；SSD_CPU完成只能发布host_ready，再申请独立H2D票据；GPU就绪必须等待
  H2D完成。跨层整组检查owner/step/epoch/physical slots/预留后才发布各阶段。
- `sparse_execution.py`：H2D复用原生L2TransferEngine和layer_mapper。实际Q选集
  未被预测覆盖的页走同一混合传输契约并同步补取，Attention仍完全在GPU执行。
- `sparse_prefetch.py`：同一个window4/lead1调度器注入混合传输；scheduler线程
  在消费层之前推进已完成SSD窗口的H2D。不从I/O线程改引擎账本，也不混用原生
  LayerDoneCounter。错误预测须完成传输后才能释放，取消先排空两个阶段。
- `sparse_session.py`/`sparse_engine.py`：持有并关闭传输组、汇总计数。
  未知DMA或CUDA完成状态保留票据、物理页和资源租约，禁止假装完成后回收。

CPU全量backing的资源预留仍保留，动态CPU淘汰/容量优化尚未实现。
正常CPU副本有效时不会为制造“混合I/O”而重复读取SSD。
下一步是8K/512长序列验收，再审查生产mix接线和后续调度适配，不能跳过验证。

## 验收

xhk的sglang-strata-a40环境、既有FlashInfer overlay、空闲A40。
177项CPU回归通过，包括混合目的地、CPU命中不读SSD、两个阶段独立完成、
取消排空、SSD/H2D未知状态保留、跨层陈旧票据整组拒绝和代次拒绝。

真实Qwen2.5-7B-Instruct FP16、28层/page16、1K输入/32输出：

1. `experiments/sparse_mixed_host_20261203_1k/`：模拟SSD、GPU干净页逐出但保留
   有效CPU副本；85,099页通过H2D恢复，额外SSD历史读取为0。
2. `experiments/sparse_mixed_cold_20261203_1k/`：模拟SSD、同时使CPU副本失效，
   先保留独立KV oracle再用NaN污染目标内存，防止假完成或陈旧数据蒙混过关。
3. `experiments/sparse_mixed_real_20261203_1k/case/result.json`：同样缺页/NaN
   检查运行真实49盘，PASS。1,295批CPU/GPU混合提交，SSD→GPU 41,506页、
   SSD→CPU 40,429页、H2D提交/完成均43,593页；包含CPU命中3,164页。
   CPU写回593,625,088字节，647个整页全部读回与独立oracle相同；
   SSD→GPU 1,360,068,608字节，SSD→CPU含最终读回1,918,402,560字节，
   H2D完成1,428,455,424字节。5,404次请求层执行，4,536次批次层参考检查。

上述三组B1/B2生成token与逐层选块摘要均与同步Sparse参考完全一致；
每层实际GPU K/V逐字节一致。FP32参考采用既有atol/rtol均0.002，未放宽阈值。
非对齐尾页、分块Prefill、单token结束、运行中Abort、容量等待和超限拒绝均通过；
GPU/CPU/SSD资源全部归还。真实测试DMA关闭、退出码0、自有MPS停止、libnvm引用0，
前后驱动相同，49保持BaM，保护盘仍nvme。仅使用批准的[4096,2147487744)区间。

测试环境变量GRANULEKV_TEST_MIXED/COLD_CPU/EVICT_PREDICTIONS仅用于验收，
不是新生产开关。强制逐出和独立全量oracle是测试压力条件，不代表生产性能；
没有宣称计算/搬运重叠收益，也没有写KV大快照文件。

## 正式接线审查（factory仍未启用）

- 生产factory当前在HiCache初始化后创建Dense式GranuleKVCoordinator；Sparse
  应在既有dense/mix分支处互斥创建自己的runtime/store，不能同时占用49盘。
- 测试使用独立host池；生产若复用HiCache host_pool_group，需在准入时按原生
  evict_host接口处理原生节点占用的容量，不能只看Sparse自己的host_reserved。
  页归属仍由原生allocator与SparseHostLease分别维护，不复用未锁定的节点页。
- UnifiedRadixCache.reset会清空原生host池；必须先证明Sparse无活动请求/票据。
  release_host_resources需先关闭Sparse SSD/H2D，再销毁共享host池。正常退出、
  Abort、flush均需从正式入口重新验证，不能用测试中的手动close替代。
- 正式Mix仍限定已验证的eager、TP1、全Attention/page16；launcher只派生对应
  参数，不新增用户开关。native与Dense分支保留。
- 默认Sparse预算32时，Qwen28个query head的安全工作集上界为901页；8K Prefill
  交接峰值至少需(512+901)*16=22,608 GPU token槽。现launcher固定20,000不足，
  不可照搬测试budget=1或削弱准入边界来“跑通”。需在正式接线时统一核对实际
  GPU容量/交接峰值与实验配置；本次真实门禁使用40,048槽、budget=1压力条件。

这些是下一阶段必须验收的接线事项，不是本检查点已经提供的生产功能。

## 共享HiCache host池与收尾接口检查点

新增SparseEngineCoordinator.reset/close：flush前拒绝活动/隔离资源；关闭先逐请求
排空预取和H2D、归还租约，再关闭runtime。任何会话失败均保留登记，不继续销毁。
SparseHostLease分配不足时只调用原生evict_host接口请求短缺容量，仍不足则正常等待；
没有自行释放原生节点、改变锁或改写原生淘汰规则。生产树的reset/close入口仍未接线。

181项CPU回归通过；测试组合真实HiCache host_pool_group，
`experiments/sparse_mixed_shared_20261203_1k_v3/result.json` PASS：
1K/32 B1/B2与同步Sparse的token/选集摘要一致，完整生命周期与KV检查通过。
原生GPU前缀仍可持有合法CPU副本，验收以空闲host+原生节点持有量守恒并验证页不重叠；
不会误把原生缓存容量计为Sparse泄漏。前两次共享池试验的失败来自测试收尾：
v1未先start_writing，v2错误要求原生CPU副本全部逐出；未调整模型数值阈值。
测试每页oracle读取缩小到对应页，保留所有逐页KV比较；优化后独立1K复验通过
（`experiments/sparse_mixed_oracle_20261203_1k/`）。8K在此前已启动，仍使用旧版
较慢的全历史oracle读取；生产传输实现未因此改变。

## 独立Sparse装配函数（生产分支尚未调用）

`sparse_factory.attach_to_hicache`复用原生host_pool_group和GPU allocator，创建唯一
Sparse runtime/store、资源准入、层预取、固定目的地策略与Attention适配。
模型几何从model_runner获取，摘要/工作区预算受剩余GPU显存上限约束；不复制
HiCache搬运内核或增加用户开关。调用前拒绝非eager、overlap、mixed chunk、
抢占、TP/PP>1、不匹配的池布局及已有Dense/Sparse运行时，避免重复占用SSD。

189项CPU回归通过。`experiments/sparse_mixed_factory_20261203_1k/result.json`
使用此装配函数及共享HiCache池完成Qwen 1K/32 B1/B2和全部生命周期门禁，PASS；
token/实际选集摘要匹配同步Sparse，647整页写回读回一致。该验收使用模拟SSD。
原生产factory未调用此函数，生产mix和启动脚本仍未改变；不将函数级装配验收
宣称为正式服务入口、默认budget32长序列或HTTP关闭验收。

## 原生树可选生命周期委托验收

UnifiedRadixCache只增加默认None的granulekv_sparse及reset/release_host_resources
可选委托：先完成Sparse守卫/关闭，再清空或销毁原生池。默认native/Dense路径
仍没有Sparse实例，不改变前缀匹配或分块。生产factory仍未安装Sparse。
193项CPU回归通过，包含未知DMA阻止原生池回收、关闭顺序检查；真实Qwen测试
`experiments/sparse_mixed_tree_20261203_1k/`经原生树reset入口完成共享池全生命周期，
B1/B2 token/选集摘要与同步参考一致。原有native和Dense 1K/32 populate/cold/hot
回归均PASS（`sparse_mixed_{native,dense}_regression_20261203/`），正常退出。

## 共享池固定层Mix的8K/512模拟SSD验收

`experiments/sparse_mixed_factory_20261203_8k/result.json` PASS，B1/B2生成token及
逐层实际选块摘要与同步Sparse完全一致。42,924次请求层执行、28,616次批次层
FP32参考检查；1,629个写回整页全部独立读回一致，全部Sparse资源归还，
剩余原生host副本按树节点唯一持有量核账。混合SSD目的地和两阶段H2D、误预测
补取均被强制缺页覆盖。证据属于模拟SSD；真实49盘同规格B1已完成但B2仍在
运行旧版较慢oracle，未宣称真实8K门禁完成。生产入口仍未启用新Mix。

## 真实49盘8K/512固定层Mix门禁完成

`experiments/sparse_mixed_real_20261203_8k/case/result.json` PASS：B1/B2生成token
与同步Sparse完全一致，逐层选块SHA256相同。42,924次请求层执行、28,616次
批次层FP32参考检查；1,629个写回整页全部独立读回一致。10,710批混合提交，
SSD→GPU 491,873页、SSD→CPU 476,954页；H2D提交/完成均477,961页。
每请求最多预留8层，误取/漏取经实际Q纠正，不改变选集。退出码0、DMA关闭、
自有MPS停止、模块引用0，前后驱动相同。仅49的已批准2GiB范围。

本轮使用旧版测试oracle，逐页比较反复复制全历史导致验收近两小时；最终通过，
未中断I/O，也不将此耗时解释为传输或模型性能。后续脚本已改成只复制比较页，
检查范围相同；8K共享池模拟测试及正式HTTP验证使用优化后脚本。

## 正式factory/launcher本地验收

factory按既有dense/mix互斥装配：Dense原协调器；Mix安装Sparse专用协调器。
launcher的Mix派生eager/关闭overlap/FlashInfer/chunk1024/40,048 KV槽；不增加
用户开关，native/Dense命令原样。Mix预算仍为32，固定偶数层SSD直达GPU、
奇数层SSD→CPU→H2D；所有有效GPU/CPU副本优先复用。

- 193项CPU回归通过；接线后Dense populate/cold/hot回归PASS，clean_shutdown=true
  （`sparse_mixed_factory_dense_regression_20261203/`）。
- 默认32、正式factory、共享host的1K/32 B1/B2与完整生命周期通过：
  `sparse_mixed_production_20261203_1k/`；强制CPU/GPU缺页+NaN污染通过
  `sparse_mixed_production_cold_20261203_1k_v2/`，输出和选集摘要与正常驻留相同。
  首次cold结果被旧参考类型限制拦住，不计PASS；只修正同配置参考准入，
  没有放宽token、KV或Attention容差。
- HTTP使用launcher生成的参数，额外只替换测试GPU/端口、注入模拟SSD：
  `sparse_mixed_http_20261203/` 1K/32和`sparse_mixed_http_20261203_8k_v2/`
  8K/512双请求、flush后重跑均相同，SIGTERM排空、退出码0、DMA关闭通过。
  HTTP第一轮8K被测试600秒超时中止，正常关闭；第二轮上限1800秒，通过。
  退出日志中的uvicorn CancelledError伴随退出码0和关闭凭据，不是I/O失败。
- 上述结果文件的早期字段production_mix_enabled固定false，是旧测试标签；
  是否正式入口以production=true / production_factory=true及本节为准。
  后续测试已将该标签绑定实际入口选择，不修改历史原始证据。

正式factory的真实49盘1K门禁完成：
`experiments/sparse_mixed_production_real_20261203_1k/case/result.json` PASS，默认预算32，
B1/B2 token与实际选块摘要匹配正常驻留参考，全部生命周期通过。1,295批混合读取，
SSD→GPU 173,162页、SSD→CPU 174,806页，H2D提交/完成均189,994页；
647个整页写回读回一致，资源全部归还。退出码0、DMA关闭、私有MPS停止、
libnvm引用0，驱动前后相同。正式生产切换的验收门禁完成。

本节为最终状态：生产granulekv --policy mix启用固定层GPU_CPU Sparse；
前文“factory尚未启用”等是逐阶段历史，均保留便于审计。
8K真实压力测试预算1，默认32的8K为模拟SSD HTTP验收；不将两者组合虚称为
默认32真实8K全部验证。默认32真实1K已验证，后续按具体实验扩展。

后续仍缺动态CPU缓存容量/淘汰和Strata调度融合与性能对照；不宣称全部GPU_CPU
优化或完整Strata论文复现已完成。选择器、目的地策略、传输状态机、scheduler接线
分别独立，后续调度只能调整提交时机/目的地，不能绕过完成票据与资源归属。
