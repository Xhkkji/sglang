# 固定层 GPU_CPU Sparse 恢复检查点（2026-12-03）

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
