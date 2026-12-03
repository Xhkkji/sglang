# SSD→GPU 同步 Sparse 过渡阶段（2026-12-03）

生产 mix 仍为固定层恢复。目标是请求级 Prefill 交接、全层持续 Sparse、同步
补取和安全退出；验收后继续原计划的预测预取和 CPU/GPU Mix，不增加生产开关。

## A1：真实资源租约检查点

- 新增 SparseBlockStore：独立于原 BlockStore 的 Sparse 扩展，准入时占有
  实际 SSD 槽，未写入页也有容量；commit 在同一锁内发布就绪和请求 pin。
  拒绝有 pending 写入或外部读者的释放，取消不能伪造 I/O quiescence。
- SparseResourceManager 将原预算契约绑定真实 GPU/host/SSD 租约；池容量暂
  不足时回滚，单请求 SSD 超限拒绝，未知分配器异常保留资源隔离。
- 每个私有页的 storage identity 包含 namespace、request 和 generation；
  不将 Sparse 计算结果按 Dense token hash 共享。首版 SSD backing 为请求私有。
- runtime 只新增可注入 store_factory，默认仍为 BlockStore，生产路径不变。

验收：xhk sglang-strata-a40 + FlashInfer #4401，GranuleKV CPU 回归156项通过。
覆盖物理容量、原子 pin、写失败、外部读者、分配回滚、代次、取消及未知错误。
本检查点还未完成 A 的 Prefill 交接、摘要内存/交接峰值及 scheduler 接线；
不宣称服务级准入、全层模型或退出路径已经生效。没有 GPU/SSD 操作。

## A/B/C：请求级交接与真实模型模拟 SSD 检查点

2026-12-03：新增 `sparse_session.py` 与 `sparse_engine.py`。生产 factory
不安装该协调器；`native`、`dense` 和固定层 `mix` 的启动语义保持不变，
不增加生产开关。测试通过 `test/manual/granulekv/sparse_serving_hooks.py`
显式组合真实 Scheduler、Qwen 模型、Sparse backend 和模拟 SSD。

链路：原生排队/前缀匹配/分块 Prefill → 预留 GPU 工作集、CPU 全量 backing、
SSD 槽和摘要/128MiB Attention 工作区预算 → Prefill 一次性交接并封口整页 →
原生 API 释放请求前缀锁及独占 KV → 清空原生 request KV row（保留请求槽）→
各层用 min/max 摘要选块 → GPU 命中或同步 SSD→GPU 补取 → CompactAttention
输出进入真实 Qwen 后续层 → 当前 KV 写入/CPU backing 更新 → 新整页 CPU 写回 SSD。
未封口尾页可走 CPU→GPU；完整历史页缺失必须有已提交 SSD backing，不能静默回退。
Sparse 结果不发布原生 radix 节点，私有页身份含请求与 generation。

Scheduler 只增加可选委托：准入、完整 Prefill 结果交接、Decode 逻辑推进、结束释放、
等待队列退出、禁止原生重算式 retract。严格内存检查计入实际 Sparse 页租约，
不把逻辑全长当作物理 GPU 页，也不关闭检查。候选未被原生 Prefill 接受时归还
预留；容量临时不足仍排队，单请求超限走原生错误响应。未知 I/O/交接失败保留资源，
不能假定 DMA 已停止后回收。CPU 全量 backing 仍是本轮设计边界。

验收环境：xhk conda `sglang-strata-a40`、FlashInfer #4401 overlay、空闲 A40。

- GranuleKV 单元回归：163 passed。
- 合成 28 层双请求持续生命周期：280 次层执行，含 1/16/17/33 token 追加、
  完整摘要核验、尾页 H2D、关闭/取消；最大绝对误差 0.00051403，全部资源归还。
  证据：`experiments/sparse_session_20261203_v2/result.json`。
- 真实 Qwen2.5-7B-Instruct、1K/32、B1/B2：原生对照 PASS；明确全块选择的
  Sparse 路径输出 token 与原生完全相同。逐层 FP32 参考容差 atol/rtol 均为 0.002。
  证据：`experiments/sparse_serving_20261203_native/result.json`、
  `experiments/sparse_serving_20261203_full_v2/result.json`。
- 真正 Sparse（测试 budget=1，用于强制有限驻留和换入，不修改生产默认32）：
  严格 busy/idle/页所有权检查启用，B1/B2 2604 次请求层执行，SSD→GPU
  79,790,080 bytes，最大绝对误差 0.006336（较大输出仍满足上述组合容差）。
  `experiments/sparse_serving_20261203_sparse_v2/result.json`。
- 生命周期扩展：非对齐1023 token交接、3072 token分块Prefill、只生成1 token、
  运行中Abort、容量仅容纳一个请求时等待后重入、超限原生ValueError响应均PASS。
  `experiments/sparse_serving_20261203_lifecycle_v4/result.json`。
  早期v1/v2为测试注入API错误；v3为预期ValueError未捕获，不计入通过证据。
- 原有 Dense 1K/32 populate/cold/hot 模拟 SSD 回归 PASS、clean_shutdown=true：
  `experiments/sparse_transition_dense_regression_20261203/result.json`。

本检查点没有原始 SSD 写入。真实49盘1K/32及8K/512、B1/B2仍待独立验收。
未实现异步预测预取、GPU/CPU混合目的地调度或生产动态Mix切换，不能据此宣称
原始GPU_CPU完整链路或Strata复现完成。所有新增状态和策略保留在GranuleKV目录，
后续Strata可以调度相同的每层计划与就绪事件，不改原生前缀/分块语义。

## D1：真实49盘1K/32，B1/B2通过

`experiments/sparse_serving_real_20261203_1k_v2/case/result.json`：PASS。
沿用相同模型和请求链路，真实CPU写入178,913,280 bytes、SSD→GPU读取79,790,080
bytes；请求释放前将195个已写整页全部读回独立CPU槽，逐字节匹配原backing。
每层实际GPU页同样逐字节匹配；1736次批次层参考检查、2604次请求层执行，
最大绝对误差0.007334，仍满足atol/rtol均0.002。严格内存及页检查开启，全部资源回收。
`dma-closed.json`、`mps-stopped.json`、退出码0均确认；前后驱动状态一致，49保持BaM，
c9/cb/cc仍为nvme。唯一可写范围仍为`[4096,2147487744)`。
首次真实测试在runtime创建之前被GPU空闲检查拦截（导入产生的自有MPS客户端）；
核对模块引用0、无客户端后正常关闭自有MPS。后续采用Dense同等严格的MPS路径、UID、
进程与客户端核验；不放行外来进程。真实8K/512仍待下一门禁。

## D2：真实49盘8K/512，B1/B2通过；同步过渡门禁完成

`experiments/sparse_serving_real_20261203_8k/case/result.json`：PASS。
Qwen2.5-7B-Instruct FP16/page16，8192输入、512输出，分别执行B1和B2；
测试budget=1用于强制有限驻留，不修改生产默认32。总计3个请求：

- 42,924次请求层执行、28,616次批次层FP32参考检查；atol/rtol均0.002，
  最大绝对误差0.0147686（组合容差通过，不将该值称为绝对误差阈值）。
- CPU写回1,494,614,016 bytes；SSD→GPU读取4,533,223,424 bytes。
  每层选集实际GPU K/V逐字节匹配CPU backing；1,629个已写整页从SSD读回
  独立CPU槽全部一致，CPU读回字节数与写入相同。
- 严格busy/idle/页所有权检查启用；3个请求全部正常释放，CPU/GPU/SSD槽归还。
- 退出码0，`dma-closed.json`确认，私有MPS已停止，libnvm引用回到0。
  前后驱动记录完全一致：49保持BaM，c9/cb/cc保持nvme，没有驱动切换。
- 只写已批准的`[4096,2147487744)`；实验文件仅小型JSON/日志，没有KV快照大文件。

本轮A/B/C/D正确性过渡门禁已经完成：请求级原生Prefill交接、真实全层Sparse
持续Decode、同步补取/新增KV写回、B1/B2与资源回收。启动仍由测试入口显式组合，
生产`mix`不激活动态Sparse；性能不做结论。保留CPU全量backing、eager单机TP1，
不支持原生重算式撤回、混合Extend/Decode批次、CUDA graph和PD分离。

接下来返回原计划：基于相同PageKey/owner/generation、逐层选集与完成票据接入
层级预测预取，再增加GPU/CPU混合目的地与CPU缓存/H2D（Attention仍在GPU）；动态Mix正确性验收后才
接生产总开关。Strata只复用层级传输/调度接口，不能把Sparse部分选集当作原生
完整层或完整前缀就绪。此处不继续扩展同步过渡功能，不宣称GPU_CPU Mix或Strata已复现。
