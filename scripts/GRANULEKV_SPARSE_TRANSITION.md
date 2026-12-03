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
