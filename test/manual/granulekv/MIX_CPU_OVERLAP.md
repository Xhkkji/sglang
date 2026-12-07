# Mix CPU 工程与执行重叠（2026-12-07）

本轮目标是完善已验收 vLLM GPU_CPU 链路，不接入 Strata，不修改原生/Dense 策略。
两个集成仓库使用 `xhk/GranuleKV-sglang-cache-linker`；原生 Strata 独立分支只读。
起点 SGLang `d1afa2cf21`、GranuleKV `8fe6588`，已通过 SSH 核对远端 SHA。
GitHub HTTPS 查询超时，使用同一用户 fork 的 SSH 地址，不修改凭据或远端历史。

## 复用审查

2026-12-07 获取的 upstream/main 为 `bc52b5923f`。上游无本地 GranuleKV
专用 residency/selector 修复；不整体升级引擎。

| 机制 | 决定 |
| --- | --- |
| 原生 KV/host pool、分页 allocator、请求结果队列 | 保留所有权及接口，不另造池或调度器 |
| 原生 `L2TransferEngine` | 当前 H2D 已使用其流与 kernel；逐层 D2H 使用既有搬运流和事件依赖，不套用全层备份接口 |
| `LayerLoadingEvent` / `LayerDoneCounter` | 参考逐层 wait_event 和事件复用保护；Sparse 子集不能发布成原生整层前缀完成 |
| 上游 `de41ccfae0` / `158debeb65` | 参考 forward-stream fence、源页保留；后者连带新 host layout/retraction 接口，不整体 cherry-pick |
| 原生 FlashInfer backend | 复用 pinned staging、稳定 GPU 元数据缓冲的做法；实际逐层页表继续由 Sparse 提供 |
| 原生 HiSparse | MLA/DeepSeek 专用，不能直接用于当前 Qwen MHA；不强行替换 selector |
| vLLM `82816c75c` / `_reserve_gpu_slots` | 一次预留复用一次候选，保持本地 LRU 和在途保护规则 |
| vLLM slot fences / host cache uses | 参考只处理在途消费者与完成后回收；不更改 GranuleKV daemon 协议 |

## CPU 改动与验证

- ledger 增加 host slot 唯一性索引，跟随 acquire/reclaim/close 维护；不是另一套目录。
- 工作集预留复用按 LRU 稳定排序的局部候选，保持同龄次序和容量失败原子性。
- 已完整 backing 的窗口不再构建无人消费的 CPU 补集，预测/选块规则不变。
- CompactAttention 复用 pinned CPU 页表和 GPU indices；当前仍等待上一消费者完成
  后再改缓冲，不复用已变化的 Attention plan。
- 实验 runner 隔离 torch extension 缓存，避免与另一 conda 的原生 Strata 共用
  哈希扩展 ABI/遗留锁。曾遇到的凌晨遗留锁已留档，未删除项目文件。

证据目录相对于 `llm-inference/experiments/`：

- `mix_cpu_overlap_20261207/cpu-probe.json`：2047页×28层建页由2.17–2.32秒
  降至0.25–0.39秒；965槽交替工作集10次预留由0.61秒降至0.016秒。
  这是独立 CPU 小测，不是端到端加速。
- 215项 Sparse CPU 回归通过（包括新增唯一性/候选扫描用例）；另外13项窗口策略与
  性能工具回归通过。CPU stand-in 不作为 SSD 验收。
- `mix_attention_buffers_20261207_retry/`：GPU1，8组真实 CompactAttention
  B2/不同页表/跨页用例对照独立 FP32，最大绝对误差0.000501以内，分配器完全回收。
  初次独立测试遗漏私有 CUDA_HOME，编译参数被系统旧 nvcc 拒绝；补齐既有工具链后通过。
- `mix_pressure_before_20261207/`：改动前真实49盘32K/18，A/B各冷热B1及不同正文
  冷热B2六组通过。B1 A/B每组8382/20763次淘汰，B2每组32642次；持续多步重载。
  输出与已有参考及独立B1一致，正常关闭 DMA，refcnt0，49保持BaM。
- `mix_cpu_pressure_20261207/`：CPU优化后的同配置六组真实门禁全部通过；完整输出、
  分配/淘汰/重载计数及各step淘汰数与优化前一致。退出码0，DMA关闭、驱动前后相同。
  汇总为 `mix_cpu_overlap_20261207/acceptance-cpu.json`。

## 后续阶段

依次完成512步持续压力、事件化层后备份与回收、原生 overlap scheduler 适配、
64K/128K及B4验收。Sparse CUDA Graph 后置，不把未运行阶段称为完成。

## 事件化层后收尾

共享恢复路径使用引擎侧 `LayerCompletionQueue` 保留完整批次消费者、工作集、
输出和元数据。尾页D2H复用原生L2搬运流并等待Attention事件，摘要及前一Q更新
留在forward stream。D2H仅允许与只读Attention并行；其他transfer仍要求独占。
事件全部完成后先释放整个批次的reader，再发布backing、释放reservation和推进
请求状态。每个模型步结束仍排空，未完成/异常事件不得回收或重试发布。
这没有修改GranuleKV daemon/CQ协议，也没有把Sparse子集发布为原生完整前缀。

- `mix_async_short_20261207/`：1K/8K、输出18、冷热B1/B2及不同尾部，9072次
  FP32逐层检查，18请求正常释放，DMA关闭，退出码0。
- `mix_async_pressure_20261207/`：32K/18六组真实压力通过；完整输出及逐step
  淘汰/重载与CPU优化前后基线一致。completion队列最终为空，正常DMA关闭。
- CPU completion测试覆盖双消费者、延迟事件、按序发布、失败保留、只读D2H
  与Attention共同保护源页。实际IO证据来自上述真实盘测试。
- 后续压力观察器改为读取分配器返回的实际victim，避免诊断自身再次逐页全表扫描；
  原有选择顺序/保护/容量失败回归通过。诊断耗时均不计作正式性能。

原生overlap与B4/长上下文属于后续独立阶段；此阶段不宣布这些路径完成。

## 原生 overlap 与 B4 生命周期

共享两阶段路径允许原生 overlap scheduler，仍禁用 Sparse CUDA Graph、mixed
chunk、speculation、TP/PP>1。历史 live-Prefill 路径继续拒绝 overlap。populate
仅保存原始 prompt 的 KV，不把原生 lookahead 混入 SSD 正文；该阶段的额外
Decode 分配继续调用原生 `alloc_for_decode`。Sparse 请求结果仍由原生队列处理，
被丢弃的 lookahead 单独计数，不冒充输出 token。

请求行保持原生 CPU int64 Tensor 类型，因此原生 filter/merge 可处理不同长度
完成与取消；不修改原生分块、采样或过滤算法。B4按保守工作集预算扩充共享
GPU槽，辅助摘要/workspace按所有活跃请求累计计费并在关闭后归还。
没有活跃请求能够释放空间的Host不足明确拒绝，避免无法解除的永久等待。

selector参照vLLM的显式pinned控制拷贝：复制有界boolean mask，事件完成后CPU
提取选中页，避免GPU动态nonzero及临时.tolist拷贝。保持sorted union与数值策略。

- `mix_overlap_pressure512_20261207`：32K/512，两个不同正文各冷热B1以及不同正文
  冷热B2，真实淘汰/重载六组PASS。包含额外lookahead的执行计数独立核验，正常DMA关闭。
  该压力诊断仍运行旧的昂贵全表观察器，其时间不计作服务性能。
- `mix_overlap_b4_lifecycle_final_20261207`：32K/18，冷B1/B2/B4、热B4，输出完全
  一致；17/18/19/20不同输出长度B4与独立B1一致。取消一个共享owner后另一请求输出
  与B1参考一致，再次restore通过；5964个层批次收尾，pending0，正常DMA关闭。
- 首次带逐层FP32/SSD回读的B4实验发现请求行类型错误，已修复；第一次重试则是
  取消测试自身64输出超出配置context，改为24输出后通过。失败记录原样保留，未算PASS。
- `mix_attention_b4_20261207`：24组真实Attention单元，B1/B2/B4、跨页和不同映射，
  对FP32参考最大绝对误差0.000683。`selection-control.json`覆盖0/1/65/2048/8192页
  与1/17查询、缩容复用和inference-mode边界，CUDA选块结果与原实现完全一致。
- 全部377项GranuleKV CPU测试通过。此处的CPU测试不能替代真实SSD证据。

64K/128K与正式性能仍单列：64K初验发现跨batch生成不同，尚在诊断，不能据此
声称长上下文已通过。当前事件队列观察到max_pending1、host_waits0，说明完成及时，
但这本身不能证明获得计算/搬运重叠收益；正式计时与事件诊断分别运行。
