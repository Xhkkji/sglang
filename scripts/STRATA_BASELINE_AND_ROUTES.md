# A40 Strata 基线、GranuleKV 接入与上游审查（2026-12-05）

## 本次结论与边界

按用户要求，以 **A40 上可复现的 Strata 机制和实验口径** 为目标，不要求复现
H200 的绝对性能。原生 Strata 与 GranuleKV+Strata 可以共用调度策略开发，
分别验收；不能把当前 Mix 或打开 HiCache 直接命名为完整 Strata。

本次只整理入口、抽取已有纯策略、审查上游与确定接入边界。没有启用新调度、
没有整体升级 SGLang、没有运行 GPU/SSD 实验或操作驱动/MPS。
两个仓库继续使用 `xhk/GranuleKV-sglang-cache-linker`；GranuleKV 核心未改。

## 两级入口

```bash
./scripts/run_cache_backend.sh sglang --policy native
./scripts/run_cache_backend.sh sglang --policy strata --dry-run
./scripts/run_cache_backend.sh granulekv --policy dense
./scripts/run_cache_backend.sh granulekv --policy mixsparse_strata --dry-run
```

| 总开关 / 子策略 | 定位 | 当前能否执行 |
| --- | --- | --- |
| `sglang / native` | 保留本机原生 HiCache 全 Attention 对照链路 | 能；模型配置沿用原入口 |
| `sglang / strata` | 原生缓存与 IO + Strata 调度，全 Attention | 尚不能；缺实际调度接线及模型验收 |
| `granulekv / dense` | GranuleKV 全量历史 SSD→GPU 对照 | 能；沿用已验收 Dense |
| `granulekv / mixsparse_strata` | vLLM 对齐 Mix Sparse + 共享 Strata 调度 | 尚不能；缺实际调度及共享恢复入口整合 |

未实现路线在依赖初始化、GPU 检查和设备操作之前退出，列出缺口；不会回退
native/mix 后仍记录成 Strata。`--dry-run` 仅打印路线和可执行命令，不碰硬件。
`--gpu GPU-…` 是资源选择，不是额外策略开关；沿用原空闲检测，不停止其他进程。

兼容旧 `native` 命令，以及 `granulekv --policy mix`。后者保留历史 HTTP 路径，
不冒充 Strata，也不等同于最新两阶段实验。最新 Mix 共享恢复与真实 B2 Attention
仍由 `bench_granulekv_mix.py` 的 Engine/scheduler RPC 入口验收。
**无参数默认 `sglang/native`；只写 `granulekv` 现在默认 Dense**，旧 Mix 请显式指定。
直接使用底层 Engine 的旧策略默认值未改；总脚本显式传递对应策略。

当前脚本仍固定 Qwen2.5-7B-Instruct、FP16、TP1、page16、context16384：这是
既有启动配置，不是新增的论文复现配方。正式32K实验参数由 Mix bench 管理。
历史32K/512冷/热计时是 Engine+必要排空，不是 HTTP TTFT/ITL。

`sglang/native` 原本已经使用 `hicache-io-backend=kernel`、`page_first`，因此是
**现代原生 HiCache 对照**，不能当作论文中不含分层缓存的 SGLang，也不能当作
论文的 cudaMemcpyAsync SGLang-HiCache 对照。论文消融须在实验配方中显式记录
实际搬运后端、page大小和布局；不为每个消融再增加产品策略开关。

## 代码组织与调用链

- 总入口：[run_cache_backend.py](run_cache_backend.py)：路线、环境隔离、启动与记录。
- 后端无关的纯批次策略：
  [managers/strata_policy.py](../python/sglang/srt/managers/strata_policy.py)。
  本次从 GranuleKV 模块原样抽取 `balanced_batch`，不改算法。
- 原生 HiCache 候选/成本适配器：**待实现**；从原生 prefix match、host命中、
  load事件和容量提供只读视图。原生不导入 Sparse 页管理或 GranuleKV。
- GranuleKV 适配：
  [strata_adapter.py](../python/sglang/srt/mem_cache/storage/granulekv/strata_adapter.py)
  与 [strata_policy.py](../python/sglang/srt/mem_cache/storage/granulekv/strata_policy.py)
  保留 Sparse 只读视图/成本统计，旧 `balanced_batch` 导入路径兼容。
- 逐层 Mix 策略继续使用 `sparse_mix_policy.py` / `sparse_prefetch.py`；
  批次选择不取代逐层选块、GPU/CPU目的地预测和实际Q纠错。

```text
两级启动入口
  ├─ sglang/native → 原生 scheduler → HiRadix/HiCache → GPU Attention
  ├─ sglang/strata → 原生只读候选适配 → 共享 Strata 批次策略 [待接通]
  │                 → 原生准入/页引用/L2TransferEngine → GPU Attention
  ├─ granulekv/dense → 原协调器 → CPU写回 / 全量历史SSD→GPU → 全Attention
  └─ granulekv/mixsparse_strata → Sparse候选适配 → 共享Strata批次策略 [待接通]
                    → SharedSparseResourceManager / SparseSession
                    → Mix窗口预测 / 实际Q纠错 → 批量GPU Attention
                    → GranuleKVClient → 独立daemon → 现有异步executor → 真实SSD
```

策略只提议顺序/批次，不分配页、不发布完成、不删除请求。执行时由 SGLang
重新检查容量、代次与有效性，持有共享历史引用和私有尾页；取消后等待相应
IO与计算完成再回收。CPU负责KV驻留/写回，不执行Attention。
两阶段 Mix 仍是 Prefill → 全历史写SSD → 排空并清GPU/CPU → 正式恢复策略，
不把论文原生冷请求Prefill和缓存命中工作负载强行改成同一种实验。

## 上游检查范围与已有实现

检查快照：`upstream/main = 95fd43809d1a9247f6eb9a7b78aaf62a8ce4ca19`。
这是本次获取时的远端状态。全历史非浅克隆，24171个可达提交；按内容关键词、
作者及调度/缓存/内核/基准路径交叉检索，分别形成653条关键词命中及2015条
相关路径历史，结合关键提交diff和当前源码审读。公开PR检索包括777个HiCache
搜索结果及作者108个PR（已分页）。这不表示逐行审查了所有提交，更不覆盖私有代码。
原始JSON、历史和提交祖先核验保存在本机
`../experiments/strata_upstream_audit_20261205/`（相对llm-inference/sglang）。

论文以 [OSDI 2026 正式版](https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf)
为本轮依据，同时核对此前使用的 [arXiv v1](https://arxiv.org/html/2508.18572v1)。
正式版补充了 H20 存储测试平台和存储实验细节；三项调度机制仍然成立。

| 可复用内容 | 上游来源 | 本机情况 |
| --- | --- | --- |
| Host池、控制器、HiRadix/HiCache | [#2771](https://github.com/sgl-project/sglang/pull/2771)、[#2804](https://github.com/sgl-project/sglang/pull/2804)、[#2693](https://github.com/sgl-project/sglang/pull/2693) | 均已包含；不再造缓存树/所有权系统 |
| 同批未缓存共享前缀的延后 | [#2442](https://github.com/sgl-project/sglang/pull/2442)，`9208618b3e` | 已包含；`_compute_prefix_matches` 使用等待队列临时radix树，属于delay-hit的已有部分 |
| GPU辅助KV IO内核 | [#7313](https://github.com/sgl-project/sglang/pull/7313)、[#7382](https://github.com/sgl-project/sglang/pull/7382)，后续[#8264](https://github.com/sgl-project/sglang/pull/8264) | 已合并；本机包含#7313/#8264历史，复用其演进实现 |
| GPU layer-first / host page-first转换 | [#8318](https://github.com/sgl-project/sglang/pull/8318)，`dd7ca00601` | 已包含；不重写搬运布局 |
| 外部存储插件、预取策略 | [#7704](https://github.com/sgl-project/sglang/pull/7704)、[#11027](https://github.com/sgl-project/sglang/pull/11027) | 已包含；best-effort/wait_complete/timeout已有接口，GranuleKV仍复用自己的已验收真实IO |
| 多轮/长上下文基准 | [#2942](https://github.com/sgl-project/sglang/pull/2942)、[#9086](https://github.com/sgl-project/sglang/pull/9086) | 已包含；优先扩展benchmark/hicache，而非另造完整客户端 |
| JIT、page-first/MLA、写回内核 | [#13764](https://github.com/sgl-project/sglang/pull/13764)、[#18311](https://github.com/sgl-project/sglang/pull/18311)、[#21631](https://github.com/sgl-project/sglang/pull/21631) | 已包含；使用当前实现 |
| TMA搬运内核 | [#40278](https://github.com/sgl-project/sglang/pull/40278)，`7ad55e4386` | 上游已合并、本机未包含；要求sm90+，A40 sm86不适用 |
| 异步外部lookup、每请求只lookup一次 | [#48820](https://github.com/sgl-project/sglang/pull/48820)、[#51502](https://github.com/sgl-project/sglang/pull/51502) | 上游已合并、本机未包含；复用生命周期思想，非Strata批次算法 |
| SPF/UniBoost/有界LPM及load-scaled预算 | [#40024](https://github.com/sgl-project/sglang/pull/40024)、[#35637](https://github.com/sgl-project/sglang/pull/35637)、[#48409](https://github.com/sgl-project/sglang/pull/48409)、[#51957](https://github.com/sgl-project/sglang/pull/51957) | 上游已合并、本机未包含；不是论文Algorithm 1，不因名字相近直接移植 |

当前本机与上游 `kernels/ops/kvcache/hicache.py` 都有CUDA默认quota2、每block
1024线程；`jit/csrc/kvcacheio/hicache.cuh` 中有缓存提示指令。
论文Figure5配置为H2D两个block、D2H一个block，不能仅看到默认2就宣称所有
调用都严格对齐；必须检查实际方向的调用参数、计时区间和共跑干扰。
`srt/mem_cache/l2_transfer.py` 已有双向流、事件及逐层完成回调。
这些是Strata复现的现成基础，不需要重写一套CUDA IO。

## 公开需求与未合并工作

| Issue/PR | 本次查询状态 | 对本任务的意义 |
| --- | --- | --- |
| [#53122](https://github.com/sgl-project/sglang/issues/53122) | OPEN，0评论 | 明确询问Strata Figure5源码、缓存绕过、配置与计时；有直接复现需求，尚无维护者答复 |
| [#38449](https://github.com/sgl-project/sglang/pull/38449) | OPEN，未合并 | 调整H2D输入上传与HiCache load handover先后，避免小元数据被大加载阻塞；后续重叠实验需检查 |
| [#53673](https://github.com/sgl-project/sglang/pull/53673) | OPEN，未合并 | decode与冷KV写回D2H重叠；不等于论文等待prefill H2D时的bubble filling |
| [#38495](https://github.com/sgl-project/sglang/pull/38495)、[#54179](https://github.com/sgl-project/sglang/pull/54179) | 搜索快照为OPEN | 前者NO_TOKEN lookahead/head-prefix pinning，后者备份完成后重试准入；注意资源与公平性，但不替代Algorithm1 |
| [#44723](https://github.com/sgl-project/sglang/pull/44723) | CLOSED但**未合并、0 changed files** | 描述调度/加载/执行重叠，正文说明代码未上传；不能把关闭状态当合并，更没有完整补丁可拉 |
| [#37359](https://github.com/sgl-project/sglang/pull/37359)、[#47050](https://github.com/sgl-project/sglang/pull/47050) | 搜索快照为OPEN | 前缀复用benchmark、timed trace replay；组织验收时避免重复建设 |

已审查的历史、当前源码及公开检索中，**未找到可直接启用的完整Strata论文调度
实现或完整复现PR**。作者公开fork当前只列出main；这不排除未公开的研究分支。
原生已有预取、prefill delayer和“无可运行prefill就跑decode”，但未建立它们等价于
论文“已准备prefill在途加载期间挂起，另发独立decode填空”的证据。

PR判断：可以做有用贡献，最小候选是 **GPU-assisted KV IO + compute interference
可重复微基准与文档**，回应#53122，支持A40及Hopper按能力选择实现，记录layout、
page、每次字节数、block/thread、计时边界、传输带宽和计算减速。
后续再贡献通用工作负载/调度机制。仅A40跑分、机器硬编码、GranuleKV私有路径不适合
整包提交上游；当前本机脚本也不直接等同于上游PR成品。是否接收仍需维护者确认。
本次未向上游发消息、评论或创建PR。

## 缺口与接下来顺序

1. **A40实验配方和IO基线。** 固定模型、tokenization、KV精度、显存/host预算、
   page/layout及请求trace。先复用当前Qwen7B验机制，再优先Llama3.1-8B靠近论文；
   当前不下载模型。论文8B/14B是单卡，70B是TP4，四卡不是2P2D。
   A40单卡可先推进8B；14B-1M长上下文的容量另算，不能只提高context-length。
2. **共享实际调度接入。** 纯Algorithm1已有；补原生HiCache只读adapter，GranuleKV
   复用已有adapter。分别测量A40加载/计算成本，提供真实loading_bound和bundle-hit。
   本机shadow的loading_bound仍为false，不是有效成本模型。保持首请求与FIFO公平性、
   引擎容量准入和pin/unpin；先分别验收原生/Mix，再启用对应路线。
3. **补完整delay-hit和bubble filling。** 基于已有临时radix去重补in-flight到ready
   的生命周期；预留prefill批次/目标页与IO句柄，加载未就绪时运行独立decode，完成后
   恢复prefill。取消/失败须先排空再释放。不能简单删除同步，也不能把daemon异步
   或固定prefill/decode间隔称作该机制。
4. **论文口径验收与GranuleKV对照。** 使用同一trace测吞吐、TTFT分位、ITL/TPOT、
   命中率、传输字节、加载stall和峰值容量；Mix另验质量，不能只看吞吐或输出非空。
   原生Strata full Attention和Mix Sparse计算量不同，四个产品入口本身不足以归因。
   保留现有Mix对照，在实验内区分IO、稀疏及Strata调度贡献。

论文配置应尽可能保留：Strata/SGLang page1、Memcpy HiCache page32；LooGLE
Wikipedia、NarrativeQA（筛掉>128K并抽50文档）、ReviewMT、ShareGPT；Poisson
到达，多轮依赖，ShareGPT轮间60秒；128是客户端在途上限，不是固定batch128。
论文host pinned为1TB（GH200为400GB），A40按本机可用内存明确缩放；不能机械照搬。
NarrativeQA预热CPU后清GPU的稳态场景，应与Mix写SSD后清GPU/CPU分别标记。
大部分论文主实验不使用SSD，SSD专节再与真实49盘对照；不引入模拟SSD。

上游benchmark/hicache已有LooGLE/ShareGPT/Ultrachat及合成负载，但已审查reader
未提供完整NarrativeQA/ReviewMT配方，且LooGLE共享前缀采样仍有TODO。
需补齐具体数据子集、顺序、seed和arrival trace，不能把32K固定正文B1/B2当作整篇
论文性能复现。A40缩减数据量/并发允许，但所有对比使用相同缩减规则。

每阶段逻辑/正确性验收后中文commit并push用户分支；未通过的运行逻辑不push。
无空闲GPU时可继续CPU/代码工作，GPU压力和性能测量标明待验，不阻塞独立实现。
仅49盘批准范围`[4096,45097160704)`可用于后续真实SSD，驱动按既有策略保持BaM。

## 本次验证

GranuleKV相关CPU单测与新增路线测试：376项通过；没有模型/GPU性能结论。
另比较重构前后的native/Dense/显式mix命令，检查四路线shell dry-run及未实现路线
提前退出。证据与详细中文提交内容保存在上述审查目录。
