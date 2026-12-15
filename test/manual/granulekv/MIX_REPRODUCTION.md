# GPU_CPU Mix 复现进度（2026-12-03）

2026-12-07性能对齐续更：[MIX_VLLM_PERFORMANCE_ALIGNMENT.md](MIX_VLLM_PERFORMANCE_ALIGNMENT.md)。
修正持续H2D错误使用窗口并集/预测淘汰并缓存页标识哈希后，B2/512的32K冷/热
110.286/106.554秒、128K冷/热169.555/146.983秒，均低于旧vLLM/V100S参考；
本机完整输出与改动前一致。以下旧性能与限制保留为历史记录。

2026-12-07最新进度见 [MIX_CPU_OVERLAP.md](MIX_CPU_OVERLAP.md)：完成CPU热路径
优化、事件化层后备份/回收、原生overlap scheduler、32K/512真实容量压力与正式
短测、B4异长退出/共享取消/不同正文共享，以及128K/18冷热B1/B2/B4短门禁和
128K/512冷热B1/B2完整输出一致验收。
全部运行仅使用49盘已批准42GiB。64K冻结真实正文存在近并列greedy
跨batch分歧，仍未通过完整输出一致门禁；Strata与Sparse CUDA Graph仍不在本轮。
下文是历史记录，不以旧“未验证扩区间/无overlap”等描述覆盖最新证据。

2026-12-04范围更新：用户已授权将后续实验扩大到经完整来源核验的42GiB，
当前runner读取`/home/xhk/llm-inference/granulekv-local.json`，范围
`[4096,45097160704)`。下文2GiB限制和成绩是当时的历史验收条件，保留不改。
新增范围只读审计已通过；尚未在新范围运行GPU写读/模型门禁。详情见
[当前部署说明](../../../scripts/GRANULEKV.md)。

目标：对齐 vLLM `82816c75c` 与交接 release 的两阶段实验，至 32K。
以上为旧分支历史。当前复现使用两仓 `xhk/GranuleKV-sglang-multigpu`，
见 [2026-12-16 单卡入口](TP1_REPRODUCTION.md)。原分支不了解新增持久区，禁止直接用于写入。
GranuleKV 原生 IO/内核不改；允许必要的 daemon 区域协议适配。
仅真实 49 盘的已批准 2 GiB，不用模拟 SSD 验收。

## 已验证：准备边界

`scripts/bench_granulekv_mix.py --run <新目录> --stage populate` 使用正式
factory、Engine 和 scheduler RPC。原生 Prefill 期间不申请 Sparse 工作集；
完整历史页经 CPU 写入 SSD，提交后只保留页身份、摘要和校验值。
`cold` 清除 GPU/CPU KV 并保留 SSD 目录；`verify` 从真实 SSD 读回，逐层
比较完整 K/V SHA256，然后释放诊断缓冲。普通 flush 仍清除目录。

真实证据：`../experiments/mix_populate_real_20261203_v2/`。
Qwen2.5-7B-Instruct FP16，A40 GPU0，page16，1K/8K，原生 chunk1024。
分别验证 64/512 页；清缓存后 GPU 40048 slots、host 139520 slots 全部归还；
Sparse 预留为 0，逐层读回通过，DMA 关闭、MPS 停止，49 保持 BaM。
126 项 Sparse CPU 测试通过。v1 因客户端收到输出时 native HiCache 尚未
完成退出确认而停止；v2 仅在客户端等待原生 idle 门禁，没有放宽门禁。

这个检查点只完成准备/清驻留/读回，不宣称正式 Sparse 恢复完成，也不提供
有效性能数据。默认既有 Mix 暂保留，实验 cold 状态拒绝未接入的正式恢复，
不会悄悄退回完整 Prefill。

## 后续依次完成

1. 共享 SSD/CPU/GPU 历史引用、私有尾页、原生尾部规则下的 Sparse Extend。
2. window4/lead1 的预测并集→GPU、历史补集→CPU，真实 Q 纠错；替换奇偶层。
3. B2 每层一次批量 Attention；不再两个 B1 拼接。
4. 真实 1K/8K 门禁，再用冻结正文完成32K/512、B1/B2、cold/hot。
5. 计时排除 populate/warmup/oracle，包含必要写回排空；保留 Strata 策略接口。

128K 不在本轮；不扩大 SSD 范围、不整体升级 SGLang、不改原生基线策略。

## 已验证：共享前缀恢复与尾部 Extend

`--stage restore --tokens 1024 8192 --output 2 --validate` 的真实证据在
`../experiments/mix_shared_restore_real_20261203_v3/`：B1/B2 共336次层级
FP32因果Attention参考、40437页独立真实SSD读取与实际GPU历史字节比较通过。
各输入B1/B2输出一致；正式恢复每请求只重算16-token尾部，不完整Prefill。
历史SSD/CPU身份及逐层GPU副本共享，私有尾部隔离；GPU池2135页，空闲仍
保留时计入原生总量守恒检查，未禁用泄漏检查。1K/18 B1/B2也已通过v2。
正常退出DMA关闭、自有MPS停止、49保持BaM。共享引用取消/回收另有CPU测试。

此阶段先用真实SSD→GPU纠错验证共享目录；窗口CPU补集和批量Attention仍未
接入，因此不是完整Mix性能验收，不得把本轮计时作为性能。

## 已验证：独立 daemon 异步 IO 与窗口 Mix（2026-12-04）

配套 GranuleKV 提交 `7ebaa2c`，参考 vLLM GPU_CPU 分支 `82816c75c`。
当前正式链路为：SGLang 分配页/维护引用 → GranuleKVClient.submit →
独立 daemon → 原有 BlockTransferExecutor 流式补充 → resident CQ →
status 的 GPU/CPU 分别就绪 → complete 回收请求槽。
推理进程只查询共享状态，不再调用原生 CQ poll。

daemon 拥有 GPU/CPU 原始分配及 DMA 注册，SGLang 通过 CUDA IPC 和 host mmap
导入 Tensor 视图；页分配、共享前缀、淘汰、请求结束及尾页生命周期仍在引擎侧。
新 `registered_regions_v1` 路径传入区域布局和 SSD 边界，不使用旧 daemon
默认的 SSD 尾部空间。唯一允许的盘仍是 `0000:49:00.0` /
`PHAO235601Q31P9EGN`，字节区间 `[4096, 2147487744)`。
原生分支保留原来的分配和缓存路径；没有增加用户策略开关。

窗口策略集中在 `sparse_mix_policy.py`：window4/lead1，预测并集直接读入 GPU，
历史补集读入 CPU；真实 Q 选块后按需 H2D/补取，用上一步反馈更新预测。
GPU 部分就绪可先消费预测页，CPU 补集未完成时继续保留请求和目的页引用；
需要 CPU 页时等待对应完成，退出时排空整个请求。此策略替代正式共享恢复
路径的奇偶层划分，但目前每个请求仍分别执行 Attention。

真实验收证据（目录均相对 `llm-inference`）：

| 证据目录 | 配置及结果 |
| --- | --- |
| `experiments/daemon_alignment_20261204_v2` | CPU 写回及同一请求混合 GPU/CPU 读取各 1200 descriptors，超过 pool1024；两个并发逻辑读取；逐字节一致，观察到 GPU 先就绪，DMA 正常关闭 |
| `experiments/mix_daemon_real_20261204_v2` | Qwen2.5-7B-Instruct FP16，A40 GPU0，page16，context16384，GPU40048 slots，host8GiB；1K/8K，输出2，cold B1/B2、hot B2；累计560次逐层 FP32参考和67393页真实SSD独立读取校验，输出一致，退出码0 |
| `experiments/native_daemon_regression_20261204` | 原生1024输入/32输出/B1，PASS，clean_shutdown=true |
| `experiments/dense_daemon_regression_20261204` | 相同配置的真实SSD Dense与上述原生参考按既有验收规则比较，PASS，clean_shutdown=true |

Mix 每次先原生 Prefill、完整页写回 SSD、清 GPU/CPU 驻留，再正式恢复；
只重算16-token尾部。hot serving 不增加历史SSD读取，CPU→GPU补取继续发生；
诊断 oracle 本身仍读SSD。以上均为正确性门禁，不能作为性能数据。
8K 在新链路未复现旧停滞，不据此断言旧 CUDA 卡住的唯一根因。

133项 Sparse CPU测试、GranuleKV区域适配15项测试通过。旧vLLM connector
11项测试经隔离包引导通过（加载实际connector代码）；完整vLLM测试收集因
当前conda缺少cachetools未执行，不代表完整vLLM引擎回归。

### 本机构建与复现

指针到 Tensor 桥的 C++ 源码复制自上述 vLLM 提交的
`vllm/granulekv/native/torch_ipc_tensor_bridge.cpp`，独立构建，不修改vLLM。
在 SGLang 根目录执行：

```bash
MAX_JOBS=2 CXX=/usr/bin/g++-13 /home/xhk/miniconda3/envs/sglang-strata-a40/bin/python \
  python/sglang/srt/mem_cache/storage/granulekv/native/setup.py build_ext \
  --build-lib /home/xhk/llm-inference/dependencies/sglang-granulekv-torch-bridge \
  --build-temp /home/xhk/llm-inference/dependencies/sglang-granulekv-torch-bridge/build
```

Mix 验收使用 `scripts/bench_granulekv_mix.py --run <新目录> --stage restore
--tokens 1024 8192 --output 2 --hot --validate`，先检查目标 GPU 空闲及49盘身份。
脚本管理本次私有MPS、审核过的2GiB配置及FlashInfer修复overlay。
单独IO门禁入口为 `test/manual/granulekv/run_daemon_io_gate.py`，同样要求
审核后的配置、用户conda、私有MPS与关闭回执路径；不要脱离这些条件直接运行。

控制文件和CPU共享分配使用 `/dev/shm/granulekv-daemon-*`，证据日志写入实验目录。
本机 ext4 文件 mmap 的 cudaHostRegister 曾失败，tmpfs 注册已实测通过；
启动前检查容量。CPU注册只由connector解除，避免HostKVCache重复解除注册。
正常退出需先排空请求、同步引擎使用、关闭IPC导入，再通知daemon关闭DMA并释放
所有者；必须取得daemon及引擎关闭回执。大host文件由daemon清理，小控制记录保留。

初始化失败和未知DMA完成状态仍采取保留所有者、停止验收的方式，不自动杀daemon、
切驱动或释放目的页。异常恢复未穷尽验证；不得将故障隔离操作算作正常关闭。
旧停滞进程已在确认仅49控制器禁用后结束，单独留有故障清理记录。
本轮正常测试结束后模块引用计数为0、自有MPS停止，49继续绑定BaM。

后续回到原计划：每层真正批量Attention → 冻结正文32K/512 B1/B2 cold/hot
与容量验收 → 排除oracle的正式性能口径 → Strata策略接入。
本提交不声称完成这些阶段，不扩大SSD区间，也不新增调度策略。

## 批量 Attention 阶段（2026-12-04）

`sparse_batch.py` 只组织执行，不决定选块或缓存放置。各session先独立选块，
准备本层历史/新K/V并保留工作集；全部准备好后才登记读取票据，统一调用已有
`CompactAttention` / FlashInfer paged batch接口。等待同一个完成事件，先解除
所有请求的读取票据，再分别进行私有尾页D2H、摘要更新和层进度提交。
这样准备第二个请求时不能淘汰第一个请求的页，同时不会因为过早登记reader
而阻止共享历史的必要备份。失败时整个批次保留引用，不提交成功状态。

诊断观察点从session的单请求run_layer移到finish_layer，仍对每个请求的实际
页表做FP32参考及真实SSD回读。正式路径新增attention_batch_calls、
attention_batch_requests、attention_multi_request_calls计数，区分一次批量调用
与两次B1。原生策略、Dense、GranuleKV daemon和原生IO内核均未修改。

第一轮证据：`../experiments/mix_batch_real_20261204/`，1K/8K、输出2、
cold B1/B2与hot B2通过；560次逐层参考、67349页SSD校验；实际批量调用336次，
其中224次为双请求。正常DMA关闭、退出码0。该结果不作为性能数据。

扩展验收：`../experiments/mix_batch_ragged_real_20261204/`，1K/8K均输出18，
除cold B1/B2、hot B2外，再对`N-1`与`N+1`输入长度的两个不同尾部请求分别跑
B1参考及共享历史B2，输出逐token一致。包含尾部跨页及新增完整页写回。
累计9072次逐层FP32参考、1063841页真实SSD校验；6048次Attention调用中
3024次为双请求。18个请求全部释放，DMA正常关闭，退出码0；136项CPU单测通过。
测试含诊断开销，不宣称性能改善或32K验收完成。

## 32K固定正文短门禁（2026-12-04）

实验脚本在32K时明确选择交接文档的LEval natural_question记录11正文，
token SHA256为`55654d95f05461d73b71de5f9c1756868f3749c1eb8dfc5005f00cd6680b2d26`。
按旧runner仅覆盖启动时max_position_embeddings为输入+输出+16，不改模型文件
或RoPE频率。容量核算：每页917504字节，批准区间2340页；32K历史2048页加
B2/512输出保守66私有页共2114页，仍在2GiB内；原生Prefill32768 tokens小于
40048池容量，且populate期间Sparse工作集为0。Sparse池仍2135页。

证据`../experiments/mix_batch_32k_gate_20261204/`：输出2，cold B1/B2、hot B2、
不同尾部32767/32769输入的B1/B2对照均通过；504次逐层参考、124893页真实SSD
校验，9个请求正常释放，DMA正常关闭。只证明32K短门禁，512持续输出尚未验收。

## 工作集成员查询优化（2026-12-04）

之前的`mix_batch_32k_512_20261204`后来正常完成：cold B1/B2、hot B2均输出512，
结果PASS、5请求释放且DMA正常关闭。但请求e2e分别约3023.21/6092.27/6068.96秒，
远超旧实验1800秒服务门限；属于完成性检查，不是性能验收成功。
用户提供的py-spy栈位于reserve_working_set的候选列表，IO线程在等队列。

参考vLLM `82816c75c` 的 `vllm/worker/worker.py::_reserve_gpu_slots`：
必需块使用set，空闲slot不足时才构造淘汰候选。SGLang只做对应的局部优化：
保留tuple分配顺序，复用key_set做成员查询；空闲slot足够时跳过全局扫描。
原有LRU、pending/readers/reservations/dirty/backing保护和容量失败原子性不变。
不新增缓存目录，不更改IO或选块策略；_allocate_gpu的淘汰实现保持原样。

167项Sparse单测通过；其中30组固定随机场景对照旧实现的页映射、分配顺序、
LRU同龄候选及失败无副作用，并覆盖在途传输、reader、reservation、脏页、缺少
backing的保护。完整预留/释放CPU小测：2048历史页、900命中页、20次重复，
从180.67ms降到1.04ms。该局部小测不代表端到端加速比例。

真实验收`../experiments/mix_set_32k_gate_20261204/`：冻结32K正文、输出18，
cold B1/B2、hot B2，以及32767/32769不同尾部B1/B2对照均PASS。
4536次逐层FP32参考、1116377页真实SSD独立校验通过，9请求全部释放，
退出码0、引擎及daemon均正常关闭DMA、49保持BaM。

已回到原计划完成优化后的32K/512复测：
`../experiments/mix_set_32k_512_20261204/`。关闭逐层oracle，保持修复前相同的
冻结正文、模型、GPU/CPU容量和预测策略，cold B1/B2及hot B2均PASS。
5个请求的完整512-token输出与旧`mix_batch_32k_512_20261204`逐token一致；
最终71,680次请求层计算、43,008次批量Attention、其中28,672次双请求调用，
最终缓存/预取/传输统计与修复前一致。引擎及daemon关闭回执齐全，模块refcnt0。

| 场景 | 修复前请求e2e秒 | 修复后请求e2e秒 | 同配置加速比 |
| --- | ---: | ---: | ---: |
| cold B1 | 3023.21 | 94.99 | 31.83× |
| cold B2 | 6092.27 | 166.37 | 36.62× |
| hot B2 | 6068.96 | 159.08 | 38.15× |

以上取Engine返回的请求e2e，B2取两请求最大值；不把它等同于旧vLLM的
“服务时间包含退出写回和排空”，不作跨引擎或跨GPU加速结论。
对照证据为实验目录`before-after.json`，本轮未改计时工具。
下一步回到原计划的正式性能口径：补hot B1、统一服务计时与写回排空边界，
核对CPU容量与旧runner配置差异，再分析分项开销和接入Strata策略；不再扩展本次局部优化。

## CPU工程审查与正式32K/512计时（2026-12-04）

[CPU_ENGINEERING_REVIEW.md](CPU_ENGINEERING_REVIEW.md)逐项对照vLLM的成员查询、
backing分类、在途轮询、共享映射与清理优化，并记录未完全对齐的部分。
本阶段只增加独立实验计时/验收工具；生产Sparse、Dense、原生SGLang和
GranuleKV实现均未修改。新增的performance是实验阶段，不是新的产品策略开关。
原有native/granulekv与dense/mix两个开关保持原样。

复现命令（必须使用新目录，runner自动检查GPU空闲、分支与49盘身份）：

```bash
/home/xhk/miniconda3/envs/sglang-strata-a40/bin/python scripts/bench_granulekv_mix.py \
  --run /home/xhk/llm-inference/experiments/<新目录> \
  --stage performance --tokens 32768 --output 512
```

证据：`../experiments/mix_formal_32k_512_20261204/`，包含result、分阶段progress、
acceptance-summary、源码副本/哈希、驱动前后状态、DMA关闭回执与console日志。
SGLang生产基线`c038515a8a`，GranuleKV `7ebaa2c`。固定模型、正文hash与上述
32K门禁相同，FP16、page16、window4/lead1、每头预算32、Sparse GPU2135页，
原生总池40048 tokens，context33296、eager、无overlap、chunk1024、TP1，GPU0 A40。
CPU明确对齐旧vLLM的8200页：按原生HiCache上取整规则传入7.523074048十进制GB，
实际检查host_size=131200 tokens。之前hicache_size=8得到8720页，不能混称8GiB。

计时从Engine提交到全部流式输出及idle/status RPC排空结束，包含必要写回、
请求释放和前端消费；不是HTTP网络计时。populate、真实SSD回读校验、预热不计入。
先做一次B2/2-token非计时预热；各cold样本先清CPU/GPU，保留已提交SSD正文；
同一batch数的完整512-token cold样本兼作hot预热，hot开始前清GPU、保留CPU。
这满足full512 same-count热身条件，但没有另跑一份独立hot warmup，应与旧runner
区别记录。逐层oracle/profiler关闭，严格内存/页不变量检查保留；1800秒总门限、
120秒无输出进展门限。每组一次，不宣称稳定倍数。

| 场景 | 服务秒（含写回排空） | TTFT秒（B2取较大值） | 总输出tokens/s |
| --- | ---: | ---: | ---: |
| cold B1 | 96.532 | 8.353 | 5.304 |
| hot B1 | 88.884 | 0.581 | 5.760 |
| cold B2 | 167.509 | 9.728 | 6.113 |
| hot B2 | 160.369 | 1.008 | 6.385 |

四组全部PASS，六个正式请求各512输出，与此前`mix_set_32k_512_20261204`
完整输出逐token一致；输出紧凑JSON的SHA256为
`9a1281fac12f51f3c80f2ffbabe46fde10d1cac9059ba7419648f5898082cbbb`。
每组14336次Attention调用，B2每组14336次均为双请求，未退回两次B1。
cold B1与B2各读取1008个SSD→GPU层页、56308个SSD→CPU层页，确认共享历史
没有因两个请求翻倍；hot两组这两类新增读取均为0，H2D仍发生。
各组请求完整释放；含非计时B2预热共8个请求释放、57400次batch调用、86128次
请求层计算。退出码0、引擎/daemon正常关闭、模块refcnt=0、自有MPS停止；
49仍为BaM，其他盘状态与测试前一致，未扩大2GiB范围。

计时/验收工具10项CPU测试通过，覆盖写回排空计入服务时间、B2交错流、容量换算、
缺失终态/短输出/增量误读拒绝，以及假B2、未释放、oracle污染、hot重复SSD读取
不能通过验收。它们不模拟SSD；SSD正确性来自此前独立读回与本次真实设备运行。

至此本文件原计划1–5项在冻结32K、B1/B2范围完成。本次没有验证128K、更多并发、
小CPU预算淘汰或HTTP网络性能；A40结果不直接与旧V100S作算法加速比。
Strata的实际策略尚未接入：下一阶段复用既有plan/prepare/finish和搬运边界，
适配窗口/时机/放置决策，生命周期继续由引擎维护；不改变已验收Mix基线。
