# 独立多卡分支：接口与阶段验收

2026-12-13；分支 `xhk/GranuleKV-sglang-multigpu`，未合并原单卡分支。

已验证 GPU2/GPU3 各自通过独立 SQ/CQ 访问 SSD49，单主机 controller/Admin Queue
所有者，两卡各自 resident CQ 服务。保留混合提交、部分目的地 ready、complete 回收。
新连接器位于 `storage/granulekv/multigpu`，仅通过显式部署入口使用；原 TP1
DaemonConnector 仍是默认。新 owner 只持有一次 SSD 锁，关闭一个 rank 不关闭兄弟 rank。

2026-12-14 起，双卡租约由每 rank 14 GiB 扩至 56 GiB。rank0 批准区间
`[15032389632,75161931776)`，rank1 `[75161931776,135291473920)`。
以 GranuleKV 的 `gids_module/granulekv/multigpu/g202.py` 为准。旧部署不可复用。
原单卡配置和双卡临时区部分重叠，设备锁必须互斥。不要同时运行、复用临时目录或清盘。
14B BF16 每 rank 每页 1.5 MiB，可放 38,229 个完整页。CPU 和 GPU 预算不随之扩大。
其中 21,845 页可用于普通写回。槽位 [21845,38229) 为 14B LooGLE 专属持久区，
每 rank 24 GiB。普通运行仅能读取持久区。禁止使用旧版本写入和覆盖持久目录。
下文 14 GiB/rank 是扩容前的实验配置。
原 256K 前缀 `[4096,15032389632)` 的权威元数据继续在原 sglang/local-prefixes。
部署、GPU UUID、rank 身份、区域范围在 IPC 分配前校验；CPU 是唯一写回源。

BF16 改动只涉及原始字节散列与 compact Attention 的 dtype 支持。FP16 散列不变。
FP16 原 FP32 oracle 门槛 atol=rtol=0.002 保留。BF16 最初使用独立原生 FA2 对照
逐位相等（显式逻辑位置 mask、非分页输入），但该参考的自动分段与生产不一致，
已由下文的同固定分段 ragged 参考取代。最初24组 B1/B2/B4的结果全相等；相对
FP32 的旧门槛仍单独记录：4 组各有 1 个数值超限，原生 FA2 存在完全相同偏差，
不能称 BF16 通过了旧 FP16/FP32 门槛。模型级质量仍需下一阶段验证。

验收：49项CPU回归；FP16 28Q/4KV、BF16 20Q/4KV各24组单层Attention。
`test/manual/granulekv/run_multigpu_daemon_gate.py` 使用私有MPS和两个独立IPC客户端，
各rank写/读1200×4KiB，覆盖混合GPU/CPU目的地、超descriptor池refill、并发请求，
BF16原始字节完全一致。rank/owner关闭凭据齐全、MPS已停、libnvm refcnt=0。
该门禁写入各rank已批准scratch起点，不触及持久化前缀，也不切换任何驱动。

本机证据：`experiments/gkv_tp2_daemon_20261213`、
`experiments/gkv_bf16_native_contract_20261213`。
该早期阶段仅完成独立IO/IPC/Attention；后续TP2模型及生命周期进展见下文。

## 阶段 3：资源解耦与原生 DCA 第一 chunk

独立 HostResources 已提交 f6535a3890：CPU KV 的物理分配、DMA 注册继续由
GranuleKV daemon 持有；SGLang 借用原生 HostKVCache 页分配与传输组件，不开启
HiCache Controller 或 radix 树。TP2 使用 GranuleKVChunkCache，只增加 Sparse
reset/progress/close 生命周期，原生 ChunkCache 的 Prefill 行管理保持不变。
原单卡仍按原 HiCache 路线；两个原始工作区与原始分支没有切换或合并。

DCA 保留原权重、RoPE、五种 Q 视图和原生 Prefill。Sparse restore/decode 只在
input+output<=253952 的第一 chunk 使用 intra Q，K 位置及长度缩放保持原语义。
注意 SGLang 会另外加载模型的 sparse_attention_config.json，超过32768 token
的原生 Prefill 会启用模型自带 sparse 策略；没有删除或关闭该配置。

2026-12-13 短模型门禁通过：Qwen2.5-14B-Instruct-1M，BF16、TP2、page16、
eager、同步 scheduler、Prefill chunk1024，GPU2/GPU3。1K/8K 各 B1/B2、输出32；
每组先完整原生 Prefill 写入各rank SSD区间，再排空、清空GPU/CPU驻留，独立
SSD回读逐层散列一致后恢复Mix。每rank GPU Sparse池4096页（65536 tokens），
短测Host预算8十进制GB。B2两请求输出完全一致，1K/8K首token与原生Prefill一致。
同前缀同token尾页两个rank各成功去重；完整前缀写入每rank分别96MiB/768MiB。
全部rank/owner正常关闭回执齐全，私有MPS已停止，libnvm refcnt=0。

证据：experiments/gkv_tp2_model_standalone6_20261213。
1K B1包含首次FlashInfer JIT，不能用于性能比较；本轮不是性能基准。
独立native DCA Attention数值门禁4例，atol=rtol=0.002；旧单卡FP16 compact
Attention24例维持原FP32门槛。CPU最终全量432项通过。
不同尾token、取消与实际模型BF16逐层数值诊断，以及128K门禁仍在继续，不声称完成。

预检在MPS/controller/DMA前验证模型、保护区间、两rank独占范围及完整前缀+尾页
容量。恢复过程仍由引擎维护共享引用、逻辑位置、页代次及在途完成；异步IO协议
和GranuleKV resident CQ未改。未启用跨chunk、跨主机、PD、TP2 overlap或CUDA Graph。

重新只读获取upstream main 6bc65fea5a：DCA此前已由c0b790cf7f（#32114）移除，
未发现能直接替代本次保留DCA语义的HiCache修复；未升级或合并上游。

## 历史验收停点：真实模型 BF16 数值口径（下文记录修正与重新验收）

短请求功能/IO通过不等于数值验收完成。进一步对真实14B模型第一层的16-token
Extend做独立非分页BF16 FA2逐位对照，两个rank均失败。每rank输出40960元素：
rank0有11724个不逐位一致，最大差0.0078125；rank1有11885个，最大差0.015625。
未放宽阈值，也未把不同内核的BF16结果重命名为通过。

已保存真实Q/K/V、逻辑位置与输出，在GPU0离线重算（无SSD/IPC/TP参与）：
- 独立重新创建的分页FA2与线上结果逐位相同，两个rank差异均为0。
- 非分页FA2的causal与显式逻辑mask两种参考都复现同一差异。
- 原生DCA第一chunk与线上最大差0.00390625；按atol=rtol=0.002，
  rank0仍有1个、rank1有3个元素超限。
- 以FP32 Attention为参考，线上及原生DCA分别都出现rank0 1个/rank1 5个
  超限；非分页FA2则为7个/22个。不能仅凭非分页参考不等就判SSD读错，
  也不能仅凭贪心输出相同就宣称完整正确性验收通过。

证据指向BF16 Attention内核数值差异，而非本次SSD内容或rank地址错配；仍需明确
跨内核BF16验收口径，或者决定是否改变该路线的Attention计算。遵循skill的
“保持现有数值标准，不为通过而放宽”，没有跳过失败门禁继续128K或推送模型运行代码。
不同末token、取消和拒绝路径的扩展硬件脚本已准备，但本轮在数值检查处停止，
不计为通过。128K、跨chunk与更长上下文未执行。

证据：experiments/gkv_tp2_model_numeric_20261213/numeric-analysis.json；
诊断入口test/manual/granulekv/analyze_multigpu_numeric.py。所有本轮模型进程已结束，
最终两个rank及owner均有正常DMA关闭回执，私有MPS已停止，49盘保持BaM，其他盘未动。
一次早期启动失败发生在rank1设备索引检查：外层测试进程过早退出导致owner未给出
正常回执。该次未提交任何IO，已核实全部请求槽request_id/generation=0、控制槽仍在
GPU分配握手、无Host分配、owner已退出、驱动引用为0，之后才停止该次私有MPS。
对应standalone3/cleanup.json保留异常回收依据，不伪造正常DMA关闭回执。
测试runner现会保持父进程存活，等待owner关闭后才处理失败；后续失败均正常回收。

该历史停点时只推送了Host资源解耦提交f6535a3890；当时TP2模型/DCA运行
集成、扩展门禁和本节记录保留在本地，未合并或推回原单卡分支。

## BF16 验证修正（2026-12-13）

本轮保持生产 CompactAttention 固定256 pages（page16即4096 tokens），不改SSD
IO或BF16存储，不改FP16原atol=rtol=.002门槛。修正仅在manual门禁：独立整理
连续逻辑KV、显式原始token位置mask、ragged FA2固定4096 tokens，与生产逐位对照。
原single参考会自动按256-token分段；两rank真实首层快照只改变分段即可逐位复现
线上结果和旧参考结果。故不同分段之间的逐位断言不是有效的适配正确性门槛。

独立FP64数学检查不只考虑最终BF16输出量化，还考虑融合FA2中P权重、分段O及
最终O的BF16舍入。令u=eps(BF16)/2，A=sum(p*abs(V))；使用明确的保守舍入边界
(4u+3u²+u³)/(1-u)*A，加上原.002绝对/.002相对的FP32计算预算。
这不是把旧FP16门槛冒称为通过：旧FP64超限、最近BF16的不可避免超限、原生DCA
同输入误差以及逐元素相对原生的超限均继续记录，不根据实测误差自动调阈值。
边界用于补充数学检查；独立同分段逐位一致仍是强制条件，不能仅凭宽边界放行。
该边界针对有限正常BF16值和当前FA2实现，不代表全模型质量或所有硬件误差保证。

首次扩展检查发现末层不仅有最终量化误差，故保留两次未通过尝试的记录，未推送：
experiments/gkv_tp2_model_numeric_fixed_20261213、gkv_tp2_model_native_numeric_20261213。
末层原生DCA同样有旧门槛超限；所有相关失败均已正常DMA关闭、停止私有MPS。
离线已保存首/末层快照全部满足同分段逐位检查和上述舍入边界，注入错误输出被拒绝。
证据：experiments/gkv_bf16_split_diagnosis_20261213/extended-results.json。
CPU434项通过；FP16/BF16各24组B1/B2/B4单层回归通过（FP16原标准不变）。
真实模型前/中/末层、恢复/首个Decode、不同尾token和取消门禁正在继续。


独立数值工具已提交并推送2858fb4ab1，仅manual工具/CPU测试，不包含运行集成。
继续生命周期门禁发现：原SSD目录匹配比较了native可复用limit之外的当前尾页，
导致仅最后token不同的请求无法复用已确认历史。现仅比较limit以内完整页，
保留全前缀链式key、namespace隔离；当前页仍重算，写回去重仍逐token及逐字节
核验。原生radix规则未改。旧20组“与旧实现完全一致”的镜像测试替换为5组
显式limit场景，并新增3组错前缀/命名空间/短输入边界测试；最终CPU422项通过。
此修正目前只在独立多卡工作区，原单卡分支未合入。


## 阶段3短模型与生命周期完成

experiments/gkv_tp2_model_lifecycle_fixed_20261213：1K/8K、BF16 TP2 page16，
B1/B2各输出32。每rank共72次真实首/中/末层（0/24/47）恢复与首Decode检查，
独立同分段参考逐位相等、FP64舍入边界无超限。B1/B2首token均与对应native
Prefill一致；不同末token请求未尾页去重；流式取消在3个输出token后生效；
超过1024-token的恢复尾段通过原生Engine ValueError拒绝，未新增IO/资源租约。
两rank正常DMA关闭回执、owner关闭回执齐全，私有MPS停止、libnvm引用0。
CPU最终422项通过，FP16原24组数值标准保持；此前失败现场完整保留。

已完成的范围：独立Host资源、TP2模型/DCA第一chunk、跨rank选块并集与容量
协调、真实冷SSD恢复、共享历史/私有尾页、取消/拒绝/正常释放。
待验：128K模型与更长运行；跨chunk、跨主机、PD、TP2 Graph/overlap均未启用。
不把这轮逐层诊断用时当成性能成绩，不宣称完整模型质量与1M上下文已验收。

本机复现（每次使用新的绝对run目录，脚本检查GPU2/3空闲和批准区间）：

```bash
GRANULEKV_TP_GATE_DIAGNOSTICS=1 /home/xhk/miniconda3/envs/sglang-strata-a40/bin/python \
  test/manual/granulekv/run_multigpu_model_gate.py --run /绝对路径/新的验收目录
```

128K仍沿用同一脚本，加GRANULEKV_TP_GATE_TOKENS=131072，不修改策略；
输出默认32，native Prefill允许完整上下文驻留，正式Sparse GPU池每rank65536
slots（6GiB），Host每rank16GiB，SSD每rank14GiB，只在已批准scratch内写入。


## 128K门禁：首次运行与测试边界修正

experiments/gkv_tp2_model_128k_20261213：128K完整Prefill、每rank12GiB真实
SSD写入及逐层SHA回读通过；B1/B2各生成32token，B2两输出一致，首token与
native Prefill均为40。不同尾token双请求生成通过，新增尾页未错误去重；
每rank30次首/中/末层恢复/首Decode数值检查通过。
该次未算全门禁PASS：取消用例申请128输出，超过为主测试32输出预留的上下文
上限131136，先被Tokenizer拒绝，未测试到取消路径。所有DMA已正常关闭、
私有MPS停止。修正仅在测试脚本：上下文上限预留2048 token，128K时为133120，
涵盖取消和1056-token后缀拒绝用例；实际输入/正式输出、KV池和策略不变。

原生DCA Prefill出现缓存分配重试日志，回收后继续完成，未发生终止性OOM。
这是应保留的A40加载峰值/缓存行为记录，不能当作性能已经优化的证明。
正式Sparse逻辑工作集每rank6GiB；为native Prefill分配的约12GiB GPU底池仍保留，
不应把逻辑6GiB工作集说成整个进程仅占用6GiB KV显存。


第二轮experiments/gkv_tp2_model_128k_lifecycle_fixed_20261213还确认了128K取消：
每rank36次数值检查通过，released计数从5增到6，随后cold释放全部CPU/GPU页。
最终探针仍未进入Sparse尾段检查，因为native max_req_input_len同时取物理底池
容量与context上限的较小值。该次失败属于测试只修了context但未修池余量；
已保留失败和正常关闭凭据，不标为整门禁PASS。
最终脚本将两者都预留2048 token（128K时133120），Prefill底池约12.1875GiB，
Sparse逻辑池仍6GiB。补测主B1/B2输出1（32输出已独立完成两轮），生命周期
不同末token仍32输出、取消仍申请128输出。不是调整生产策略来绕过验收。


## 128K最终验收完成

experiments/gkv_tp2_model_128k_probe_final_20261213整体PASS。配置仍为14B-1M、
BF16、TP2、page16、eager/synchronous、native Prefill chunk1024；input131072，
context/Prefill底池上限133120，正式Sparse工作集65536 slots/rank，Host16GiB/rank，
SSD14GiB/rank。完整12GiB/rank落盘、清驻留、SHA回读、冷恢复通过。
本次主B1/B2各1输出作为最终边界补测；此前两次B1/B2各32输出已通过，不能将
1输出耗时混入32输出结果。不同末token B2各32输出通过且不去重；申请128输出
的流式取消通过；1056-token未知后缀被Sparse的1024-token Extend门禁拒绝，
两rank IO计数/CPU及GPU空闲页不变。本次每rank27次数值检查全部通过。
两rank/owner正常DMA关闭，MPS停止，libnvm引用0；原256K前缀保护区未用于写入。

已完成的128K B1/B2 32输出统计中，每rank每组真实SSD读字节均相同：
SSD→GPU 56,623,104 bytes，SSD→CPU 12,826,705,920 bytes；B2共享前缀没有重复
读两遍，尾页每rank去重2页。不同尾token的用例去重增量0。该数据是IO/共享
正确性证据，不代表吞吐性能结论；所有实测均带独立数值诊断和额外回读。

本轮BF16数值阻塞、资源解耦、TP2短/128K模型及取消/拒绝/释放阶段已完成。
仍不宣称跨DCA chunk、1M、跨主机、PD、TP2 CUDA Graph/overlap或性能复现已完成。
两个仓库继续独立多卡分支，未合并任何原单卡分支。GranuleKV核心本轮无新增改动。

## 128K 同步 Engine 服务基线

使用上面的模型入口，设置 GRANULEKV_TP_PERFORMANCE=1，取消诊断环境变量。
默认 131072 输入、每请求 128 输出、seed 42，模型及池配置同上。每种模式独立冷启动，
其冷测结果为相应热测准备 CPU 缓存，热测前仅清 GPU。两次 B1 保留中间缓存，
各自排空。两种模式均使用相同输入。计时含流式交付及最终双卡排空 RPC，
不含模型加载、内核预热、前缀生成和缓存重置。计数器中的 ns 为可能重叠的主机区间，
不代表独占 GPU 时间。D2H 按真实复制的有效 token 和每层分片大小计算。

实验 gkv_tp2_sync_baseline_20261213，单次 Engine 测量，单位秒。

| 缓存 | 串行 | 合批 | 串行/合批 | 串行首请求 TTFT | 合批 TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冷 | 160.348 | 157.609 | 1.017 | 68.572 | 86.667 |
| CPU 热 | 94.592 | 77.854 | 1.215 | 3.500 | 6.537 |

冷测 B2 每 rank 读取历史与一次 B1 一致，直达 GPU 56623104 字节，CPU 12826705920
字节。热测及串行第二次没有 SSD 读。B2 两组每 rank 各有 6144 次双请求层调用。
冷合批首 token 增加约 18 秒，rank0 mixed_progress 主机区间由 3.14 增至 20.96 秒，
包括完成检查、等待及状态更新，不能全部归因于 SSD。所有样本输出一致。
Prefill 显存分配重试后完成，双 rank 和 owner 均正常关闭 DMA，MPS 已停止。

## TP2 Overlap

同一入口增加 GRANULEKV_TP_GATE_OVERLAP=1，诊断和计时分别运行。复用原生结果队列，
提前执行的完整页只在输入被确认后写回，结束时不提交多执行的一步。
gkv_tp2_overlap_short_20261213 通过 1K、8K 数值、不同尾部、16/17 输出及取消检查。
gkv_tp2_overlap_perf_20261213 使用相同 128K 输入与每请求 128 输出，全量 token 对齐。
冷串行 163.104 秒、冷合批 156.778 秒，热串行 95.297 秒、热合批 78.775 秒。
每请求多执行一步，合批每 rank 实际写入 8 页、去重 8 页。单轮数据未体现稳定加速，
逐层选块依赖和步末完成事件仍存在。开启原生 overlap 不表示层内等待已消除。

## 双卡逻辑 Radix 与 DCA 复用边界

原生 DCA 计算实测见 gkv_tp2_dca_forks_20261213，模型入口设置
GRANULEKV_TP_PREFIX_PROBE=1。该诊断比较每层原始 BF16 KV 的 SHA256，
以独立原生 Prefill 生成数据，未用 SSD 恢复，不能作为性能实验。
首次运行沿用了模型脚本的 real_ssd 标记，现已修正探针的标记和输出数。

* 4096 输入改变末 token，前 4080 token 在两个 rank 的 48 层均一致。
* 32768 与 34816 输入共享前 32768 token。原生 DCA 稀疏策略切换后，
  两个 rank 各 47 层的 KV 不同，禁止跨阈值共享。
* 34816 输入仅改末 token，前 34800 token 各 47 层不同，前 33792 完全一致。
  34816 和 35840 输入在前 33792 也完全一致。稀疏计算依赖当前块末尾的查询。

TP2 专用 CPU RadixCache 保存逻辑记录，原生 GPU 树不接收 SSD 索引。
严格恢复先检查完整稀疏计算块，再应用原生当前 token 上限。物理键也包含
所属块末页的链式哈希。超过阈值的非整块 populate、缺失和异尾请求在该
实验路径拒绝。此前 128K 异尾测试只能证明没有误去重，不能证明历史 KV 可复用。

gkv_tp2_radix_dca_20261213 通过 8K、34816 输入的真实盘诊断、取消与拒绝，
gkv_tp2_radix128_20261213 通过 128K overlap 受控实验，冷串行 161.211 秒、
冷合批 158.130 秒、热串行 95.383 秒、热合批 78.380 秒。与同步基线输出一致。
只验收预生成前缀的逻辑索引及严格恢复。动态缺失补算、变长末块发布、
淘汰与请求取消联动需要单独验收，不能把该数据称作动态服务结果。
