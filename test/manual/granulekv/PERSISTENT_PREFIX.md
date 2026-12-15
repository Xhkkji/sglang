# 256K固定SSD前缀池

目标：同一份真实KV跨Engine/daemon进程复用，跳过重复Prefill；不改变Mix策略，
不提供通用持久化缓存、断电恢复或任意模型迁移功能。

## 本机位置与保护

唯一SSD：0000:49:00.0 / PHAO235601Q31P9EGN，保持BaM。
已批准区间[4096,45097160704)，本前缀保留[4096,15032389632)，恰好14GiB。
2026-12-16 起，[15032389632,30064775168) 为单卡 LooGLE 保留区，普通写回只用 [30064775168,45097160704)。
请使用 [当前单卡复现入口](TP1_REPRODUCTION.md)。禁止用旧版本写盘。
非系统盘之外的其他控制器、盘头、批准区间外数据均不操作。

本机元数据（gitignored，不推送）：
`python/sglang/srt/mem_cache/storage/granulekv/local-prefixes/registry.json`
及同目录 `qwen25-7b-256k-v1/`：
- tokens.json：262144个固定token IDs；source.json：正文来源和哈希。
- weights.json：本地safetensors各分片、索引、原始config的SHA256。
- summaries.pt：各层K页min/max，FP16，约0.875GiB；没有完整KV副本。
- manifest.json：token链式页身份、物理SSD槽、每层KV校验、摘要/权重文件校验。
- restore-reference.json：制作后冷恢复的短输出，用于独立进程重复验证。

输入是Project Gutenberg《War and Peace》正文，去书站头尾后保持原文，
使用本地Qwen tokenizer、不加特殊token，取前262144token，不重复拼接。
模型Qwen2.5-7B FP16/TP1，page16，NHD/layer_first，固定有效位置范围263168；
无新增RoPE scaling。只验证系统/IO复现，不声称模型具备256K任务质量。
更改权重、模型配置、RoPE、KV精度/布局或token前缀后不可沿用旧KV。

## 流程

1. 独占设备锁下生成BUILDING清单，提前保护保留区，记录模型权重指纹。
2. 原生chunked Prefill生成完整KV；制作期GPU池263200token，允许充分使用显存。
3. 全页CPU→真实SSD并排空，逐层完整读回校验；保存摘要和映射，原子发布READY。
4. 清GPU/CPU KV驻留，正式Mix恢复只使用每层2135 GPU页槽。CPU65544页槽。
5. 正常关闭DMA与自有MPS；新Engine导入时先核对权重、配置、文件校验和页映射，
   完整SSD读回校验，再清空读回暂存。仅恢复摘要和目录，无历史KV驻留。
6. B1/B2冷恢复各输出4token，与制作进程逐token比较。正常写回只用临时区。
   复用入口支持`--batches 1 2`，断言共享历史SSD读取量不随batch翻倍。
   原B2超时已定位并局部修复，见下方排查记录；制作入口仍限定B1。

每次导入完整验证读取14GiB、权重指纹读取模型文件，放在正式计时之外。
这是引擎KV冷态，不保证SSD控制器内部缓存冷态。摘要属于选块元数据，
其驻留不等于CPU KV预热。当前native准备池仍分配，正式实际租约受限。

## 入口

始终使用xhk自己的conda；SSD实验串行执行，使用新输出目录：

```bash
cd /home/xhk/llm-inference/sglang
PY=/home/xhk/miniconda3/envs/sglang-strata-a40/bin/python
# 只制作一次；默认输入位于experiments/prefix256k_input_20261208。
"$PY" scripts/bench_granulekv_mix.py --stage prefix-build --tokens 262144 \
  --output 4 --batches 1 --overlap --run /absolute/new/build-evidence
# 新进程复用，绝不回退到完整Prefill。
"$PY" scripts/bench_granulekv_mix.py --stage prefix-reuse --tokens 262144 \
  --output 4 --batches 1 2 --overlap --run /absolute/new/reuse-evidence
```

已有READY前缀时build明确拒绝，不隐式重建。失败BUILDING区间继续保护，不能当
空闲区重新使用。模型或校验不一致时导入拒绝，不静默命中或自动重算。
这些是实验动作，不新增产品策略开关。

## 分配与写入安全

- 当前SGLang统一runtime初始化排除与保留字节区间相交的物理槽，适用于不同页大小。
- BlockStore/SparseBlockStore的LRU和reset不能回收保留槽。
- 导入只发布固定槽的只读前缀条目并持有目录租约；请求尾页走现有私有claim。
- DaemonConnector提交WRITE前独立检查字节范围，即使分配器错误也拒绝覆盖。
- BUILDING写许可只用于显式制作；READY后即使旧build标记仍存在也禁止写保留区。
- 设备独占锁保持不变，普通实验不必加载前缀，也会避开它。

保护覆盖当前SGLang集成入口，不是SSD硬件写保护。不要删除local-prefixes目录，
不要使用绕过此保护的旧checkout、独立裸盘脚本或其他BaM项目覆盖该区间。
后续重建/删除前缀必须先排空并明确操作，当前不提供自动回收保留区。
制作前缀不修改GranuleKV核心IO、驱动及原生Strata工作树。后续超时修复仅涉及
GranuleKV注册区域适配器的CPU冲突检查，异步executor/CQ调度保持不变。

## 验收记录

结果以本次build/reuse目录的result.json、driver前后、dma-closed.json为准。
CPU测试包含保留槽跨reset/LRU、WRITE字节保护、BUILDING不可导入、错误身份/
元数据/槽映射拒绝；跨进程真实SSD和模型输出验证另记，不用CPU测试替代。

本轮异常记录：首次制作已完成14GiB写入及16384页完整校验，并通过B1冷恢复；
额外B2冷恢复时daemon报GranuleKV logical transfer timed out，未出运行时正常
关闭凭据。daemon自身在direct_io.close后写出的dma-closed.json已核对，进程退出、
模块refcnt0后才停止自有MPS。记录在prefix256k_build_20261208/failure-audit.json，
不能把首次整轮标PASS。前缀数据不重写；后续独立进程完整回读再验证B1。
首次制作时B2故障保留为待查项；后续排查见下文，没有以IO重构或放宽超时绕过。

最新只读上游检查：SSH fetch获得70a304dcfd。storage相关新增为KVCR传输遥测等，
没有本项目GranuleKV持久前缀实现；不整体升级或合并上游。

首次独立复用：`experiments/prefix256k_reuse1_20261208` PASS，完整读取校验
16384页，prefill_executed=false；冷边界GPU263200/263200空闲，CPU1048704/1048704
空闲，KV payload保留0，导入SSD WRITE0。恢复仅16token尾部Extend，GPU工作集
34160token，4个输出token与制作时B1完全一致。正常runtime DMA关闭、MPS停止、
模块引用0，49保持BaM、其他保护盘不变。CPU回归401项通过。

最终复用保护验证：`prefix256k_scratch_guard_20261208`用普通入口写入并回读
56MiB临时KV通过；随后`prefix256k_reuse2_after_scratch_20261208`再次独立导入，
16384页全量回读校验通过，manifest不变、4token输出不变，无完整Prefill，正常
DMA关闭/MPS退出/refcnt0。汇总：`experiments/prefix256k_acceptance_20261208/summary.json`。
额外CLI检查：已有READY时再次prefix-build在MPS启动前明确拒绝，不创建新实验目录。

## 256K冷恢复超时定位与修复（2026-12-08）

故障不来自重复读取共享前缀。保留现场的两笔131064-descriptor请求分别覆盖
0–3与4–7层，各2147352576字节，SSD地址交集0。空闲GPU重新导入既有前缀后，
B1也重现相同超时；只读栈显示scheduler等待GPU_READY，而daemon停在
`RegionTransferExecutor.submit`的`old[cursor:]`切片。

适配器对每个incoming区间复制剩余old列表，即使首项已不相交也先复制。两窗口
累计复制4275590544个引用。用保存的真实描述符做纯CPU重放，原版检查36.702秒，
去掉切片后0.296秒；前者超过默认30秒logical IO deadline。daemon登记第二笔
请求时阻塞，无法及时progress/refill第一笔，并非SSD实际传输需要30秒。
是否两窗口同时在途受时序影响，因此之前B1通过并不表示只影响B2。

修复仅用索引遍历代替切片复制；地址边界、读写方向、跨请求DMA冲突检查、
生命周期、超时和共享策略均保留。vLLM原有BlockLayout路径不经过这个外部引擎
注册区域检查；问题属于SGLang布局接入时增加的适配代码，不是vLLM原生IO协议。
GranuleKV 21项CPU测试通过，其中新增400个确定seed的区间oracle检查，覆盖
READ/READ、READ/WRITE、WRITE/READ冲突及WRITE/WRITE只读源共享。
SGLang持久前缀、批次共享和驻留预留46项相关回归通过。

真实SSD短验收：`experiments/prefix256k_b2_fixed_20261208` PASS。
Qwen2.5-7B FP16、单A40、256K相同输入、page16、GPU2135页/层、CPU65544页，
原生overlap、关闭CUDA Graph，各输出4token。无完整Prefill，无数值oracle。
导入先完整校验16384页，随后每次清GPU/CPU KV驻留再开始恢复：

| 冷恢复 | SSD→GPU字节 | SSD→CPU字节 | SSD总读取字节 | CPU→SSD尾页写回字节 |
| --- | ---: | ---: | ---: | ---: |
| B1 | 33030144 | 14998437888 | 15031468032 | 917504 |
| B2 | 33030144 | 14998437888 | 15031468032 | 1835008 |

完整前缀14GiB，末页16token按原生边界重新Extend，历史读取为14GiB减一页。
B2共享历史只读一份；私有尾页写回翻倍符合预期。两个输出均为
[572,11,323,279]，与原B1参考完全一致。H2D略有差异是逐请求驻留/选块的结果，
不把“共享SSD历史读取相同”扩大成所有方向IO与计算时间完全相同。
正常runtime DMA关闭、自有MPS退出、模块引用0，保留区不重写、驱动不切换。
这是一项4token恢复正确性门禁，不是256K持续decode吞吐验收。

CPU重放与地址分析：`experiments/prefix256k_b2_io_audit_20261208`。
修复前复现：`prefix256k_b2_diagnose_20261208`保留FAIL，独立daemon关闭回执已归档，
确认DMA关闭、进程退出和refcnt0后才停止其MPS；不把故障轮改记PASS。

正式入口复核：`prefix256k_b2_acceptance_20261208` PASS。新增精确SSD字节断言
在B1/B2均通过，完整前缀校验、输出参考、DMA关闭、MPS退出均正常。
Engine生成加status/drain耗时B1 30.761秒、B2 35.434秒，排除启动/导入/完整回读
与cold准备；仅4token短恢复，不作为持续decode吞吐。共有14笔约2GiB mixed
window正常完成；单笔IO期限与上述整条恢复耗时不同，不应混淆。

2026-12-09补齐写回前完整token序列与KV字节匹配，详情见[尾页写回去重](TAIL_WRITEBACK.md)。
上表B2双份尾页写回是修改前记录；后续相同尾页可共享一份SSD存储，
不同前缀或末token仍分别写回。
