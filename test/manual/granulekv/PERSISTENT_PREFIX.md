# 256K固定SSD前缀池

目标：同一份真实KV跨Engine/daemon进程复用，跳过重复Prefill；不改变Mix策略，
不提供通用持久化缓存、断电恢复或任意模型迁移功能。

## 本机位置与保护

唯一SSD：0000:49:00.0 / PHAO235601Q31P9EGN，保持BaM。
已批准区间[4096,45097160704)，本前缀保留[4096,15032389632)，恰好14GiB。
剩余[15032389632,45097160704)约28GiB用于实验尾页和普通测试。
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
6. B1冷恢复输出4token，与制作进程逐token比较。正常写回只用临时区。
   256K B2发生独立传输超时，当前持久前缀入口限制B1，不声称B2通过。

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
  --output 4 --batches 1 --overlap --run /absolute/new/reuse-evidence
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
GranuleKV核心IO、驱动及原生Strata工作树未修改。

## 验收记录

结果以本次build/reuse目录的result.json、driver前后、dma-closed.json为准。
CPU测试包含保留槽跨reset/LRU、WRITE字节保护、BUILDING不可导入、错误身份/
元数据/槽映射拒绝；跨进程真实SSD和模型输出验证另记，不用CPU测试替代。

本轮异常记录：首次制作已完成14GiB写入及16384页完整校验，并通过B1冷恢复；
额外B2冷恢复时daemon报GranuleKV logical transfer timed out，未出运行时正常
关闭凭据。daemon自身在direct_io.close后写出的dma-closed.json已核对，进程退出、
模块refcnt0后才停止自有MPS。记录在prefix256k_build_20261208/failure-audit.json，
不能把首次整轮标PASS。前缀数据不重写；后续独立进程完整回读再验证B1。
B2故障不在本轮做IO重构或调整超时来绕过，作为256K并发后续待查项。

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
