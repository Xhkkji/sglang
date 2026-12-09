# 256K持久前缀：半容量GPU的串行/合批实验

当前状态：容量修正及256K冷B1/B2各32token门禁通过；512token正式性能待执行。
本轮首次启动在MPS/SSD初始化前被显存门禁拒绝；GPU3出现其他任务，剩余不足32GiB。
不换GPU、不停止其他任务、不缩小批准的128K物理KV池来凑结果。

## 固定配方

- 用户后续指定改用空闲GPU0（GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c）。
- Qwen2.5-7B-Instruct，FP16，TP1，page16，seed42，temperature0，ignore_eos。
- 已有262144-token前缀，原namespace/context263168；无新增RoPE设置，不重新Prefill。
- GPU物理KV池131072token=7GiB，各层共享8192页；B1/B2/B4总预算相同。
  模型权重、摘要、Attention workspace、CUDA上下文和池外哨兵开销另计。
- CPU65544页；eager，原生overlap，流式输出interval1。
- 先冷B1/B2各32token门禁；正式只有两组：A排空后B（各512token，组内保留缓存），
  以及同时B2（各512token）。两组各从GPU/CPU KV空态开始，SSD前缀保留。
- 正式组后只追加B4各8token，不跑热态矩阵、重复seed或B4长测。
- 计时含提交、全部输出、写回排空；不含启动、导入、完整回读、warmup和cold reset。
  记录TTFT、逐token时间、SSD/H2D/写回字节、真实Attention批次和尾页去重计数。
- 导入及结束各完整回读16384页。核对原四token参考，门禁B1/B2完整32token相同；
  正式A/B/B2完整512token相同，B4短输出与同策略前缀相同。
- 使用49盘已批准42GiB内的临时区写尾页；保留区14GiB不可覆盖。退出必须确认DMA关闭。

## 容量适配边界

`prefix-comparison`是显式实验动作，不增加产品策略。其worker info仅把逻辑请求上限
设为已冻结模型context；物理容量、allocator和原生req_to_token表不伪造。
Scheduler只在已提交SSD前缀的cold/hot恢复阶段免除全量native Prefill GPU行容量限制；
匹配SSD前缀、最多1024token后缀、Sparse工作集、CPU/SSD私有尾页仍由原准入检查。
原生、Dense、populate和legacy路径保留原限制。8192页显式预算不静默裁剪。

上游检查基点35aa932fb9：相对此前d1d867169c的scheduler/tp_worker相关提交为
session历史共享、multimodal修复及Ascend预热；未包含本项目SSD恢复容量适配。
没有merge/rebase或改动原生Strata工作树，GranuleKV核心没有修改。

## 执行

```bash
cd /home/xhk/llm-inference/sglang
PY=/home/xhk/miniconda3/envs/sglang-strata-a40/bin/python
GPU=GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c
# 必须用新的证据目录。门禁通过并核对关闭后，才执行下一条。
"$PY" scripts/bench_granulekv_mix.py --stage prefix-comparison --tokens 262144 \
  --output 32 --batches 1 2 --overlap --gpu "$GPU" --allow-shared-gpu \
  --run /home/xhk/llm-inference/experiments/prefix256k_half_gate_20261209
"$PY" scripts/bench_granulekv_mix.py --stage prefix-comparison --tokens 262144 \
  --output 512 --batches 1 2 --overlap --gpu "$GPU" --allow-shared-gpu \
  --run /home/xhk/llm-inference/experiments/prefix256k_half_pair_20261209
```

`--allow-shared-gpu`仅沿用用户本轮授权；仍检查空闲显存至少32GiB，不能降低门禁
掩盖B4摘要/workspace的真实需求。有其他GPU任务时成绩标明共用，不能冒称独占性能。
现有prefix-build/prefix-reuse四token流程和持久元数据不变。

## 后续只分析、不执行

7GiB GPU KV预算对应256K全量的50%、512K的25%、1M的12.5%。
更长输入会扩大CPU KV、摘要、首次SSD恢复量和选块扫描成本，不能只改context_length。
现有42GiB区间保存14GiB的256K前缀后只剩28GiB临时区；再保存独立512K前缀需28GiB，
会耗尽尾页空间。1M前缀单份约56GiB，已超过批准总区间。需另行规划，不能覆盖旧前缀。
相同前缀增大batch可共享历史IO，但每请求仍有Q/Attention、摘要/工作区和私有尾页；
B4短测不证明持续吞吐随batch线性增长，也不授权更多batch或更长上下文实验。

## 2026-12-09 GPU0短门禁排查

CPU容量边界修正已提交7c098e891c，原411项回归及新增11项测试通过。
`prefix256k_half_gate_gpu0_20261209`：真实冷B1/B2均输出32token，分别37.051/44.257秒；
共享历史均读取15031468032字节，均写2752512字节。B2完成6次全页检查、实际写3页、
复用3页；batch内部输出相同，但从第5个token起与B1不同。因此状态FAIL，不报正式性能通过。

`prefix256k_half_numeric_gpu0_20261209`：复现该差异。B1第5个输出top2为
11:10.2265625、323:10.2109375；B2为323:10.2734375、11:10.21875。
前四token与不可变参考一致，不代表后续全序列相同。导入与结束均完整校验16384页，
全部持久元数据指纹未变，正常runtime DMA关闭和MPS退出。

数值归因暂未完成，不把差异直接视为允许误差。后续first-extend诊断在进入模型前
即于导入第一个512MiB纯READ发生logical transfer超时；没有执行新写入。
保留`prefix256k_first_extend_20261209`失败现场和daemon独立DMA关闭回执。
确认refcnt0后，对本轮遗留scheduler/detokenizer/worker发送SIGTERM并停止自有空闲MPS；
没有SIGKILL、驱动切换或改变timeout。重试为`prefix256k_first_extend_retry_20261209`。

数值归因重试完成，未更改timeout：导入/结束完整SSD校验通过、元数据未变、正常DMA关闭。
首层Q/K/V和选块在B1/B2逐位一致，Attention输出最大差0.0009765625；第1层选块集合
已有4页对称差，第2层继续放大。最早差异位于FA2归约，不是重复SSD读取或私有页串用。
FlashInfer `fixed_split_size`文档明确支持固定页数的split-KV，以避免batch改变softmax归约。
CompactAttention固定256页分块，不修改稀疏预算、页映射或预取策略。
全部422项CPU回归通过。`prefix256k_fixed_split_20261209`真实SSD冷B1/B2各32token
输出完全一致，保留原四token参考；完整前后校验16384页、元数据指纹不变、正常DMA关闭。
此轮启用逐层快照及logits诊断，时间不作为正式性能。第0层Attention输出也已逐位一致。
后续层仍可有原生线性运算的微小batch舍入差异，不声明所有中间tensor逐位相同。
当前32token门禁已通过，不为追求中间tensor一致额外启用全局确定性推理或改动原生算子。
正式512token仍保留完整输出一致性门禁。


## 512token首次正式轮与数值适配

`prefix256k_half_pair_gpu0_20261209`：实际串行234.425秒（A149.864/B84.561），
同时B2为196.224秒，暂测比值1.195；B4各8token为45.399秒。所有请求长度完整，
B2真实合批14364次、处理28728个请求层；B4真实合批252次。冷历史均只读一份
15031468032字节，串行B历史SSD读取0。B2检查66个尾页、写33页、复用33页。

本轮最终FAIL：串行A/B512token一致，B2内部一致，但B1/B2第260个输出开始有14处
不同，不能将上述时间宣称为全部正确性门禁通过的正式性能。B4短输出一致，前后SSD
完整校验与元数据指纹、DMA关闭均通过。固定FA2分块解决了最早的Attention归约差异，
但原生模型矩阵计算剩余的跨batch舍入差异会在更长输出中放大。

下一数值适配仅在显式prefix-comparison中调用SGLang现有batch_invariant_ops，
保留逐请求选块的bmm（其形状本来不随请求batch变化）。不使用全局deterministic开关，
因为本机该开关还会禁用FlashInfer radix/HiCache；不改变生命周期来迁就数值对照。
SM86原FP16 GEMM三阶段需106496字节shared memory，超出A40的101376；局部改为
两阶段，tile及归约顺序不变，其他架构/精度配置不变。四种Qwen矩阵尺寸的独立GPU
验证在batch1/2/4/16/32逐位一致，FP32对照按既定atol=rtol=.002通过。

首次直接启用全部原生invariant算子和第二次BMM配置不兼容的失败分别保留在
prefix256k_invariant_gate_20261209、prefix256k_invariant_gate2_20261209；均收到
runtime DMA关闭、refcnt0后清理本轮残留进程与自有MPS。没有重建前缀、切驱动或扩大SSD区间。


`prefix256k_invariant_gate3_20261209` PASS：保留原生逐请求bmm，仅复用原生invariant
矩阵算子后，256K真实SSD冷B1/B2各32token全序列一致、原四token参考不变；前后完整
16384页校验、元数据指纹不变、正常DMA关闭/MPS退出。之后按此相同数值配置复测512token。


## 512token正式对比完成

`prefix256k_invariant_pair_20261209` PASS。GPU0、Qwen2.5-7B FP16/TP1/page16、
131072-token物理GPU池（约7GiB）、8192页/层共享Mix预算、CPU65544页、原生overlap、
固定256K SSD前缀。两组各从GPU/CPU冷态开始，排除导入/完整校验/warmup/reset计时；
A排空后B串行和同时B2各输出512token，另做B4各8token短测。

串行A→B总258.285秒，A/B均512且输出完全一致；同时B2为209.670秒，两个请求
均512且输出完全一致，实际合批attention_batch_size_2增量=14364。B2相对串行约1.232×，
说明本轮同前缀合批降低了两个请求的总服务时间。B4短测45.563秒，4请求均8token、真实
attention_batch_size_4=252，仅作机制/生命周期检查，不作长程性能结论。

冷历史读取保持一份：本轮正式样本各组按持久目录复用14GiB前缀，尾页写回按完整
前缀+当前token校验；正式样本（不含预热）共写回91,750,400字节，其中100页实际写入、36页去重共享。
最终累计计数包含B2预热：92,667,904字节、101页写入、37页去重，
累计B2 Attention调用14448次，其中84次属于预热；不要混作正式样本增量。
结束时GPU/CPU池全部释放、pending completion=0、前缀16384页再次完整回读校验，
manifest/摘要/权重元数据指纹未变，runtime DMA关闭、自有MPS退出、49保持BaM、
其他盘驱动不变。

与上一轮默认数值相比，固定FA2分块+A40 SM86局部batch-invariant矩阵配置后，
512token串行/B2/B4完整输出门禁均通过；时间变化包含数值算子开销，不能与未通过
一致性门禁的上一轮直接作性能结论。后续仅分析更长上下文/更多batch，当前不执行。
