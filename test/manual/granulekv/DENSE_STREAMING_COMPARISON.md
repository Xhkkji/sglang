# 容量受限 Dense 与 Mix：128K 真 SSD 短对照（2026-12-08）

## 两种 Dense 必须区分

现有产品 `granulekv/dense`：保留 GPU 前缀命中，忽略历史 CPU 命中；缺失历史
全部 SSD→GPU，然后补 CPU backing；全量 KV 驻留后运行原生 FlashInfer。
旧 vLLM 正式 Dense 也属此类，128K 给每层8387槽，Sparse只有2135槽。
它不是“GPU放不下完整KV”的容量受限对照。

本轮新增的是**仅实验入口启用的分块全量 Attention**。复用 Mix 的共享页租约、
CPU backing、异步 daemon、L2传输、实际需求淘汰、写回、请求生命周期和批次调度。
不修改原生策略/产品开关，不替换现有 Dense，也没有把 Strata 接入本轮。

全历史按最多1024页分段，历史段非因果、含新KV的尾段因果；用原生SGLang已使用的
FlashInfer返回LSE和 `_safe_merge_state` 合并全量softmax。仅合并Attention输出
不是直接相加或平均。消费完成事件确认后才能复用块槽位。新KV每层只写一次。
Dense不做稀疏选块；初次mixed读取仍用Mix的初始预测/CPU补集，后续预测保持有界，
实际需求遍历全部页。全选结果不能直接交给原来要求整个工作集同时驻留的执行器。

## 配置与边界

- 同一张A40 GPU0，Qwen2.5-7B-Instruct，FP16/TP1，page16，seed42。
- 冻结LEval narrative_qa记录13正文前131072token，hash
  `38e0fea1e8ffb7547bba089e191b7800ee1f60df6de621e91ebc92d5415d2226`。
- 每请求输出32token，temperature0/ignore_eos。两个请求使用同一正文，共享历史。
- 两路每层有效GPU页槽2135（34160token），CPU32776页（524416token）。
  一个128K请求有8192历史页，因此有效GPU槽只容纳约26%。
- Mix预算32/head，initial2/recent2，window4/lead1；Dense全量分块。
- 原生overlap开启、CUDA Graph关闭，FlashInfer fa2，最大同时请求2。
- 原生准备池131136token：先完整Prefill→全页CPU→真SSD→排空，再清GPU/CPU
  驻留。正式执行严格只能从2135页租约取物理槽。模拟的是正式恢复/decode的
  有效KV容量不足，**不是整个进程从启动开始就没有完整Prefill的显存**。
- 冷态在每个请求对之前清空GPU/CPU；热态保留此前相同模式冷跑的CPU缓存、清GPU。
  A→B在A完成且排空后提交B，中间不清缓存；不是2×B1。
- Engine流式提交到最终输出、写回和idle/drain RPC，排除populate与缓存重置。
  单次短测，无oracle/profiler计时，不是HTTP延迟，也不是512token性能。
- 用户授权可以共用剩余显存，入口新增显式 `--allow-shared-gpu`；默认仍拒绝
  占用GPU。两次正式128K的启动快照实际已无外部GPU客户端；未停止他人任务。

## 结果（秒，越小越好）

| 策略 | CPU初态 | 实测A→B | 同时B2 | A→B÷B2 |
| --- | --- | ---: | ---: | ---: |
| 分块全量Dense | 冷 | 354.445 | 240.730 | 1.47 |
| 分块全量Dense | 热 | 332.954 | 218.392 | 1.52 |
| Mix Sparse | 冷 | 34.737 | 35.964 | 0.97 |
| Mix Sparse | 热 | 12.841 | 11.421 | 1.12 |

B2 Dense÷Mix约6.69/19.12倍。**仅当前实现的短测比值，不宣称最终算法加速比**：
Dense是新接通的同步分块路径，多次plan/LSE合并和CPU页管理尚未性能优化，
Mix已经做过持续预取与CPU优化；两者Attention语义也不同。32输出的冷态被首轮
加载显著影响；Mix冷态合批没有更快，不能把2×B1折算替代实际A→B来美化结果。

| B2计数 | Dense冷 | Mix冷 | Dense热 | Mix热 |
| --- | ---: | ---: | ---: | ---: |
| SSD→GPU GiB | 0.0308 | 0.0308 | 0 | 0 |
| SSD→CPU GiB | 6.9684 | 6.9684 | 0 | 0 |
| CPU→GPU累计GiB | 231.0760 | 0.9403 | 231.1068 | 0.9710 |

冷态两路开始前gpu_free=gpu_size=131136、host_free=host_size=524416；保留的
只有SSD目录和小型选块摘要，不是KV payload。正式租约均34160token。
Dense B2每个样本有7,513,296次实际逐层GPU页淘汰；历史Attention访问量
15,139,656页，精确等于所有33个forward×28层×2请求的全部历史页之和。
33个forward含原生overlap丢弃的lookahead；返回每请求32token。
B2有924次双请求逻辑Attention层调用，A→B共1848次单请求调用。
Dense分段内还有多次kernel，不能把逻辑层调用次数说成kernel次数。
Dense B2共享历史搬运，因此H2D约为真实串行请求对的一半。

## 正确性与剩余边界

- 393项CPU回归通过（新增分段覆盖/容量、真实顺序计时、retained零IO与失败门禁）。
- 1K/18，强制每16页分段：4424次逐层独立FP32因果参考通过，原固定
  atol=.002/rtol=.002未改；冷热/串行/B2输出一致，并与旧全驻留Dense短例一致。
- 128K/32：Dense内部与Mix内部均冷热/串行/B2逐token一致；跨Dense/Mix输出
  **不同**，不把该实验当作Sparse质量等价证明。没有128K逐层全量FP32 oracle。
- 完整历史覆盖、物理槽预算、实际淘汰、真实SSD读取、热态SSD零读均有计数证据。
- 两路正常DMA关闭、私有MPS退出、libnvm refcnt0，49仍BaM，保护盘驱动不变。
- 仅等长历史/查询的共享前缀B1/B2实验路径；ragged历史明确拒绝。尚未验收
  分块Dense的取消/压力矩阵或生产HTTP，因此不能把它直接设为生产Dense默认值。
- 不更改GranuleKV核心。MPS helper仅加显式共用GPU选项，仍保护其他MPS实例，
  不改变compute mode、不杀他人任务，不增加sudo权限。
- 上游已查到a4d93b2ee0，相关新提交没有GranuleKV容量受限Dense实现；复用现有
  LSE合并而不整体更新引擎。原生Strata工作树未修改。

证据目录（llm-inference/experiments下）：
`dense_streaming_gate_20261208_attempt2`、`dense_streaming_128k32_20261208`、
`mix_pair_128k32_20261208`。每次保留源码快照、配置、输入hash、完整输出、IO计数、
驱动前后和DMA关闭凭据。首个短门禁在已通过数值检查后被不适用的“串行第二请求
必须H2D”测试断言挡住；实际GPU历史可复用，已新增retained初态检查并重跑通过。

此前 `dense_pair_32k512_20261208` 的21秒B2是全驻留Dense，不纳入本表。

## 复跑

使用xhk的sglang-strata-a40环境。只操作49盘批准的[4096,45097160704)区间。
两个命令顺序执行，每次使用新的结果目录，不能同时使用49盘：

```bash
python scripts/bench_granulekv_mix.py --stage comparison --policy dense-streaming \
  --tokens 131072 --output 32 --overlap --run /absolute/new/dense-directory
python scripts/bench_granulekv_mix.py --stage comparison --policy mix \
  --tokens 131072 --output 32 --overlap --run /absolute/new/mix-directory
```

只有用户明确授权共用GPU时才加 `--allow-shared-gpu`；记录实测竞争，不能仅凭
显存足够就声称无干扰。`dense-streaming`是实验选项，不新增产品策略开关。
