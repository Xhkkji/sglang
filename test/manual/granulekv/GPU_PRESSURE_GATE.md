# 受控 GPU 容量压力门禁（2026-12-05）

## 当前状态与执行约束

生产基线：SGLang `b113f44d87`、GranuleKV `8fe6588`；两个仓库均为
`xhk/GranuleKV-sglang-cache-linker`。本轮压力工具 CPU 检查已通过，新的
真实 GPU 压测尚未运行。四张 A40 被其他用户训练任务占用，不抢占或停止其任务。

用户最新要求：覆盖不足等常规问题自行调整；GPU 不空闲时推进实现，用 CPU 等
可用资源验证，真实 GPU 压测后补。只在重大逻辑问题/未知 DMA 状态时保留现场
并暂停相关硬件操作。下方历史失败不再意味着整个计划停止。

## 上轮真实结果：正确性通过，压力覆盖不足

证据：`../experiments/mix_pressure_32k_gate_20261205/acceptance-summary.json`。
GPU0、真实49盘、42GiB配置，32K/18输出cold B1/B2和hot B2均完成。
1930页预算生效，但三组淘汰/重新分配均为0；两请求使用相同正文，历史页共享，
实际访问并没有填满池。跨28层分配27647/27728/27728次，平均987/990/990。

2520次逐层FP32参考、627947个历史层页真实SSD校验通过；五个请求18-token
输出与已验收参考一致，正常释放。引擎/daemon DMA关闭，自有MPS停止，refcnt0，
49仍BaM、保护盘驱动未变。这是覆盖失败，不是IO/数值失败，不计作压力验收。

## 本轮负载与容量

独立观察器 `sparse_pressure_validation.py` 调用原有LRU分配器，不替换选块、
准入、IO或生命周期。原生总池40048 tokens、page16、每头budget32、window4/lead1
不变。CPU统一为8200页，与正式计时基线相同；默认生产GPU池仍2135页。

- B1：965页，即 `28 heads × 32 + 2 initial + 2 recent + 65 query pages`。
- B2：1930页，两份不同的真实32K正文；仍满足两请求保守准入上界。
- query pages继续按最大1024-token Extend及partial页保守计算。
- 只在已有idle/cold排空并释放GPU池后改变实验预算；live/active/quarantine拒绝调整。

正文来自既有 `experiments/strata_a40_20261128_071856/inputs.jsonl`：

| 正文 | token SHA256 |
| --- | --- |
| A：LEval natural_question 11 | `55654d95f05461d73b71de5f9c1756868f3749c1eb8dfc5005f00cd6680b2d26` |
| B：LooGLE shortdep_cloze 1 | `17fd9c227d0ea87a5c5723baa82560675f6f268eeb026596eef770dcd8bfe708` |

先分别完成原生Prefill、全量历史页写SSD，再清空GPU/CPU。两个正文共4096页，
独立真实SSD校验后，依次运行A cold/hot B1、B cold/hot B1、[A,B] cold/hot B2。
B2必须确实是每层一次批量Attention；独立B1和B2的对应输出逐token一致。
A的完整输出还必须与正式2135页/512输出基线的对应前缀一致。
短门禁使用逐层FP32和真实SSD独立回读；长门禁禁止oracle，不用于性能报告。

观察器记录真实LRU淘汰、同页再次分配、发生淘汰的step。每组必须实际淘汰和重入，
至少两个step出现淘汰；512输出还要求step>=256仍有淘汰。若仍无覆盖，保留结果，
继续检查负载/访问集并调整实验；不得降低准入保护或删除覆盖断言凑通过。

## 复现命令与结果判定

选择当时空闲GPU的UUID，runner仍会拒绝有客户的卡。42GiB配置为
`/home/xhk/llm-inference/granulekv-local.json`；只允许49盘的
`[4096,45097160704)`，不触碰其他盘。范围来源见GranuleKV skill的
`references/g202-driver-policy.md`及`experiments/ssd49_full_weights_audit_20261204`。

```bash
/home/xhk/miniconda3/envs/sglang-strata-a40/bin/python scripts/bench_granulekv_mix.py \
  --run /home/xhk/llm-inference/experiments/<新的短门禁目录> \
  --gpu <空闲GPU的UUID> --stage restore --tokens 32768 --output 18 \
  --hot --validate --pressure
```

短门禁通过后：

```bash
/home/xhk/miniconda3/envs/sglang-strata-a40/bin/python scripts/bench_granulekv_mix.py \
  --run /home/xhk/llm-inference/experiments/<新的长门禁目录> \
  --gpu <空闲GPU的UUID> --stage restore --tokens 32768 --output 512 \
  --hot --pressure
```

`pressure-progress.json`持续保存每组实际输出、压力和IO统计。只有所有数值、
批量、释放、覆盖断言通过，且result/exit、引擎/daemon DMA关闭、自有MPS停止、
模块refcnt0和保护盘状态检查均通过，才能记为真实GPU压力PASS。
诊断计时不作为正式性能；已有不同尾部/跨页验收仍由原restore测试保留。

本轮35项压力工具和计时工具CPU测试通过：真实分配器LRU观察、在途/保护页、
live预算拒绝、idle预算调整、实际B2/释放/冷热读量及oracle污染拒绝。
这些单测不模拟SSD验收，不能替代后补的真实GPU门禁。
