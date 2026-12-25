# 语义与共同访问预取实验

在 SGLang、GranuleKV 的相同实验分支 `xhk/GranuleKV-sglang-semantic-prefetch` 运行。先阅读两仓交接文档和设备边界。默认 Mix、真实 Q 选页、GPU 预测窗口、共享租约、写回和通信协议保持原样。实验只决定 CPU 预取哪些补集页。全补集保留原始备份路径。未命中的实际需求继续按原路径从 SSD 恢复，CPU 仍预留原容量。

## 数据与依赖

从 SGLang 根目录运行，复用项目的 A40 环境、GCC 13、私有 FlashInfer 修复、GranuleKV 用户态构建及批准的设备部署。环境示例见 GRANULEKV_HANDOFF.md。下列 D、P、O、SOURCE 均为绝对路径。P 是已经 READY 且版本匹配的 TP2 LooGLE 数据目录，包含 bundle、prefixes 和 weights。SOURCE 是之前固定的长输入 JSONL，取最长一条，解码后重新用 14B tokenizer 编码，截前 131072 个 token。不使用重复拼接。O 是本次新建的实验输出根目录。

```bash
D="$PWD/test/manual/granulekv"
export PYTHONPATH="$PWD/python:$PWD/../GranuleKV/gids_module:$D:$PYTHONPATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m pytest -q "$D/test_semantic.py"
```

下列实盘命令逐个运行。每次先确认两仓配对、设备授权和空闲，前一轮有 DMA 关闭、MPS 停止回执及 libnvm 引用归零。不要并行启动两套实盘任务。TP2 默认按本机 GPU 2、3 的 UUID 和各自 scratch 范围校验。仅语义 HTTP 可用 --semantic-gpus 0,1 显式选择本机另一对预设 UUID。保留两次空闲检查，同一矩阵不可换卡。原生只读采 Q 另用两张已授权且空闲的卡，设置 CUDA_VISIBLE_DEVICES 为对应 UUID，用仓库内 scripts/dependencies/flashinfer-4401/runtime.py 的 configure 配好私有依赖。不要在脚本间继承实验开关。

## 1. 真值与索引

```bash
python "$D/loogle_run.py" serve "$P" "$O/trace" --semantic trace
python "$D/semantic_native.py" "$P" "$O/q"
python "$D/semantic_index.py" "$P" "$O/trace" "$O/q" "$O/index"
```

12 篇 × 8 问，每问输出 32 token。按文档分组，每组 4 篇。采集使用全补集 Mix，记录每层 TP 本地掩码、真实 Q 选页并集、分层来源及已生成的 K。校验后的 KV 只提取页 K 均值。索引按文档和层保存页到簇的 labels、中心、reverse 与 bounds 逆表、历史 Q 排名与文本偏移。页编号相对于该文档的不可变前缀。持久 SSD 目录不变。

## 2. 严格按请求完成顺序回放

```bash
python "$D/semantic_replay.py" "$O/trace" "$O/index" "$O/replay"
```

检查本地掩码并集、真实选页和来源计数。固定首尾和首轮 GPU 预测集合不参与 CPU 竞争。输出按 A/B/C、首问/后续问题和 10/25/50% 预算分组。B 组的后续问题用于筛选，C 组留出。Oracle 与错配问题只做离线对照。上一生成步的 K 相似度另计，不参与首轮排序。

每个已完成请求的每层选页序列作为共同访问样本，合并连续重复的全层掩码。边至少两次共现，忽略恒出现页，按 Jaccard 取前 4、8、16 个邻居。频率、无邻边融合、带邻边融合和完整覆盖历史补读组分别比较。after-*.npz 是处理完该文档全部问题后的诊断快照，只给分析看。线上从空历史开始，绝不读这些快照。

回放假设固定初始 GPU 页，首次触达后保留，按缺页非空的层步数估计补读批次。未模拟抢占、滚动预测、并发排队及真实 GPU 淘汰。估价来自历史 result() 等待拟合，不可作实测。

## 3. 独立长输入压力

```bash
python "$D/semantic_native.py" "$SOURCE" "$O/native128"
python "$D/semantic_pressure_index.py" "$O/native128" "$O/index128"
python "$D/semantic_pressure.py" "$O/index128" "$O/pressure" --arm assoc25
```

一次建盘与校验后，每轮清 CPU 和 GPU 的 KV 驻留。128K 无独立问题文本和历史问答，使用前缀内 [N−32, N−16) 的 16 个 Q 与更早的页摘要获得共同选择代理。它和 HTTP 的历史学习分别报告。两 rank 共读同一份全局逻辑顺序，每张卡独立执行。B2 为两条相同输入，时间从 Engine 提交到排空，首 token 取最晚值。可用 --stop probe 或 --stop short 截短。完整实验含 64、256、512 和单独的 Auto 对照。

## 4. LooGLE HTTP 与单卡复核

```bash
python "$D/loogle_run.py" serve "$P" "$O/http" --semantic http --semantic-index "$O/index" --history history50 --semantic-gpus 0,1
python "$D/semantic_summary.py" "$O/http"
python "$D/semantic_summary.py" "$O/pressure"
python ../GranuleKV/tests/manual/semantic_io.py "$O/pressure"
python scripts/bench_granulekv_mix.py --stage confidence --gpu "$GKV_GPU" --batches 1 --overlap --io-mode 32 --trials 1024-full 1024-solid 1024-confidence25 1024-semantic25 --tokens 1024 --output 4 --validate --run "$O/tp1"
```

HTTP 每组每文档 2 问，按 seed 42 固定发流顺序和相对到达时间。用原生流式 /generate，在 A 组全补集饱和标定的 50%、90% 发流，组间清理，组内共享。不等前一问完成。Rank 0 用当前问题和已完成请求算出逻辑排名，经原生 TP 的 CPU 通信组分发。每个 rank 只使用自己的物理页、占用和完成事件。统计区分重复文档与真正有历史的请求。入口 --history history50 会额外保留 history25 同预算对照。

单卡 7B FP16 短测使用同一逻辑计划和前缀共同选择代理。它启用逐层正确性检查，不是性能测试。未将 TP2 多文档 HTTP 的策略接入单卡产品默认值。完整路径和常见报错见两仓的交接文档。


在 HTTP 命令中另指定新 run 目录并追加 `--serial-check QUESTION_ID`，用冻结轨迹中一篇文档的两个问题依次运行全补集和共访，核对逐层选页摘要、生成 ID 和已完成历史数量。此诊断不计入吞吐。正式打流由 `semantic_summary.py` 按相同速率、组和请求 ID 匹配全补集，比较首个 token 和完整序列。不要把标定阶段或首次遇到该题的输出作为不同速率的统一参考。
