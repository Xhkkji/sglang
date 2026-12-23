# 按需补读与跨步 CPU 预热

同名实验分支配套 [首轮采集](SEMANTIC.md)。沿用双卡分区、权重与文档指纹、原生 TP 通信和 HTTP 发生器。只有下面的实验入口可启用。原 Mix、产品开关、SSD 布局、GPU 首轮预测和真实 Q 选页不变。CPU 预留槽位容量也不变。

## 离线

在 SGLang 根目录按首轮指南配置环境。T 为 test/manual/granulekv 的绝对路径，P 为 LooGLE 数据目录，O 为首轮目录，N 为独立新目录。下面假设已有的轨迹目录名为 trace1，H 为双卡 32 KiB 的历史 probe 目录。

```bash
python ../GranuleKV/tests/manual/semantic_demand_cost.py "$H" > "$N/cost.json"
python "$T/semantic_demand_state.py" "$O/trace1" "$P" "$N/state.json"
python "$T/semantic_demand_replay.py" "$P" "$O/trace1" "$O/index" "$N/cost.json" "$N/replay"
python "$T/semantic_warmup_replay.py" "$O/trace1" "$O/index" "$N/cost.json" "$N/replay" "$N/shared.json"
```

- state 按真实组内顺序回放，共享页由父前缀与页 token 共同标识。逐层核对两卡记录的来源和首轮 IO，给私有尾部留槽。旧采集的滚动预取候选为零。回放不还原设备队列，未记录的滚动重打分不能猜测。
- replay 做单问清缓存的对照。P0 历史 Q、P1 频率、P2 联合评分加频率、P3 八邻居、P4 整组覆盖、P5 加入分档等待代价、P6 允许四层间调剂。各层预算按补集页数向下取整。采用同一模型时每页等字节。P4–P6 只用此前正常完成的问题，按首次需求构建代表组，合并 Jaccard 至少 0.8 的近邻。默认每层 32 组，B 组另测 16 和 64。H2D 未单独标定时扣减项为零。
- B 后续问题选定固定 32 组下的策略，再评估 C。先知只在离线对互不相交的首次需求集合计算。按小组优先可精确最大化整批消除数。分档等待的可行解与分数松弛分别给出下界和上界，小样本用动态规划精确核对。该上界不适用于跨问题发生淘汰的在线缓存。
- shared 按同文档连续八问保留驻留。每层都先验证真实全补集来源计数，若无法复原就拒绝推算。动态回放冻结原轨迹时间，假设后台批次按档位中位等待完成，未模拟队列竞争、重排或吞吐变化。它只衡量敏感性。不要把模拟的补读下降作为实测加速。
- 每份输入、代码版本或协议变更后使用新的输出目录。索引与离线标签均不写入 SSD 池。在线只读已核验的先验、成本和冻结的策略编号。

## 实盘

先执行交接手册的设备、授权、前缀保护和空闲检查。一次只运行一个门禁，检查结果、DMA、私有 MPS 与 libnvm 引用归零再开始下一次。禁止运行期间更换卡或覆盖已有输出目录。

```bash
opts=(--demand-replay "$N/replay" --demand-cost "$N/cost.json" --warm-batch 128 --warm-period 4)
python "$T/semantic_pressure.py" "$O/index128" "$N/pressure" --arm demand "${opts[@]}"
python "$T/loogle_run.py" serve "$P" "$N/http" --semantic http --semantic-gpus 0,1 --semantic-index "$O/index" --workload standard --dynamic D4 "${opts[@]}"
python "$T/semantic_summary.py" "$N/http"
python ../GranuleKV/tests/manual/semantic_io.py "$N/http"
python ../GranuleKV/tests/manual/semantic_demand_cost.py "$N/http"
```

D0 对应 full 全补集，D1 固定历史 Q 25%，D2 固定入围策略 25%，D3、D4、D5 分别从 10% 向 25%、从 10% 向 50%、从 25% 向 100% 预热。比例是前缀预算上限。实际页数受驻留、重叠、可用时间和批次限制。128K 使用前缀内历史 Q 作为代理，不能解释为跨问题学习。

Rank 0 在 HTTP 恢复时广播逻辑顺序与配额。两个 rank 按相同的选页并集和已确认步数调整层顺序，各自检查本地票据和地址。每 rank 同时最多一批纯 CPU 后台读，候选批次 32、128 或 512 页，反馈周期 1、4 或 8 步。只在输出确认后启动。窗口未排空时让行，无法抢占已经下发的 IO。真实需求可以等待同一后台票据，关闭任一共享请求前排空。超时和代次不符保留票据并报错。不得通过释放租约来绕过异常。

128K 默认使用 2、3 号卡。仅本轮 --arm demand 允许用 --semantic-gpus 0,1 选择与 HTTP 相同的固定设备对，保留 UUID 空闲复查、独占锁、物理区间和回收门禁。128K 入口可用 --stop probe 或 --stop short。全矩阵先核对 B1、B2 输出及选页，再比较各 64 token，入围组 B2 输出 256。动态组比最佳基线慢超过 5% 时跳过 512，否则交替三轮，再单测 Auto。HTTP 固定 32 KiB、seed 42、每问 32 token、最多两个并发，按全补集标定的 50% 和 90% 发流。standard 为每组四篇各两问，low 为各一问，high 为 C 组每篇八问。history 和 cached 均先在 C 组每篇训练四问再测另四个留出问题，前者清数据保留历史，后者同时保留数据。每个 workload 使用独立的 run 目录。用 --reference-matrix "$N/http/matrix.json" 固定复用已闭环 standard 组的标定速率。

## 串行诊断与结果核对

保留上面的 opts，去掉 --workload。Q 为同组冻结轨迹内的一个或多个问题 ID，以逗号分隔。每个命中的文档按原顺序取两问。

```bash
python "$T/loogle_run.py" serve "$P" "$N/serial" --semantic http --semantic-gpus 0,1 --semantic-index "$O/index" --serial-check "$Q" --dynamic D4 "${opts[@]}"
```

- 比较 full、D2 和指定动态路线。serial.json 检查输出和选页，numeric.json 比较第 0、24、47 层实际选中 KV 的摘要与每步 top-5。含 overlap 的前瞻 logits，KV 只统计有效步。
- sources-*.jsonl 逐层记录首轮预测、进入本层时的在途页和执行时的 GPU、CPU、SSD 来源。pending 和 prediction 可能与实际来源重叠。source-summary.json 按 rank 将有效步 SSD 页数及非空层步数与实际客户端补读对账。多算步另列。诊断会同步设备，不能作为性能数据，也不能替代并发数值检查。
- HTTP 汇总中 demand_batches 沿用 rank 0 的首轮与生成合计。分别比较 extend_batches、decode_batches 和对应等待时，每组取两卡各自累计值中较大者再跨组求和。decode_small_ns 只统计一次至多 4 页的需求补读。cpu_bytes 是两卡合计。等待是客户端 Future.result 的阻塞时间，不能直接加到端到端时延上。
