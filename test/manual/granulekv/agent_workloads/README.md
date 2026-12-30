# 多轮工作负载离线准备（2026-12-30）

面向 Qwen2.5-14B-Instruct-1M BF16 TP2。只用本地 tokenizer 和记录的消息，工具输出作为文本处理。离线工具不会启动引擎、申请 GPU、访问 NVMe 裸盘或执行语料中的代码。其他模型须先复核模板和 KV 几何。

## 直接使用 g202 共享数据

在 SGLang 实验分支根目录使用本人的工作区和已有的 Python 环境。合作者用自己的账号运行，输入目录只读。已有数据不必重新分词。

```bash
export GKV_DATASETS=/home/xhk/llm-inference/datasets
export GKV_MODEL_14B=/data/xhk/models/Qwen2.5-14B-Instruct-1M
export PYTHONPATH="$PWD/python"
export CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false
T="$PWD/test/manual/granulekv/agent_workloads"
D="$(mktemp -d "$HOME/agent-analysis.XXXXXXXX")"
python "$T/capacity.py" --datasets "$GKV_DATASETS" --model "$GKV_MODEL_14B" --output "$D/capacity.json"
python -m pytest --noconftest -q "$T/test_agent_workloads.py"
```

读取数据根目录的 README.md 和 manifest.json 核对来源。容量输出中的 schedule 是 [子集会话序号, 调用序号]，序号从零开始。width 为交错的会话数，每组轮询一次处理一个调用，组内会话结束后再进入下一组。它与模型实际 batch 大小、线上请求速率是不同的参数。

## 重新生成子集

只在独立的新输出目录中重建。要求本地 PyArrow、NumPy、Transformers、SGLang 和原版 Qwen2.5 tokenizer。原始数据相对 GKV_DATASETS 存放在 swe-smith/raw/tool-*.parquet、tau-bench/raw/gpt-4o-{airline,retail}.json 与 sharegpt/raw/ShareGPT_V3_unfiltered_cleaned_split.json。只在 raw 中放入清单中的文件。

```bash
python "$T/prepare.py" --datasets "$GKV_DATASETS" --model "$GKV_MODEL_14B" --workers 4 --output "$D/index"
python "$T/build_sets.py" --datasets "$GKV_DATASETS" --index "$D/index" --model "$GKV_MODEL_14B" --output "$D/views"
python "$T/capacity.py" --datasets "$D/views" --model "$GKV_MODEL_14B" --output "$D/rebuilt.json"
```

- prepare.py 按原始任务划分筛选和验证集，保留 Parquet 行组或 JSON 记录位置。ShareGPT 的 row 是经过固定排序和筛选后的行号。遇到无法表示的消息时计入 excluded.json。W3 的文本型工具返回仍按原始 user 角色渲染，单独标识 observation。
- build_sets.py 选取前 4～8 次连续调用，按任务去重。入选样本逐次调用聊天模板，复核提示长度、前一轮实际序列的公共 token、输出长度。输出 token 来自记录回答正文，不含停止符。数据集没有完整的在线模型入参，未补造工具定义。实际生成或模板不同须重新核对前缀。
- frozen.jsonl 保存消息和每次调用边界。回放第 i 次调用时只用 messages[:calls[i].assistant_index]，不读未来回答。agentic.json 提供原生 AgenticTraceDataset 的增量格式。原生多轮客户端会追加本次生成的回答，并简化 role/content 以外的字段，不能据此声称还原了原始工具执行或验证了真实 SSD 恢复。
- capacity.py 统计 16-token 完整逻辑页及生成增量，用父页与 token 序列联合去重。复用距离按两次访问间不同页的字节数计算。假设按顺序完整扫描历史、GPU 与 CPU 互斥存放、统一 LRU，扣除每 rank 的 192 个私有 CPU 槽。不含逐层稀疏选页、重复副本、DCA 块身份、异步完成及尾页峰值。输出是容量敏感性估计。Mooncake 两条独立的生产轨迹仅用于时间和前缀局部性校准，缺少该目录时跳过校准。

受限 HTTP 入口只支持已审核的 LooGLE 池，不能将这些 JSON 替换为 LooGLE 清单。真实 SSD 数据由设备负责人按两仓交接手册核验。已有实盘可通过 GranuleKV 的 tests/manual/revisit_io.py 在关闭后核对逐出和补读。

## 解读容量输出

- subsets 中每组独立从空缓存开始。sensitivity 下的 pressure+small4、6、8 分别把 4 个较长会话与 small 前 4、6、8 个会话交错。long-first4 单独考察验证集的第一个四会话窗口，均使用清单顺序。每组重新按 token 和整条父前缀去重。
- unique_gib 为本组整个过程出现过的完整页总量。预算键如 6/4 表示每 rank GPU 6 GiB 和 CPU 4 GiB。miss_fraction 的分母为重复读取次数，不含首次读取，reloaded_gib 为模拟重复读取超出两级缓存的累计流量。不能由它推出实盘流量或 SSD 分区需求。
- 6/16、16/32 和 20/64 供跨容量推算。现有双卡受限 HTTP 入口仅允许 6/4、6/8 与 32 KiB 合并。使用 GranuleKV 的复查工具时，CPU 逐出且 GPU 仍有副本的次数、GPU 逐出后已有 CPU 就绪页的次数、两种逐出标记均出现后的缺页次数分别查看。后者只记录事件标记，不提供逐出先后或会话边界。

## 2026-12-30 · 独立 TP2 Agent 回放

`T` 指向本目录。先运行离线选样。按任务固定抽取两档各 64 个自然窗口。每段含历史快照与随后三次真实调用，窗口之间不做长度填充。64K 仅供容量估算。

```bash
python "$T/scale.py" --datasets "$GKV_DATASETS" --model "$GKV_MODEL_14B" --output "$D/sizing"
```

以下步骤仅供已获 g202 实盘授权的操作者使用。必须先核对两仓分支、SSD49 绑定和独占状态、可写临时区、原前缀注册、空闲 GPU UUID、原生库及 MPS。按交接文档准备环境，输出放在权限受限的独立新目录，含输入 token，禁止提交。运行会覆盖 TP2 临时区，不能与其他 SSD49 作业并行。

```bash
python "$T/../agent_run.py" --input "$GKV_DATASETS/swe-smith/subsets/smoke/frozen.jsonl" \
  --run "$D/replay" --budget 16/32 --pair 2,3 --route LRU --sessions 2 --calls 2 --output 4 --cancel
python "$SGLANG_GRANULEKV_ROOT/tests/manual/agent_audit.py" "$D/replay"
```

- 独立入口固定 BF16、page16、32 KiB 合并、原生 overlap、单会话在途上限 1，按轮交错串行。每 rank 的 GPU/CPU 预算以 GiB 指定。LRU 只按需备份，mix 向 CPU 预取 GPU 预测集的补集。无 Strata。所选输入和输出合计不得超过 32768，首轮必须装入原生池。预检按每会话最大历史及 192 个尾页与较小的临时区核对。
- 原生 Prefill 首次创建 SSD 快照，清空两级缓存并逐字节复查，再以本地流式 /generate 重放。下一轮采用录制的消息，历史只复用与实际执行一致的完整页。保护上一段完整输入，允许生成部分分叉。长增量分成最多 1024 token 的独立请求，中间采样丢弃。每段都做空闲校验。时间包含额外请求、摘要复制和校验成本，不能用作线上 Agent 性能。
- 版本在本次进程中有效。取消不推进版本，两个 rank 确认已完成后发布。最后再次清空 GPU 和 CPU，回读各会话最终版本新增页并检查原始 KV 字节。结束核对两端 DMA、控制器、MPS、引用计数与设备绑定。遇到关闭不明时保留现场，勿重启或强杀。未接入正式服务和跨进程历史目录。

长输入使用 `--input "$D/sizing/32K.jsonl"`。功能组选择 `--budget 20/64 --sessions 2 --calls 3 --output 4 --route mix`。缩比压力组选择 `--budget 6/4 --sessions 7 --calls 2 --output 8 --route mix`。这两组均不传 `--cancel`。每次换用新运行目录，可通过 `--port` 指定空闲的本地 HTTP 端口。FlashInfer 仅在 Agent 子进程使用 512 MiB 工作区，计入准入预留，通用路径仍为 128 MiB。

核验输出的 `traffic` 对未取消的回放按轮汇总读量，排除建池与校验。按会话扣除每个进入可读历史的页至多一次首次装入，得到全程重复流量下界。取消会引入额外访问，故取消样本不提供此项。层级缺页组按真实选页后需 SSD 的层与执行步计，包含 overlap 超前步，不等于物理命令或主机等待次数。

### 2026-12-30 · SSD49 分段临时池

g202 上获授权的双卡 Agent 回放可给 `agent_run.py` 增加 `--ssd-pool ssd49-489`。
默认 `legacy` 继续使用原临时区。两个池二选一，不能拼接、自动降级、并行运行或用新池建 LooGLE 库。
新池每 rank 163 段，每段 1.5 GiB，合计每 rank 244.5 GiB（166,912 个 16-token 完整页）。
这只增加 SSD 容量，输入长度、DCA、CPU、GPU 和并发门限保持原值。

先重编当前 GranuleKV 的 granulekv_native。设备所有者维护的本地清单在两仓外，
文件名为 `granulekv-ssd49-489.json`。缺失或摘要不符时停止，禁止根据全零扫描重新推导。
部署版本 2 的 offset 为逻辑地址，不能传给裸盘工具。核对 deployment.json、两端
rank-*-closed.json 的 map_sha256 以及 agent-check.json 中的两份 scratch，再运行上述审计。
新池已包含实测 KV，分段边界检查会覆盖每段首尾，不是日常启动步骤。

### 2026-12-31 · W3 跨轮访问与 CPU 准入

仅适用于上述独立双卡实验。保留设备门禁、工作区和回放参数，每次使用新的独立运行目录。两仓核对版本后，先做 CPU 检查。

```bash
python -m pytest --noconftest -q "$T/../test_agent_policy.py"
python -m pytest --noconftest -q "$SGLANG_GRANULEKV_ROOT/tests/manual/test_agent_access_audit.py"
```

- 采集时在原 Agent 命令中使用 `--route mix --trace-access`。按两卡分别记录初始驻留、在途、候选与提交、实际选页、来源和逐出。有效步以每段确认的输出长度为界。中间段保留一次真实 Extend，丢弃其采样。超前步只进入物理流量和缓存状态。取消不发布预测历史。
- 仅在本次进程内使用原生 Prefill 的末尾完整历史查询页，和两个 rank 的 K 摘要做倒数排名投票。建池后只保留排序。新增页按最近性补齐。每轮最终段提交后才能使用该轮的选页频率和最近访问。当前版本只对 CPU 补集排名，保留原 GPU 预测和真实 Q 纠错，不启用滚动 SSD 预取。
- 依次运行下列只读命令。RUN 指向已通过 DMA、MPS 和数据完整性检查的回放目录。离线工具使用 rank 0 的实测 GPU 需求，逐层维护独立 CPU LRU，检查 B0 回放误差。B1 假设备份可立即进行，每层步最多 128 页。滚动 H2D 非零或 B0 有偏差时需复核模型假设。snapshot 比较相同初始驻留下各组首次访问，dynamic 允许不同 CPU 内容影响下一轮。两者都不能直接预测等待时间。

```bash
python "$SGLANG_GRANULEKV_ROOT/tests/manual/agent_access_audit.py" "$RUN"
python "$T/../agent_replay.py" "$RUN"
```

正式计时关闭详细采集，所有路线用 `--measure-access`。B0、B1 沿用 `--route mix` 和 `--route LRU`。其余路线使用 `--route historical|previous|fusion` 三者之一，配 `--cpu-ratio 0.25` 或 `0.5`。previous 先按上一轮频次与最近访问选择，再按语义补齐。fusion 对两份归一化排名等权求和。首轮均使用相同历史 Q 排名。每层按原补集计预算，跳过已驻留和在途页，未能补足时单列缺口。

使用 `agent_access_audit.py "$RUN" --against "$REFERENCE"` 逐一比对版本、输入、配置、输出和有效步选页。任一 rank 实际 SSD→CPU 预取量相差超过 2% 时不作等量结论。跨段 TTFT 为前置段 HTTP 时长之和加最终段 TTFT，Decode 为最终段首 token 之后的时间，不含控制 RPC、建池与最终核验。等待为主机在传输完成接口内的耗时，含状态发布。混合等待不能全归因于 SSD。两卡并行，不累加为请求时长。轨迹、排序、输出和原始数据只存于私有实验目录。

### 2026-12-31 · W3 语义轨迹

用现有获准的 32K W3 双卡命令，固定 24 个会话、两轮、输出 4、16/32 和
`--ssd-pool ssd49-489 --route mix --trace-access --trace-semantic`。
仅在独立诊断进程启用，不能同时指定取消或正式计时。新增两卡分头 Top-64
页号和相关性上界、单调时钟采样、建池时按 16 token 和本地 KV 头求均值的 K
特征。它们与已有输入、排序、逐页记录同等敏感，只保留在私有实验目录。

正常关闭后，先用 GranuleKV 的审计工具检查 DMA、MPS、逐出、读量、输入输出
以及两卡各头 Top-32 并集与正式选择的一致性。REFERENCE 为同输入已验收的原
`--trace-access` 全补集诊断目录。这里的跨版本检查只用于数值一致性。

```bash
python "$SGLANG_GRANULEKV_ROOT/tests/manual/agent_signal_audit.py" "$RUN" --against "$REFERENCE"
```

核验后用 `python "$T/../agent_screen.py" "$RUN"` 回放本组固定 W3 输入。
保留原始历史 Q 25% 作为 P0。split 单独扣留可用预取额度的 10% 给 Decode，
P1 加入前一段尾部查询投票，P2 加入同层上一 token 各头 33～64 名，
P3 结合边界变化和当前步窗口前一层分数，P4 基于已完成轮次的共同访问组优先补齐。
P3-K 与 P3-text 仅分别评估增加 K 聚类和 BM25 特征的边际贡献。
各层当前真实 Q 只作标签。固定快照以 split 驻留为准，动态回放逐方案更新 CPU LRU，
GPU 需求固定，滚动候选保守排除本段已观察到的 GPU 驻留和访问。候选假设立即完成。

前 16 个会话选方案及两层或四层窗口，后 8 个会话独立验证。比较实际预取字节差在
2% 内的路线，按净减少补读组、补读页、总可变读量依次筛选。两组净减少均为正才实测。
oracle 只估计缺页集合已知时的聚合机会。projected_submissions 计入新增滚动提交，
不含不变的首次预取。以上均为离线估计，不能据此推断硬件延迟。

### 双卡 P4 滚动预取

仅在上述 W3 实验入口使用。沿用 32K 样本、16/32、独立分段临时池、两轮各
4 token，正式对照统一加 `--route historical --cpu-ratio 0.25 --measure-access --time-reads`。
双会话做短回归，24 会话做压力对照。每次新建独立运行目录，按原实盘门禁串行运行。

| 组别 | 追加参数 | 含义 |
|---|---|---|
| R0 | 无 | 原历史 Q 准入 |
| R1 | `--residual serial` | 同一对层的 P4 信号，每层独立提交 |
| R2 | `--residual pair` | 两层聚合预热到 CPU |
| R3 | `--residual deadline` | 两层聚合，依据本 rank 的近期层时间、IO 和 H2D 开销选择目的地 |

最终段每层把可兑现的首轮预算的 10% 留给三个 Decode 步。当前步只从目标窗口
前一层及更早的已观测信号构造候选，第一窗没有本步跨层提示。各 rank 共享两卡
头信息，按本地可用槽位和完成进度独立提交。滚动直达 GPU 仅允许
使用安全空闲槽，保留最坏情况的正式工作集。旧滚动批次忙时放弃本次机会，
当前层没有命中在途页时不等待该组，前向步结束前回收。正式选页及纠错保持原样。

按上文使用 `agent_access_audit.py --against` 对照 R0，分别核对每 rank
CPU 预取、GPU 预取和真实按需读取。supplement_bytes 包含 CPU 补集与直接预取至
GPU 的滚动部分，不含共同的初始 GPU 预测。显式读时钟将主机端处理拆分为构造、
入队至提交及提交至客户端完成。各区间可与计算和其他传输重叠，不能相加为关键路径。
