# 受限 CPU 与 GPU 的 Sparse 恢复实验

仅用于已完成双仓交接、设备隔离和前缀校验的实验环境。沿用 [第二轮准备步骤](SEMANTIC_DEMAND.md) 的 O、N、T、P 与同一模型、索引、成本文件。Qwen2.5-14B-Instruct-1M 使用 TP2，首个 DCA 段内执行。W 指向独立的本地结果目录。保留原生 Attention 选页、16 token 逻辑页、每 rank 独立物理读取、原尾页写回、原 overlap。没有新增产品开关。

## 生命周期

* 建池进程按完整预算做原生 Prefill、写回、排空、清驻留并校验。仅在 scratch 生成一次性的 128K 快照，记录输入、权重、代次、各 rank 的 SSD 槽位、逐层摘要和内容校验值。后续进程核验身份，在受限 Host 池分段重读全部 K、V 并核对每层摘要值。双卡都通过后才向逻辑前缀树发布。换过临时负载后不得假定快照仍然可用。校验失败需重新建池。
* 恢复时只扩大已校验前缀可用的请求长度元数据。物理池按预算向下对齐到完整页。GPU/CPU 预算单位为 GiB/rank，统计不含权重、目录、页摘要、CUDA 工作区和其他主机内存。进程仍映射整块受限 CPU 池，CPU 槽位按需绑定。一个 CPU 页槽跨所有层分配，在不同层可放不同的历史页。TP2 预留 192 个跨层槽给两条请求的私有后缀和输出。CPU 历史页只在存在可靠 SSD 副本时逐出。
* GPU 重用现有工作集、读者和传输票据。J 在两层最老的 32 个候选内分别优先回收另一层还有副本的页。R 在单层 GPU 剩余不超过 64 页时，从重复访问的页中尝试最多 32 页异步 D2H。LRU 从实际缺页中尝试最多 128 页。全池最多一个在途备份组，仅在完成事件确认后发布。队列忙时允许暂缓或放弃可选复制，不能丢弃必要补读。
* ssd 只直读 GPU。D1 用历史排名选 25%，D2 用冻结的需求排名选 25%，D3/D4 首轮 10% 并在 Decode 期间尝试扩到 25%/50%。百分比限制候选和读量，不保证最终驻留。J、R 默认基于 D4，可用 --base D3。full 使用原有完整 CPU 背书，单独跑 6/16。固定 32 KiB 为主，128K 可选 --mode auto。每个目录只运行一次，各硬件命令必须串行，失败后核对 DMA、MPS 和设备独占状态。

## 复现

在 SGLang 仓库执行。每次只用通过原有 UUID 门禁的空闲卡对，可显式指定 --pair 2,3。先做短测，再按同预算基线筛选长测。每个输出长度独立冷起。以 B2 256 token 比较动态方案与同预算最快基线，慢超过 5% 则跳过 512。固定形状出现 token 或选页不一致时停止对应路线。动态差异单列并固定形状复查。

```bash
python "$T/bounded_run.py" build "$O/index128" "$W/build" "$N"
python "$T/bounded_run.py" restore "$O/index128" "$W/ref" "$N" --snapshot "$W/build" --budget 6/16 --routes full --outputs 4 64
python "$T/bounded_run.py" restore "$O/index128" "$W/main" "$N" --snapshot "$W/build" --budget 6/4 --routes ssd LRU D1 D2 D3 D4 J R --outputs 4 64
python "$T/bounded_run.py" restore "$O/index128" "$W/medium" "$N" --snapshot "$W/build" --budget 6/4 --batch 2 --routes ssd D2 D4 J --outputs 256
python "$T/bounded_replay.py" "$O/trace1" "$P" "$W/offline.json"
python "$T/bounded_run.py" http "$O/index" "$W/screen" "$N" --data "$P" --routes ssd D2 D4 J R LRU --traces mixed
python "$T/bounded_run.py" http "$O/index" "$W/traffic" "$N" --data "$P" --routes ssd D4 --traces hot return all
python "$T/bounded_summary.py" "$W/ref" "$W/main" "$W/medium" "$W/screen" "$W/traffic"
python ../GranuleKV/tests/manual/bounded_io.py "$W/main"
```

额外预算可选 6/8、4/4、4/2。HTTP 支持 6/4、6/8。mixed 每篇两问，hot 两篇各八问加八篇各一问，return 先轮询 12 篇再按原顺序回访一次，all 每篇八问。除 return 保留指定顺序，均用 seed 42 洗牌。统一使用种子 42 的指数间隔，0.08042 请求/秒，每问 32 token。每条轨迹及策略之间清空 CPU/GPU，轨迹内不清空。--fixed 检查用 JSON 数组，每项含 questions 和 routes 两个数组，分别为 1 或 2 个冻结问题 ID、要与 ssd 比对的路线名称。此模式直接走 Engine，保持同形状，独立于打流计时。

bounded_summary 比较时将参照目录及路线放在最前。bounded_io 检查已正常关闭的受限实例，全量原始对照用 semantic_io.py。逐层页和应用提交分别统计，混合原因的一次提交只算一次。first_selection 与 previously_selected 根据实际选页历史区分，host/gpu/both 表示缺失前发生过的逐出，不能混为同一个指标。离线回放假定同步按需留存、无滚动预取，用于容量分析。不能替代异步实测。

## 单卡合作复查

限已获批的单卡设备和原有 7B 持久池。复用 prefix-reuse 的导入、模型及完整校验，校验读回分段进行，不会重建或覆盖 256K 前缀。命令中的 262144 是前缀池长度。显式指定 GKV_TP1_BOUNDED=1 时只取前 32768 token，FP16、B1、输出 4，KV 上限约 1 GiB GPU 和 0.5 GiB CPU。依次检查 SSD 直读、部分预取加 LRU 和联合替换。使用按位置排序的固定候选做功能回归，不验证 TP2 语义预取效果。未设置变量则沿用原行为。

```bash
GKV_TP1_BOUNDED=1 python scripts/bench_granulekv_mix.py --stage prefix-reuse --gpu "$GPU_UUID" --run "$W/tp1" --tokens 262144 --output 4 --overlap --batches 1 --io-mode 32
```

确认 result.json 为 PASS，退出码为 0，dma-closed.json 为真且 driver-before.json 与 driver-after.json 一致。受限实验没有更改模型的原生上下文能力和设备授权边界。

## 第四轮实验选项

`--routes E1 E2 E3` 仅在该受限入口启用，默认列表保持不变。三条路线沿用 D4 的首轮 10%、累计上限 50%、每 4 个确认步反馈、至多一批 128 页在途。百分比分母为首轮 GPU 预测补集。固定 128K 用建池时的 Q 作为先验，HTTP 首次访问用语义先验，后续仅从该文档正常完成的请求生成共同访问集合。rank 0 共享排名、每层配额和代表组，各卡独立根据真实就绪状态读自己的 KV。

* E1 在确认步重新计算历史集合中仍需读取的页。未知完成时间的在途页不算命中，不重复提交。整组按支持次数和标定的等待收益除以待取页数排序。用层间耗时的滑动平均与读等待中位数估计时间窗口。该估计只影响预取选择，就绪依然依赖原事件。
* E2 在 E1 上限制单页回填。一般只接受排名前 50%，层内 CPU 槽占用达 90% 时收紧到 25%，满池且候选牺牲页已用过并且没有 GPU 副本时收紧到 12.5%。最后一个反馈周期停止单页回填，最后一步停止整个后台预热。阈值仅是首轮实验参数。
* E3 在 E2 上按文档回访频率、不同文档累计页数与页面使用次数评估保留价值。只重排 CPU LRU 最旧 32 个槽内可安全回收的候选，窗口内无合法候选时沿用原有搜索。共用页面取相关文档的最大保留分，普通 LRU、J、R 和 GPU 逐出不变。

以下命令按本页上方的硬件检查、环境和目录约定执行。F 是独立的新结果目录。示例使用已通过 UUID 检查的 2、3 卡。固定样本先建新临时快照，做完同一快照的对照再切换其他工作负载。切勿重建持久 LooGLE 池。

```bash
python "$T/residual_replay.py" "$O/trace1" "$O/index" "$N" "$F/replay.json"
python "$T/bounded_run.py" build "$O/index128" "$F/build" "$N" --pair 2,3
python "$T/bounded_run.py" restore "$O/index128" "$F/short" "$N" --pair 2,3 --snapshot "$F/build" --batch 2 --outputs 4 64 --routes ssd LRU D2 D4 E1 E2 E3
python "$T/bounded_run.py" http "$O/index" "$F/stream" "$N" --pair 2,3 --data "$P" --routes ssd D4 E1 E2 E3 --traces mixed hot return --rate 0.08042
python "$T/residual_pairs.py" "$F/stream"
python ../GranuleKV/tests/manual/bounded_io.py "$F/stream"
```

离线排名消融假设每问清驻留、没有排队或逐出。固定首轮 10%，每四步增加额度，第 28 步达到 25%，各策略均跳过已使用页面，强制核对相同读量。Oracle 在离线使用所有首次访问，允许提前支配整个预算。它是宽松上界，不可当作实测。

HTTP 可选 `--rate 0.025`。服务延迟用每问端到端减该问排队时间，仍含 HTTP 与客户端开销。每轮开始前清缓存，保留同一轮内的所有回访。配对工具按请求、步、层逐一比较非空 SSD 补读位图，分别报告消除、新增、仍保留的次数，剔除 overlap 丢弃步。总 IO 账目单列丢弃步。物理命令数、应用提交次数与 CPU 预取量分开看。两张卡等待时间不可相加。动态输出不一致的对照仅用于排查。

### 数值诊断

对 HTTP 指定 `--traces all --diagnose 12 --routes ssd D4`，可将 12 改为 8、24、96。先采集原始到达时间下的批次和输出。下一轮另建结果目录，在相同诊断命令中加 `--match-batches "$F/diag/numeric-all-ssd-0.jsonl"`。请求提前入队，按参考首次参与的 Forward 序号交给原生准入。调度器仍掌握真实容量和所有权。必须用 `residual_numeric.py 参考文件 本轮文件` 在每个 rank 检查实际批次是否相同，再比较逐层选页、0/24/47 层逻辑 KV 和 Attention 摘要、Top-5。两次 SSD 对照用于检查同策略波动。记录开销和到达方式都会影响时延，诊断结果不能进入性能表。旧记录只能用 `residual_history.py` 复查两张卡输出、请求重叠和回访距离，无法恢复未记录的逐步批次。

也可直接使用 `--traces mixed --diagnose 24` 对同一混合轨迹复查，hot、return 同样支持。参考文件名中的 all 相应换成轨迹名。诊断回放如遇请求晚到或调度不同，实际批次仍可能偏离参考。比较器会按问题列出首个批次、选页、抽样 KV 或 Attention、Top-5 与 Top-1 的差异位置。只有 matched_batches 为真才能将整组视为同批次对照。重复性能样本必须使用不同的结果目录；逐对输出差异和各自与 SSD 的差异分开检查。

## 第五轮等量实验

以下入口只用于 TP2 受限实验。使用现有 O、N、T、P 路径和新的独立结果目录 V。先在主机完成规定的硬件检查，确保没有其他门禁或外部任务占用卡对。固定 32 KiB、6/4 GiB、原生 overlap、每四个确认步调额、每批最多 128 页。未显式指定路线时保留原默认值。

- E0 沿用 E1 初始 P4 排名和提交节奏，仅关闭后台整组选择。E3fast 缓存同一文档访问代次内的逐出权重，最多复用当前同步提交内试选过的一次合法候选，不改变 E3 的窗口与打分。--profile-cache 仅作诊断，计时包含嵌套项，禁止进入性能比较。
- F0、F1、F2 共用首轮单页语义与历史频率排名、10% 初始额度、文档共享上限、每层 16 页及每批 8 层的轮转逻辑。首问从 10% 分期增加到 25%。同一文档已有正常结束的问题时才允许继续至 50%。已绑定但跳过读取的首轮额度不会再次分配。F0 后台只按单页排名，F1 以历史整组大小评分，F2 以本地实际剩余缺页数评分。两者均按支持度和标定等待收益取舍，当期无法完整提交的候选在后续周期重新评估。初始预测和前台实际选页不变。
- short8 取最长四篇的第 1 问，再按相同顺序发第 2 问。wide16 先取按长度降序的十二篇各第 1 问，再发最长四篇第 2 问。两者都保留种子 42 对应的指数间隔和每问 32 token。正式入口不带 --diagnose，逐步数值检查可用 --traces short8 --diagnose 8。
- 预留额度、提案和就绪页分别记账。timely_groups 表示在下一次该请求同层检查前，整组已经有就绪副本。timely_used_groups 还要求该次实际需求包含至少一个本次补齐页。两者均不代表已经消除一次真实 SSD 补读。按请求、层和步核对非空补读位图，物理字节另用独立工具检查。

### 离线与计时

```bash
python "$T/equal_replay.py" "$O/trace1" "$O/index" "$N" "$P" "$V/replay.json"
python "$T/equal_eager.py" "$O/trace1" "$O/index" "$N" "$V/eager.json"
python "$T/cpu_revisit.py"
python "$T/bounded_run.py" http "$O/index" "$V/screen" "$N" --data "$P" --pair 0,1 --routes ssd D4 E1 F0 F1 F2 --traces short8
python "$T/equal_audit.py" "$V/screen"
python "$T/residual_pairs.py" "$V/screen"
python ../GranuleKV/tests/manual/bounded_io.py "$V/screen"
```

equal_replay 的 25% 和 50% 使用相同逐问逐层可实现的额度，已命中页面不重复填充。shared 部分按文档轮询，模拟有限容量和 LRU。eager 为首次反馈直接释放上限的单页对照。equal_eager 单独对比原 E1 和 E0 的初始 P4，使用同步完成与固定逻辑提交机会。两种离线回放都不提供硬件时间。CPU 微测仅检查同一序列的逐出选择成本，不包含推理或传输。

equal_audit 对两卡分别核对每问 CPU 读量、批次数、反馈周期、策略摘要及真实补读位图。exact_schedule 为假时，即使总字节相同也不能宣称等量等节奏收益。还需独立检查两卡输出和设备竞争。完成 8 问筛选后再在空闲卡对上进行长上下文简测。示例使用 F2，其他候选只替换路线名。

```bash
python "$T/bounded_run.py" build "$O/index128" "$V/build" "$N" --pair 0,1
python "$T/bounded_run.py" restore "$O/index128" "$V/long" "$N" --snapshot "$V/build" --pair 0,1 --batch 2 --outputs 4 64 --routes ssd D4 F2
python "$T/bounded_summary.py" "$V/long"
python ../GranuleKV/tests/manual/bounded_io.py "$V/long"
```

128K 同前缀 B2 使用建池代理先验，两个并发请求共享首次预算，不能解锁依赖已完成问题的回访额度。单独报告这组结果。可选 wide16 仅在剩余实盘时间足够时运行。它会使用临时写区，执行后不得假定上一次 128K 快照依然有效。
