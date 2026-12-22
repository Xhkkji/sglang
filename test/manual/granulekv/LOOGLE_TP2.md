# g202 双卡 LooGLE 持久池

开发使用两仓同名的 `xhk/GranuleKV-sglang-cache-linker`。合作复现使用 SGLang `xhk/sglang-main` 与 GranuleKV `main`，见[共享指南](../../../GRANULEKV_QUICKSTART.md)。
rank 0 普通写回从槽 9558 开始，不再从原租约起点写入。
单卡 7B/256K 与 [7B/LooGLE](TP1_REPRODUCTION.md) 都须保护。只在 GPU2 和 GPU3 空闲且原生扩展版本匹配时启动。
双卡私有 MPS、独占锁、49 盘身份校验、关闭回执沿用现有 daemon gate。
始终保留旧 7B/256K 目录和原单卡配置。不得在旧版 TP2 上运行写入测试。

## 一次性准备

源文件为本机 datasets/loogle-strata-4b50b4cb 下的 shortdep_qa.jsonl 和 longdep_qa.jsonl。
在 14B 的 chat template 下先对完整问题分词，再提取文档公共前缀，按 16 token 向下取整并留出末 token。
loogle_documents.json 以文档 SHA256 固定 12 篇文档和顺序，每四篇一组。每组固定 8、16、32 请求三种轨迹。
模型为本机 Qwen2.5-14B-Instruct-1M，BF16，TP2，DCA，chunk1024，page16，禁用 CUDA Graph，开启 overlap。
构建使用 mem_fraction_static=0.90，不设置 max_total_tokens，逐文档只做原生 Prefill。构建用的 1 token 不计入性能。

使用 xhk 的 sglang-strata-a40 环境，从 sglang 根目录运行。需要本机已经构建的 GranuleKV 扩展。
现有数据目录可直接复用。下面展示首次准备的命令，仅在没有持久池且已获准构建时执行。

```bash
t=test/manual/granulekv
root="$(realpath ..)"
export PYTHONPATH="$root/GranuleKV/gids_module:$root/sglang/python"
export SGLANG_GRANULEKV_ROOT="$root/GranuleKV"
export LD_LIBRARY_PATH="$root/GranuleKV/bam/build/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2
e="$root/experiments/gkv_loogle_tp2_20261214"
python "$t/loogle_data.py" "$root/datasets/loogle-strata-4b50b4cb" "$e/data"
python "$t/loogle_run.py" build "$e/data" "$e/build"
```

每 rank 的保留槽位为 [21845,38229)。槽位相对于各自的 SSD 租约，大小 1.5 MiB。
正常运行时分配器排除保留区，连接器和 owner 检查写范围。构建时仅允许写入保留区。
元数据位于 SGLang 的 storage/granulekv/local-prefixes/qwen25-14b-tp2-loogle-v1 目录。
同一目录存在时拒绝新建，包括不完整的 BUILDING。禁止删除目录绕过检查。
两个 rank 均通过逐层完整回读、独立清单及 DMA 关闭检查后才发布 READY。
数据按模型和配置绑定，权重、token、分片、槽位映射、摘要、目录或校验失败均拒绝服务。

## 只验证导入

每次使用新的绝对输出目录。verify 在一个新进程中导入目录，冷清、全量回读、切换三组后退出。
正式服务也会执行相同的导入和回读，无需先另跑 verify。启动、导入、校验、预热不计入 HTTP 请求延迟。

```bash
python "$t/loogle_run.py" verify "$e/data" "$e/verify-$(date +%s)"
```

退出时检查 result.json 的 PASS、两 rank 和 owner 的 dma_closed、mps_stopped 和 libnvm 引用计数。
未确认 DMA 关闭时保留进程和资源，不强杀、不切换驱动。

## 从已有持久池打流

本机已有 READY 和固定数据目录，只运行 serve。以下命令在 sglang 根目录、xhk 的 sglang-strata-a40 环境运行。启动器按 GPU UUID 核对空闲状态，再启动独立 MPS 与双卡 IO。

```bash
t=test/manual/granulekv
root="$(realpath ..)"
e="$root/experiments/gkv_loogle_tp2_20261214"
export SGLANG_GRANULEKV_ROOT="$root/GranuleKV"
export PYTHONPATH="$root/GranuleKV/gids_module:$root/sglang/python"
export LD_LIBRARY_PATH="$root/GranuleKV/bam/build/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2
run="$e/serve-$(date +%s)"
python "$t/loogle_run.py" serve "$e/data" "$run" &&
    python "$t/loogle_summary.py" "$run" > "$run/summary.json"
```

启动时读取权重指纹，重新导入两份清单并完整回读 SSD。每卡 GPU 限制 65,536 个 token 槽位，CPU 预算 16 GiB，双卡共享一个调度队列，同时至多运行 2 个请求。CPU 保存的选块摘要另计。服务只监听本机 31871，使用 SGLang 的 ASGI 应用、原生 /generate 流式输出和 benchmark.serving.benchmark。控制请求使用 Engine RPC。所有阶段完成后会自动关闭。

1. 使用同一问题两次冷读，比较选块摘要和输出 token。再检查末 token 变更和流式取消。诊断均排除在计时之外。
2. 三组各 4 篇文档，每组 8 个问题，按 250 ms 间隔错峰进入。再以 A 组 8 个同时到达标定吞吐。
3. 低、高目标到达率分别取标定吞吐的 50% 与 90%。采用 seed 42 的指数到达间隔和固定顺序。每组按统一规模回放 32、16 或 8 个请求，按标定估计约 1450 秒预算选取，至少每篇 2 个问题。实际用时受排队和预热影响，预算不包含启动、诊断和末尾整池校验。客户端不限制并发，服务端可以动态组批。
4. 主矩阵使用 32 KiB K/V 合并。A 组高目标速率另跑 Auto，允许连续地址按窗口最多合并到 128 KiB，对照逻辑片段和实际命令。每一轮仅在空闲边界冷清 CPU/GPU 并启用当前组的逻辑前缀，组内复用，保留 12 篇的 SSD 目录。
5. 全程使用实际问题后缀、贪心解码、固定 32 输出 token、ignore_eos 和 stream_interval=1。正式轨迹取各文档源顺序前若干题，本次均为 shortdep_qa。当前只接受已登记且按完整页命中的文档，问题后缀最多 1024 token，不支持未命中文档在线建池。

每轮同名 JSONL 为官方客户端输出，JSON 记录两 rank 的计数差、分请求时延、队列、首见和复用。首见按发送顺序标注，后续请求可能仍在等待同一份 IO。队列从 scheduler 入队到 forward entry，包括准入，排队之前的 HTTP 和分词等开销另计。TTFT 取客户端首次非空输出。TPOT 取 (E2E − TTFT) / 31。吞吐按总成功数除以各轮从首次发送到最后响应结束的时长之和，另记最后释放和空闲屏障，排除组间清理。结果按请求汇总分位数。短轨迹的实测发送速率可偏离目标参数。

用 loogle_summary.py 离线检查各轮两 rank 的 SSD 读写字节、读片段和物理读命令与 owner.log 相符。它以单机单调时钟对齐记录，失败时拒绝输出验收结果。HiCache 的缓存分层统计依赖 host_hit_length，无法说明 Mix 实际驻留层级，本实验关闭该通用报表。历史结果如见 Device 字段，不能将其解释为 GPU 实际命中。问答 EM 和词级 F1 仅为固定长度的文本检查，不用于推断完整任务质量或跨批次数值等价。

## 双卡流水线诊断

仅在已有 READY 的 serve 上使用。省略 --pipeline 保留原实验。使用新的输出目录，启动环境同上。先运行无逐层探针的 V0，再用它的第 8 个客户端输出时刻锁定注入时间。诊断轮不计入性能对比。

```bash
python "$t/loogle_run.py" serve "$e/data" "$run-base" --pipeline v0 --cases D0,D1,D1-2,D1-3,high-A
python "$t/pipeline_report.py" "$run-base" > "$run-base/report.json"
python "$t/loogle_run.py" serve "$e/data" "$run-diag" --pipeline v0 --trace \
    --cases D1,high-A,D2,D3,D4,D5,D0 --offset "$(cat "$run-base/offset.json")"
python "$t/pipeline_report.py" "$run-diag" --trace > "$run-diag/report.json"
```

D0 单跑 A 组第 2 题，强制生成 128 token。D1 至 D5 保持此请求不变，在固定时刻再发一条 32 token 请求。D1 为不同文档 31,200 token 冷读，D2 为 14,480 token 冷读，D3 复用第一条的 23,152 token 文档，D4 预热 D1 的第二篇文档后只清 GPU，D5 为 D1 的 Auto 对照。每轮重新启用 A 组。high/low/auto 使用已冻结速率和 A/B/C 各 8 条原始轨迹，Auto 与 high 同速。重复标签用 D1-2 等。D 组在服务启动时允许至多 128 输出，实际用量按每条请求申请。

诊断进程内临时安装计时器。单机用单调时钟，CUDA 事件按每轮起点近似映射，空闲后统一读取。Chrome trace 以首次发送为零，单位微秒。forward 表示主机提交区间，cuda_model 含主机供给不足时的空洞。await_result_processing 表示从 run_batch 返回至同一批 process_batch_result 开始的间隔，包含正常的 overlap，不等同于 GPU 完成后的等待。daemon 读区间用完成时刻及 io_elapsed_ms 反推，跨 rank 和嵌套区间取并集。各指标不可相加。客户端 ITL 来自官方逐次输出记录，另对照服务端 SSE。确认 result.json、model-result.json 均成功、双卡 IO 与 owner 一致后才引用结果。

```bash
python "$t/pipeline_stalls.py" "$run-diag" > "$run-diag/stalls.json"
```

pipeline_stalls.py 只选 D 组首条请求与高档第 2 条请求的最大输出间隔，按窗口给出前两次提交至就绪的实测时间。热请求的最大间隔可能出现在后续合批，不能当成插入阶段的耗时。pipeline_compare.py 接收两个无探针目录和 --cases 共同标签，要求正常关闭、固定轨迹和全量读，显示文本差异和 IO 计数差。相同诊断题的 token ID 和选块哈希另行核对。

### g202 上的 V0 停顿复现

A40 TP2、Qwen2.5-14B-Instruct-1M BF16、seed 42，锁定 D0 第 8 个输出为 7.806506 秒。无探针 D1 三次最大间隔中位 4.661 秒。另一次带探针的 D1 最大间隔 4.640 秒，前批返回到结果处理相隔 4.638 秒，期间新准入 0.929 秒，新 Extend 3.709 秒，旧请求无新 forward。跨卡读并集 2.544 秒，rank0 的传输等待并集 1.640 秒，二者嵌套。服务端与客户端间隔相符，没有尾页排空落在该窗口。高档 A 第 2 条同样出现 4.828 秒停顿。短冷、同文档、CPU 热、Auto 对照分别为 2.939、1.363、1.465、4.880 秒。首两个窗口在第二个窗口开始构造描述符后约 0.45 秒内就绪，不能拿总停顿做可重叠时间预算。

### V1 提前两个窗口

在同一 serve 命令指定 --pipeline v1，沿用 V0 的 --offset 与 --cases。该实验只在独立服务进程安装适配器。TP 准入一致且请求行、共享引用和私有尾页已分配后，预先执行现有窗口 0 和 4 的 arm。原来的 before_layer 去重，仍由实际消费路径等待、发布与释放。窗口状态只观察 SSD Future，不能作为 Attention、H2D 或全页可读的凭据。每 rank 的 .pipeline 文件在空闲时写出。用 pipeline_windows.py 加运行目录核对两卡批次、顺序、窗口、命令区间和实际 Decode 重叠。lead_s 包含构造和提交开销，read_before_extend_s 只统计 owner 已经在读的部分。

### V2 单步 Bubble

在相同 --offset 下使用 --pipeline v2。只针对已分配的一条新 Extend 和一条独立 Decode，最多暂存一批、运行一步。复用原生 running_batch、结果队列和逐层窗口消费，不修改 HiCache 消费者或产品路由。两个窗口都必须仍有 CPU 补集和 GPU 目标，对端也须满足条件。给定每卡 1,949 个新页、8 层，按 V0 第二个窗口开始构造描述符至均就绪的约 450 ms（Auto 384 ms），分别取 440 和 370 ms。按两窗口实际读字节向下缩放并扣除已用时间。取两卡较短的估计剩余时间，与较慢一侧同请求、同 4K 区间的最近 3–5 次单请求 Decode 中位时长乘 1.05 比较。只用已排入混合队列的两个窗口。该经验估计限定本机本配置，会受提交抖动和执行争用影响。

运行时要求双卡判断一致，真实在途页不得依赖另一个会话的未完成写入。只要任一侧热命中、已完成、余量不足、样本不足、即将结束或发现依赖，就立即使用 V1。真正的读失败会隔离。下一轮优先恢复原批，重新验证代次和窗口，不再准入。仅实验进程的 idle 和 abort 能看见暂存批。取消时先排空原会话再释放请求行，独立请求意外提前结束时先完成暂存窗口并交还预留，再走原释放检查。

```bash
python "$t/loogle_run.py" serve "$e/data" "$run-v2" --pipeline v2 --offset "$(cat "$run-base/offset.json")" \
  --cases D0,D1,D1-2,D1-3,D2,D3,D4,D5,high-A,auto-A,low-A,high-B,low-B,high-C,low-C
python "$t/pipeline_report.py" "$run-v2" > "$run-v2/report.json"
python "$t/pipeline_windows.py" "$run-v2" > "$run-v2/windows.json"
python "$t/pipeline_compare.py" "$run-base" "$run-v2" --cases D0,D1,D1-2,D1-3,high-A
```

计时矩阵后单独用 /abort_request 验证暂存期间取消。日志区分 retained abort PASS 与没有触发，未触发不能算通过。窗口报告以 owner 读区间和 Decode 的 run_batch 主机区间求交，不代表 GPU 核函数占满这些时间。连续三个 ITL 的最慢总和用于检查停顿是否转移。禁止把所有版本的同名用例当成同一时间、同一并发下的逐 token 数值证明。

### 本机验收结论（2026-12-14）

固定 7.806506 秒插入 D1，每版本 3 次。旧请求最大 ITL 中位数 V0 / V1 / V2 为 4.661 / 4.604 / 2.907 秒。对应最慢连续 3 个 ITL 总和的中位数为 6.634 / 6.574 / 5.770 秒，新请求 TTFT 中位数 5.509 / 5.510 / 5.463 秒。V2 仅 2 次触发，在两卡各有约 365–370 ms 的 Decode 提交区间落入实盘读。第 3 次未触发，最大 ITL 4.845 秒。计时外另有一次暂存中 HTTP 取消，双卡均未执行被取消请求的 forward，原请求完成 20 token。

三组正式轨迹共 48 请求，与原有 32 KiB 基线逐条文本一致，读放大 1。27 次单条新请求与一条在跑请求相遇，Bubble 触发为 0。低档 24 条耗时合计 498.487 → 497.024 秒，高档 350.133 → 351.207 秒。高档三组关键插入均出现一侧约 0.61 秒的窗口准备至决策耗时，另一侧约 0.09 秒。此时两个已提交窗口不足以再容纳一步 Decode。高档 P95 TTFT 32.970 → 33.365 秒。Auto-A 同样未触发。V2 保持实验选项，不作为默认优化。

## V3 至 V6 的冷恢复实验

沿用上面的 serve 环境、私有 MPS 和现有的只读 LooGLE 池。版本只对本机 TP2 实验生效，省略参数仍走原有矩阵。不要并行启动两个实盘任务。

| 版本 | 在前一版本上增加的机制 |
| --- | --- |
| v3 | 预热、取消和冷清后调用 Engine.freeze_gc 一次，等待两侧确认。动态 GC 仍开启 |
| v4 | 使用客户端实际提交时间估计 Bubble 余量，并在空闲边界导出混合读回执 |
| v5 | 等待队列有冷前缀、上一 Decode 含到达输出上限的在途结果时，先经原生处理器消费一次结果，再选下一批 |
| v6 | 每个请求提前准备 4 个四层窗口，每 rank 最多 3 个推测读同时在途，为按需 IO 留一个槽。每次暂存最多执行两步独立 Decode |

复测 V2、V5、V6 的三个固定插入样本时保持相同 offset，各版本使用新目录。例如

```bash
version=v6
run="$e/$version-$(date +%s)"
python "$t/loogle_run.py" serve "$e/data" "$run" --pipeline "$version" \
    --cases D1,D1-2,D1-3 --offset 7.8065056800842285
python "$t/pipeline_report.py" "$run" > "$run/report.json"
python "$t/pipeline_windows.py" "$run" > "$run/windows.json"
```

完整 V6 矩阵另包含 D0、D2、D3、D4、D5、high-A、high-B 和 low-A。计时不含预热、整池回读、取消和批型检查。只有在 result.json 中确认 PASS、两 rank 关闭 DMA、MPS 正常退出且旧前缀受保护后才做正式比较。

- 每次空闲屏障的 .gc 文件按 rank 记录进程常驻内存、冻结对象数和两次屏障间的 Gen2 时间。冻结只影响该时刻已经存在的对象。
- .reads 记录提前窗口从入队到提交、两个目的地分别就绪和回收的单调时钟。用 rank 和 request_id 匹配 owner.log。32 KiB 和 Auto 按本机每 1,949 页、4 层约 200 和 170 ms 估算，上限按实际字节缩放。最多给前两窗 25 ms 的客户端交接时间。未提交的工作不计预算。两侧按较短余量和较大 Decode 成本决策。估计值不能用作页面就绪凭证。
- .pipeline 中 decision 表示首次判断，recheck 表示第二步判断，resume 表示恢复或取消。第二步必须重新通过请求、页依赖、IO、容量、剩余 token 和 TP 检查。已经入队的 DMA 目的页一直保留至完成和排空。窗口准备数、实际提交数、提交峰值和已插入步数分别统计。read_decode_s 是 daemon 读与 Decode 主机执行区间的交集，并非 CUDA 内核的精确重叠时间。
- shapes.json 是独立的非计时对照。B 组第 3 题在开头分别执行 0、2、4 步合批，使用等待队列中的固定放行时刻并关闭这些诊断请求的可选插入。按同一批型比较 token 和选块摘要。0 步组在前一请求最后一次 Forward 之后接入，V5 起还检查旧请求末 token 在新 Extend 前到达客户端。该对照的 ITL 不并入打流分位数。
- 暂存取消检查只在真实插入时才算命中。第二步的独立取消对照使用 14,480 token 的旧请求以扩大可覆盖机会。若日志显示 skipped，不能把该样本计为已验证取消。
