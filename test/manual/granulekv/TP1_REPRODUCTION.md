# g202 单卡 Mix Sparse 复现

使用一张空闲 A40、Qwen2.5-7B-Instruct、FP16、page16、FlashInfer eager、SGLang overlap。双卡 14B 使用 BF16 和 DCA，不能拿它的前缀、哈希或启动配置代替单卡。模型、环境、设备和语料路径均为 g202 专用。

## 先核对版本和设备

开发使用两仓同名的 `xhk/GranuleKV-sglang-cache-linker`，在原目录开发。合作复现按[交接手册](../../../GRANULEKV_HANDOFF.md)选择 SGLang `xhk/sglang-main` 与 GranuleKV `main`。不要从旧分支启动任何实盘写入，旧代码不认识新的保留区。另一台机器要先单独审核 SSD 身份、使用权、写区间、MPS 和依赖，不能复制 g202 的授权或持久化索引。

```bash
cd /home/xhk/llm-inference/sglang
conda activate sglang-strata-a40
for repo in . ../GranuleKV; do
  git -C "$repo" status --short --branch
  git -C "$repo" log -1 --oneline
done
nvidia-smi --query-gpu=index,uuid,memory.free --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv
sudo -n /usr/local/sbin/granulekv-bam-g202 status
cat /sys/module/libnvm/refcnt
```

只使用空闲 GPU。确认驱动助手报告 0000:49:00.0、PHAO235601Q31P9EGN、libnvm helper，其他受保护盘保持 nvme，引用计数为 0。脚本不会切换驱动。单卡与双卡共享设备锁和部分临时空间，不能同时运行。

```bash
export PYTHONPATH="$PWD/python:$PWD/../GranuleKV/gids_module"
export SGLANG_GRANULEKV_ROOT="$(realpath ../GranuleKV)"
export LD_LIBRARY_PATH="$SGLANG_GRANULEKV_ROOT/bam/build/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2
export GPU="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)"
export OUT="$PWD/../experiments/tp1-$(date +%Y%m%d-%H%M%S)"
export DATA="$OUT/data"
mkdir -p "$OUT"
function run_single_mix() {
    local label="$1"
    shift
    python scripts/bench_granulekv_mix.py --gpu "$GPU" --run "$OUT/$label" --overlap "$@"
}
```

上例选 GPU 2，使用前按空闲情况改编号。每次运行目录必须全新。若启动器报告 DMA 未关闭，保留现场，检查日志和进程，不能强杀、清目录、切驱动或续跑下一条。

## 单一前缀对照

```bash
run_single_mix short --stage restore --tokens 1024 --output 18 --hot --validate
run_single_mix pair --stage comparison --tokens 131072 --output 32 --policy mix
run_single_mix reuse --stage prefix-reuse --tokens 262144 --output 4
```

第一条带逐层数值参考和强制补取，只测正确性。第二条原生 Prefill 后写入所有完整页，排空并清 GPU 和 CPU，实测两次串行和 B2。串行后一次保留前一次缓存。热对照只清 GPU。计时从 Engine 提交到输出和写回排空，排除 Prefill、预热和重置。第三条导入已有 256K 前缀，回读验证后再冷恢复 B1/B2。长上下文用于系统实验，不代表该模型在超出训练长度后仍保持问答质量。

`--io-mode 16` 保留原始分片，`32` 尝试同层 K/V 合并，`64` 和 `auto` 上限分别为 64 与 128 KiB。仅合并同一 SSD 槽位内、同目的设备类型、地址连续的读。逻辑页仍为 16 token，写回仍由 CPU 发起。保持原生 HiCache 内存池，复用原生完整 Prefill 和请求调度，Sparse 目录、页租约、GPU 预测与 CPU 补集由 GranuleKV 适配层负责。

## 多文档与正式 HTTP

```bash
run_single_mix prepare --stage loogle-prepare --data "$DATA"
run_single_mix check --stage loogle-check --data "$DATA"
run_single_mix formal --stage loogle-serve --data "$DATA"
```

准备阶段从本地 LooGLE shortdep_qa 和 longdep_qa 重建固定轨迹，不写 SSD。检查阶段复核权重、模板、token、摘要、物理槽映射和 SSD 全页内容。正式打流再独立导入，使用官方 SGLang 发流函数与本机回环 /generate 流式 HTTP。每组清空 GPU 和 CPU，在组内复用公共历史。只恢复文档公共部分，问题后缀真实计算，最多两个活跃请求。不同问题或生成的 token 一旦分叉就不能共享后续尾页。

元数据在 `python/sglang/srt/mem_cache/storage/granulekv/local-prefixes/`，只保存在本机。单卡 256K、单卡 LooGLE、双卡两份 LooGLE 均为保留区。普通运行不能写入，缺失或损坏也不能当作空闲空间。不要删除目录、重建、将旧地址当作 scratch，或在合作者复现时执行建池。正式跑之前确认 31872 端口空闲。

以 result.json 的 PASS、dma-closed.json 的 dma_closed、私有 MPS 正常退出及设备引用归零共同判断成功。只看 console.log 中的耗时或生成文本不够。启动与诊断开销不计入 HTTP 指标。summary.json 记录吞吐、TTFT、ITL、读放大、GC 与任务指标，traffic.json 记录速率与池容量。逐请求结果在各组 JSON，daemon.log 提供物理字节和命令对账。

## 2026-12-16 单卡实测

A40 约 48 GB，128K 相同输入，两个请求各生成 32 token，seed 42，逐层 GPU 工作集上限 2135 页。运行 `run_single_mix pairs --stage comparison --tokens 131072 --output 32 --io-mode paired`，再用 `python test/manual/granulekv/tp1_pairs.py "$OUT/pairs"` 独立核算。单位秒，B2 主对照取 3 轮中位数，Auto 为单轮观察。TTFT 取同一批两个请求中较晚的首 token。

| 读上限 | 冷 B2 含排空 | 冷 TTFT | 首 token 后至最后输出 | 热 B2 含排空 | 冷读物理命令 |
|---|---:|---:|---:|---:|---:|
| 16 KiB | 23.779 | 15.090 | 8.676 | 11.621 | 458696 |
| 32 KiB | 18.211 | 9.531 | 8.678 | 11.635 | 229348 |
| Auto | 18.554 | 9.880 | 8.672 | 11.662 | 57337 |

三种模式均读取 458696 个 16 KiB 片段，合计 7515275264 字节。冷 B2 耗时降低 23.4%，主要来自首 token。热 B2 和持续 Decode 基本持平。Auto 命令更少，但本次没有跑得更快。实测冷串行一次分别为 25.873 秒与 20.114 秒（16 和 32 KiB）。此处相同前缀的短输出结果不能直接外推到多文档打流。

### LooGLE 固定轨迹回放

12 篇文档，298 个可用问题。按 7B 的聊天模板对完整问题分词，取每篇全部问题共同具备的完整页，至少留下一个 token 供 Extend。前缀为 14,240 到 32,304 个 token。16,255 个逻辑页映射到 16,233 个物理页，占约 13.87 GiB。建池使用 16 GiB CPU 和按可用显存计算的原生 GPU 池；正式推理用 8 GiB CPU、40,048 个原生 GPU token 槽，Sparse 预算为每层 2,135 页。单卡不依赖双卡 DCA。

建池时原生 HiCache 可能保留之前各篇的 KV，同时 GranuleKV 还要临时申请整篇 CPU 空间。首次使用 8 GiB 时第 8 篇暂存不足。已将建池预算和正式预算分开，并预检全体历史加最长一篇的容量。已写的 8,809 页经重新计算 Prefill、逐层字节比对后保留，后五篇仅写新增页，发布前及新进程均做了全量回读。此过程不属于合作者的复现步骤。

每组 4 篇、每篇 2 个问题，每个请求生成 32 个 token。先跑三组 250 毫秒错峰和一组 8 请求同时到达的标定，之后按 seed 42 轨迹以标定速率的 50% 和 90% 回放，各 24 请求。标定和预检不计入正式结果。

| 档位 | 目标请求/秒 | 实际完成请求/秒 | 输出 token/秒 | 首 token P50 / P95（秒） | token 间隔 P99（秒） | 读放大 |
|---|---:|---:|---:|---:|---:|---:|
| 低 | 0.0932 | 0.1001 | 3.20 | 2.11 / 14.68 | 0.775 | 1.00 |
| 高 | 0.1678 | 0.1400 | 4.48 | 2.13 / 18.82 | 0.659 | 1.00 |

每组时间从首个请求发出到最后响应完成。有限轨迹按固定时间戳发出，目标速率与实测完成速率不必相等。读放大按实际 CPU 与 GPU 合计读取字节除以本组唯一前缀页字节计算。高速档再次访问同一文档时，扣除排队后的首 token 延迟中位约 0.71 秒，首次约 1.39 秒。再次访问仍可能排在其他文档之后，请结合队列延迟看待尾部结果。表中没有启用 GC 冻结或双卡的 Bubble 调度。

### 性能选项和独立对照

```bash
RATE=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["high"])' "$OUT/formal/traffic.json")
run_single_mix auto --stage loogle-serve --data "$DATA" --traffic fixed --rate "$RATE" --io-mode auto
run_single_mix regular --stage loogle-serve --data "$DATA" --traffic gc --rate "$RATE"
run_single_mix frozen --stage loogle-serve --data "$DATA" --traffic gc --rate "$RATE" --freeze-gc
```

固定 A 组对照沿用标定的高速轨迹。Auto 的 8 个输出与 32 KiB 一致，命令从 151,256 条减少到 37,814 条，耗时从 55.99 秒降至 55.23 秒。没有充分依据将 Auto 设为默认。

GC 两种设置各跑两组、各 16 个请求，逐请求文本相同。使用 SGLang 原生接口冻结预热后常驻对象，保持后续垃圾回收开启，收到调度器确认再开始测量。

| GC 设置 | 最长 Gen2（毫秒） | Gen2 合计（秒） | 输出 token/秒 | 首 token P50 / P95（秒） | token 间隔 P99（秒） |
|---|---:|---:|---:|---:|---:|
| 默认 | 458 | 3.63 | 4.68 | 2.12 / 16.31 | 0.599 |
| 预热后冻结 | 131 | 1.84 | 4.67 | 1.84 / 16.37 | 0.596 |

冻结缩短了 GC 停顿，对吞吐和 token 间隔 P99 影响有限，保留为显式选项。

### 末 token 交付诊断

```bash
run_single_mix terminal --stage loogle-serve --data "$DATA" --traffic terminal
run_single_mix early --stage loogle-serve --data "$DATA" --traffic terminal --early-delivery
```

这两条命令只用于排查特定的 overlap 边界。第一个请求持续生成，第二个请求在第一个请求输出第 8 个 token 后发出，诊断器把它的准入推迟到第 31 个 token。第二篇文档需从 SSD 冷恢复，常规路径会先跑新的 Extend，再处理上一步的 Decode 结果。

单卡用 `--early-delivery` 时，仅在一个普通 Decode 请求即将结束、有唯一在途结果且身份、所有权和队列均吻合时，通过 SGLang 原有结果处理函数提前消费一次，随后继续原来的准入。未引入多卡同步、Bubble 或额外预取窗口。

| 轮次 | 常规末 token 间隔 | 提前交付间隔 | 两请求从首个响应到结束，常规 / 提前 |
|---|---:|---:|---:|
| 1 | 1804 ms | 38.7 ms | 10.04 / 9.88 s |
| 2 | 1805 ms | 37.9 ms | 10.06 / 10.33 s |

两轮四个请求的生成 token 与逐层选块摘要一致。普通高速 A 组开关对照的 8 个输出也一致，但未触发相同边界。此选项保持默认关闭，不能将固定注入下的间隔缩短解释为全程吞吐提升。

## 兼容性与验收范围

本次实测使用两仓同名分支，代码提交分别为 SGLang `98c1b25f8a` 和 GranuleKV `5739bc0`。本机原始数据保存在 `/home/xhk/llm-inference/experiments/gkv_tp1_migrate_20261216/`。其中 pairs 是 IO 对照，formal 是正式打流，gc0 和 gc1 是 GC 对照，terminal 和 early 是末步交付对照，high-auto 与 high-early 仅为高速 A 组。build 为首次失败现场，resume 为经只读核对后完成的建池，check 与 final-check 为独立复用验证。不得使用现场临时工具重建已有池。

单卡额外覆盖 1K/8K 冷热、逐层参考、相同前缀不同末 token、32K B4 异长、取消与共享释放。旧 256K 前缀只测 B1/B2 短输出。迁移前后复测了原生和两种 Dense。两种 Dense 的 1K 冷热串行与合批输出分别与原版本逐 token 一致。合并 IO 只涉及 Sparse 读，普通 Dense 的全量常驻与逐层 Dense 的有界缓存语义仍有差别。本文未重跑各档 512 token 持续生成。

双卡 14B 保留原生 DCA、独立的每卡 SSD 租约和原有 V2/V6 实验。回归覆盖 16/32/Auto 读、8K 错峰与取消、128K B1/B2 各 4 token、LooGLE 两卡独立全量回读、D1、第一步暂存取消及 V6 三种末步批次形状。128K Prefill 出现 CUDA allocator 显存申请失败警告，进程自行继续，全部回读和恢复门禁通过。V6 第二步取消没有命中可用的请求对，本次未覆盖。未验证更多卡、跨机或更长的 DCA 跨块恢复。
