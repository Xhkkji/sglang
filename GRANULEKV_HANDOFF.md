# GranuleKV × SGLang 单机单卡复现交接

2026-12-22 · 合作者与 AI 共用 · Qwen2.5-7B-Instruct · 单张 A40 · TP=1

**第一轮目标**　用原生 SGLang 生成 8 个 token，再从真实 SSD 恢复同一份 1024-token 历史，让两个请求各生成 18 个 token。核对实际读写、同策略输出、合批和资源释放。通过后再做长上下文对照与 LooGLE 流式打流。初次复现不用启动 vLLM、双卡、Strata 或 PD 分离。

**先判断自己能走到哪一步。** 有仓库权限即可做源码与路由检查。有合适的 GPU、模型和依赖可以跑原生。真实 SSD 路径目前绑定 g202 的指定设备、账号锁和本地前缀，单独克隆两个仓库不足以直接跑实盘。其他账号可请设备负责人在已授权的运行环境代跑第 5～7 节，拿结果目录分析。其他机器须独立完成设备适配和审批。

**按角色阅读**

- 第一次拿到文档，先把第 9 节末尾的任务说明连同本文交给 AI。阅读第 1～3 节，先确认代码、数据和授权条件。
- 负责运行，依次做第 4、5、6 节和第 8 节检查。已有持久池并需要打流时再做第 7 节。
- 负责分析，直接用第 8 节离线检查结果，再按第 2、9 节追踪实现。

## 1. 合作分支与代码版本

| 项目 | 合作分支 |
|---|---|
| SGLang，推理、选页和调度 | [xhk/sglang-main](https://github.com/Xhkkji/sglang/tree/xhk/sglang-main) |
| GranuleKV，存储和异步 IO | [main](https://github.com/Xhkkji/GranuleKV/tree/main) |

SGLang 原 `main` 保留上一版。独立实验经确认后合入两仓的 `xhk/GranuleKV-sglang-cache-linker`，再筛选本轮代码、测试和必要文档交付到上表分支。普通单卡和双卡 Mix 沿用原逻辑。仅复现单卡置信度时才需要第 6 节末尾的额外步骤。

两个仓库并排，目录名大小写必须一致。SGLang 取 Xhkkji 的 fork。以下仅适用于首次在自己的空目录准备源码。已有仓库先核对远端、分支、提交和工作区，不覆盖、不重复克隆。

```bash
git clone --branch main https://github.com/Xhkkji/GranuleKV.git GranuleKV
git clone --branch xhk/sglang-main https://github.com/Xhkkji/sglang.git sglang
cd sglang
```

下文命令默认在 **sglang 根目录**、同一个 Bash 会话运行。先记录版本。

```bash
for repo in . ../GranuleKV; do
  git -C "$repo" status --short --branch
  git -C "$repo" rev-parse HEAD
done
```

确认 SGLang 在 `xhk/sglang-main`，GranuleKV 在 `main`。主线后续可能更新，提交不一致时先让维护人确认两仓配对，并在结果中标记实际版本。不要用 detached HEAD 跑实盘，启动器会核对分支名。不要切到旧研究分支复现。若 GitHub 报 404，先核对账号是否能访问两个仓库。

### 已有交接资料怎么用

| 顺序 | 文档 | 需要完成的事 |
|---|---|---|
| 1 | [SGLang 快速开始](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/GRANULEKV_QUICKSTART.md) · [环境变量示例](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/scripts/granulekv-env.example.sh) | 选个人环境、配置绝对路径，理解 serve、compare 和 loogle 三个任务 |
| 2 | [GranuleKV README](https://github.com/Xhkkji/GranuleKV/blob/main/README.md) | 按用户态构建一节编译 libnvm、原生扩展和 CUDA IPC，核对导入位置 |
| 3 | [单卡复现](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/test/manual/granulekv/TP1_REPRODUCTION.md) | 按下文的顺序跑短测、串行与合批、LooGLE |
| 4 | [开发 skill](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/.agents/skills/sglang-granulekv-development/SKILL.md) · [设备 skill](https://github.com/Xhkkji/GranuleKV/blob/main/.agents/skills/granulekv-bam-bringup/SKILL.md) | AI 阅读生命周期和安全边界。部署操作仅由获授权的设备负责人执行 |
| 按需 | [vLLM 历史交接](https://github.com/Xhkkji/GranuleKV/blob/main/VLLM_HANDOFF.md) · [双卡复现](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/test/manual/granulekv/LOOGLE_TP2.md) | 仅用于理解来源和差异。旧 vLLM 盘尾分配、14B 双卡 BF16/DCA 的索引和参数均不可套在本次单卡上 |

## 2. 一条请求经过什么

```text
scripts/run_cache_backend.sh → run_cache_backend.py
  ├─ sglang / native / serve → 原生 HiCache 服务 → 本机 /generate
  └─ granulekv → 单卡实验脚本 bench_granulekv_mix.py → SGLang Engine
       ├─ compare → 固定历史 Prefill → CPU 写完整页到 SSD → 排空 → 冷热对照
       └─ loogle  → 导入已发布的文档前缀 → 校验 → HTTP 打流 → 计算问题后缀
                  ↓
       引擎管理页和请求 → 异步提交 → GranuleKV daemon → BaM → SSD
                  ↓
       GPU 直接接收预测页，CPU 缓存其余页 → 按实际选块补取 → GPU Attention
                  ↓
       Decode → 完整尾页经 CPU 写回 → 排空、释放引用 → 关闭 DMA 和私有 MPS
```

最后三行描述 Mix。原生 HiCache 验证服务和依赖，不走 GranuleKV 的裸盘链路。单卡实验继续复用 SGLang 的调度、原生 Prefill、HiCache 内存池和 overlap。引擎侧的 GranuleKV 适配层负责 SSD 前缀目录、选块、共享、换入换出和取消。GranuleKV 服务负责已注册内存、实际传输和完成通知。CPU 只缓存和搬运 KV，Attention 在 GPU 上执行。

- **页与 IO**　16 token 为一个逻辑页。这个 7B 模型有 28 层，每层一页 K 和 V 各 16 KiB，合计 32 KiB，跨 28 层为 896 KiB。默认尝试同层 K/V 合并。Mix 的 `--io-mode 16/32/64/auto` 中 auto 最多合并到 128 KiB，受 SSD 地址连续性和目的地限制。命令数下降不等于字节数下降。写回仍走 CPU。
- **预测与真实访问**　按层窗口把预测并集送往 GPU，补集送往 CPU。两个目的地可以同批提交、分别就绪。Attention 按真实 Query 和页摘要重新选块，缺页优先从 CPU 补到 GPU，必要时从 SSD 补。冷读时 CPU 可能接收大量数据，即使 GPU 侧只算少数页。
- **共享与释放**　公共历史命中后共享引用，问题后缀继续计算。完整尾页只有在上下文匹配且从开头到当前页最后一个 token 全部相同、写回完成后才能复用 SSD 副本。哈希先筛候选，再比对 token。请求取消也要等在途操作安全完成。

## 3. 先做零实盘检查，再准备环境

在自己的 Python 3.11 环境中执行。第一条显式指定解释器，避免启动器选中其他环境。不要使用 Python 的 -O 或 PYTHONOPTIMIZE。

```bash
export GKV_PYTHON="$(command -v python)"
bash scripts/run_cache_backend.sh --help
bash scripts/run_cache_backend.sh sglang --policy native --dry-run
bash scripts/run_cache_backend.sh granulekv --policy mix --task compare --tp 1 --tokens 1024 --output 18 --dry-run
bash scripts/run_cache_backend.sh granulekv --policy mix --task loogle --tp 1 --dry-run
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$GKV_PYTHON" -m pytest -q --noconftest -p no:cacheprovider test/registered/unit/mem_cache/test_cache_launch_routes.py
```

预览查看 `route.ready`、`missing_paths`、`model`、`gpu` 和 `command`。ready 只说明路线已实现，缺失列表为空也不能证明设备、输入哈希或授权有效。上述路由测试需要 pytest，本轮通过 32 项。两条含 Strata 的预留策略当前会拒绝运行。

**环境准备顺序**

1. 参考机为 48 GB A40。实测环境包括 Python 3.11.18、PyTorch 2.13.0+cu130、CUDA 13.0、Transformers 5.12.1、FlashInfer 0.6.18、Triton 3.7.1、pybind11 3.1.0。使用兼容的独立推理环境和本地完整 7B 权重。这里列的是参考版本，完整环境不随 Git 分发。新环境先按该提交的 [SGLang 依赖声明](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/python/pyproject.toml) 核对安装方案。启动器会把本仓 python 目录和同级 GranuleKV/gids_module 放入对应子进程的导入路径。不要用另一份安装的服务绕开入口。
2. 按快速开始设置自己的路径，示例文件中的路径只作示例。可将模板复制到仓库外，编辑后在 sglang 根目录 source。设置 `GKV_MODEL_7B`、`GKV_FLASHINFER`、`GKV_RESULTS` 和对应输入。所有路径使用绝对路径。按 [FlashInfer 修复说明](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/scripts/dependencies/flashinfer-4401/README.md) 准备独立 overlay，准备程序要求目标目录不存在，已有目录先核验，勿删除重建。
3. 原生验证只需推理环境、模型与 overlay。实盘另需到 GranuleKV 根目录依 README 编译用户态库，初始化指定子模块，参考构建用 GCC/G++ 12、CUDA 架构 86。回到 sglang 后按快速开始用 GCC/G++ 13 编译 Tensor bridge，检查 `SGLANG_GRANULEKV_BRIDGE`。引擎 JIT 也使用 GCC/G++ 13。不要修改共享环境或安装内核驱动。
4. 设置完成后重复预览。先解决对应路线的缺失项，缺设备资料时仍可继续原生验证。

### 需要向材料或设备负责人确认的内容

| 路线 | 代码仓库之外的材料 |
|---|---|
| 原生 | 可读的 Qwen2.5-7B-Instruct、对应 tokenizer 和 overlay。不要误用 14B 或 7B 的其他变体 |
| 全部实盘 | 授权的运行账号、已部署 BaM、设备锁、只读状态助手、MPS、受审的 `SGLANG_GRANULEKV_CONFIG`、现有 256K 前缀的 READY 保护登记。固定输入短测也会检查登记 |
| 1K、32K | `GKV_INPUTS` 指向固定 inputs.jsonl，含 input_ids 和 token_sha256。取指定 32768-token 行，1K 使用其前 1024 个 token |
| 128K | `GKV_NARRATIVE_QA` 指向指定 narrative_qa.jsonl，第 14 行 input 字段分词后应有 191504 个 token，再取前 131072 个 |
| LooGLE | `GKV_LOOGLE_TP1_DATA` 的 bundle.json、prefixes.json、weights.json，以及 A/B/C 各 8、16、32 三种规模的 9 份轨迹。另需与 SSD 实际内容一致的单卡 READY 池、索引和清单 |

输入材料可以先在本地只读核对。只检查准备运行的路线。这里是**整文件** SHA-256，和 result.json 的 token 序列摘要不同。

```text
inputs.jsonl       2645ad93af5d3e754c14eba9e79fac3d8e9a1f0f9493d67fe218151cf62103ae
narrative_qa.jsonl 1691f13be8c279213a9df369db29f0a2c454594a0497c0959cec64410afc0d72
TP1 bundle.json    24c2669eaf3d92ca324174036a896beed9fe4c270e8d092052be60e5c6103212
TP1 prefixes.json  144495f74c60477dc6138af8063cc1d1204130e1eba554bc3fc0cf38d2f42ab0
TP1 weights.json   2ffc1299625927d3519d7958af2d78f118e02faefeb714aba5e3d4588205eb24
```

## 4. 原生服务验证，不访问实验 SSD

先核对分配给自己的空闲卡。把完整 UUID 填入 GKV_GPU，不能依赖脚本默认卡。30000 端口应空闲。环境变量只在当前终端生效。

```bash
nvidia-smi --query-gpu=index,uuid,memory.free --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv
read -r -p '粘贴已分配的空闲 GPU 完整 UUID > ' GKV_GPU
export GKV_GPU
export OMP_NUM_THREADS=2
bash scripts/run_cache_backend.sh sglang --policy native --gpu "$GKV_GPU"
```

等本次输出目录的 server.log 显示服务已就绪。在另一终端请求自己刚启动的服务。

```bash
curl --fail --silent --show-error http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":8,"ignore_eos":true}}'
```

预期 HTTP 200，meta_info.completion_tokens 为 8。回到启动终端按一次 Ctrl+C，等自己的服务退出，确认 exit.json 的 exit_code 为 0 和 GPU 释放。原生路径没有 DMA 凭据。后续 compare 和 loogle 都会自己创建引擎，无需另开服务。

## 5. 真实 SSD 的进入条件

**仅限已授权部署。** 当前合作版本的 [设备检查](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/scripts/cache_deployment.py) 固定 g202 的 SSD49（0000:49:00.0，序列号 PHAO235601Q31P9EGN）。[设备锁](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/python/sglang/srt/mem_cache/storage/granulekv/ownership.py) 固定在原部署目录且检查当前 UID。即使另一个账号可以读代码、模型和数据，也可能无法取得同一把锁。请设备负责人在已有授权环境运行，不能改锁路径、改属主、借用账号或自行放宽权限。

由已授权的运行人逐项核实，任一不满足就停在本节。

- 两仓版本匹配，使用已审查的用户态库与本地配置。预览中所选 GPU 已分配、空闲。单卡与双卡临时区部分重叠，必须独占 SSD，不能并跑。
- 在 g202 用 `sudo -n /usr/local/sbin/granulekv-bam-g202 status` 只读核对设备身份、49 为 libnvm helper、其他受保护盘为 nvme。用 `cat /sys/module/libnvm/refcnt` 确认引用为 0。普通启动器不负责换驱动。
- SGLang 的 `python/sglang/srt/mem_cache/storage/granulekv/local-prefixes/` 由设备负责人维护。registry.json 必须为 READY。LooGLE 还要 qwen25-7b-tp1-loogle-v1 的 READY 索引、前缀和 rank 清单。Git 不分发这批元数据。
- 固定输入会写临时区，LooGLE 即使只导入历史，也可能写生成尾页。盘头、7B/256K、7B/LooGLE、两个 14B 分片全部保留。不可复制其他机器的配置或索引，不可自行重建、清盘、试写或切驱动。遇到缺失、内容不符或权限错误，保留现场交给设备负责人。

## 6. 单卡固定输入复现

优先跑 Mix。每次使用全新结果目录，记录终端的 Output directory。**每跑一条先做第 8 节检查，再运行下一条。** 下例时间戳目录由启动器创建，不要预建最后一级。

```bash
export RUN="${GKV_RESULTS:-$(realpath ..)/experiments}/tp1-mix-$(date +%Y%m%d-%H%M%S)"
bash scripts/run_cache_backend.sh granulekv --policy mix --task compare --tp 1 \
  --gpu "${GKV_GPU:?请先选择授权空闲卡}" --tokens 1024 --output 18 --io-mode 32 --run "$RUN"
```

**实验定义**　FP16、page16、FlashInfer eager、overlap 开、seed 42、贪心解码。先做原生 Prefill，完整历史经 CPU 写 SSD 后排空，做不计时预热。随后测四组，每组两份同前缀请求，输出长度按每个请求计。

| 模式 | 冷启动 cold | 热启动 hot |
|---|---|---|
| sequential | 清 GPU 和 CPU，跑完 A 并排空，保留缓存再跑 B | 同模式冷测预热 CPU，仅清 GPU 后再串行 |
| batched | 重新清 GPU 和 CPU，A、B 同批提交 | 仅清 GPU，A、B 同批提交 |

SSD 目录始终保留。在 result.json 比较同一冷热条件下的 `service_with_drain_seconds`，它包括 Engine 提交、输出和写回排空，排除准备和重置。串行是实测 A→B，不要用 2×B1 代替。合批可能受共享、排队和调度影响，速度不作为正确性断言。

**再选对照。** 下表每行是独立实验，把参数接在 `bash scripts/run_cache_backend.sh granulekv --task compare --tp 1` 后。已设置 GKV_GPU，省略 --run 时自动生成新目录。检查前把 RUN 指向当次实际输出目录。

| 目的 | 参数 |
|---|---|
| 同一套分层缓存和逐入逐出，改用全量 Attention | `--policy dense --dense-streaming --tokens 1024 --output 18` |
| 全量恢复后常驻 GPU，单独标注 | `--policy dense --tokens 1024 --output 18` |
| 32K Mix | `--policy mix --tokens 32768 --output 32 --io-mode 32` |
| 128K Mix | `--policy mix --tokens 131072 --output 32 --io-mode 32` |
| 128K 受限缓存全量对照，耗时可能明显更长 | `--policy dense --dense-streaming --tokens 131072 --output 32` |

长上下文首选分层 Dense 对照。128K 常驻 Dense 不开放。1K/32K 使用 40048 个原生 GPU token 槽和 8200 个 Host 页，128K 会增大原生 Prefill 容量，并把 Host 页数增至 32776 页，Mix 和分层 Dense 在正式恢复阶段每层 GPU 预算 2135 页。超长输入用于系统实验，不保证模型长文本问答质量。不要把固定输入的耗时直接当作 HTTP 首 token 延迟。

### 可选实验 · 单卡置信度预取

默认 Mix 将预测页送 GPU、补集送 CPU。置信度实验在建池时用 Prefill 尾段的历史 Q 和 K 页摘要排名，只将补集里排名靠前的一部分送 CPU。其余页留在 SSD，实际选页缺失时按需补读。三种模式共用实际选页规则，均不启用 Strata。

仅在第 5 节全部满足且普通 Mix 已通过后运行。该独立实验入口沿用 g202 目录约定，需有 `../models/Qwen2.5-7B-Instruct` 和 `../experiments/strata_a40_20261128_071856/inputs.jsonl`。短测和正式对照都要准备 `GKV_NARRATIVE_QA`（默认 `../datasets/strata_sources/narrative_qa.jsonl`）。短测截取同一篇长文的前 1024 个 token，输入与普通 Mix 短测不同。只在同一实验内比较三条路线的输出。这里使用第 3 节已配置的解释器，选择独占空闲卡。

```bash
export RUN="${GKV_RESULTS:-$(realpath ..)/experiments}/tp1-confidence-$(date +%Y%m%d-%H%M%S)"
"$GKV_PYTHON" scripts/bench_granulekv_mix.py --stage confidence \
  --gpu "${GKV_GPU:?请先选择授权空闲卡}" --batches 1 --overlap --io-mode 32 \
  --trials 1024-full 1024-solid 1024-confidence25 --tokens 1024 --output 4 --validate --run "$RUN"
```

标签中的 1024 是每层 GPU 页预算。三条路线分别将补集全部、零、按排名前 25% 送入 CPU。此命令只做正确性检查。核对 `result.json` 的 `status=PASS`、`progress.json` 的三条 `samples[].validated=true` 和第 8 节的退出、驱动及 DMA 回执。第 8 节四组冷热对照的断言不适用于此实验。无需运行长矩阵 `test/manual/granulekv/run_confidence.py`，也不要自行设置内部环境变量。

## 7. LooGLE 真实 HTTP 打流

在固定输入通过并确认已有池后再执行。TP1 的模型路径字符串必须与 bundle.json 的 tokenizer.model 和池清单一致，权重指纹也要一致。即使权重相同，换了模型路径也可能被拒绝。不要编辑 JSON 来绕过校验。端口 31872 必须空闲。

```bash
export RUN="${GKV_RESULTS:-$(realpath ..)/experiments}/tp1-loogle-$(date +%Y%m%d-%H%M%S)"
bash scripts/run_cache_backend.sh granulekv --policy mix --task loogle --tp 1 \
  --gpu "${GKV_GPU:?请先选择授权空闲卡}" --data "${GKV_LOOGLE_TP1_DATA:?缺少单卡轨迹目录}" --run "$RUN"
```

这里启动的是**完整矩阵**，会做预检和标定。复用 12 篇文档的公共前缀，共 16255 个逻辑页、16233 个物理页。引擎真实计算问题后缀。用 SGLang 官方发流函数按固定轨迹请求本机流式 /generate。每组 4 篇，每篇 2 问，每问输出 32 token。组间清 GPU、CPU，组内允许复用。每档 24 个正式请求，共 48 个，速率分别为标定吞吐的 50% 和 90%。单卡正式预算为 40048 个 GPU token 槽、8 GiB CPU、最多 2 个活跃请求。

查看 traffic.json 的速率、预算及分组，summary.json 的 low/high 吞吐、TTFT、ITL、排队、读放大和任务指标。吞吐按该组首个请求发出至最后响应完成计算。区分首次加载和同文档复用。12 月 16 日的 8 请求回归仅为固定速率短测，不能与完整矩阵混用。它的读放大为 1.0，但精确匹配率为 0，链路正常不代表问答质量达标。

## 8. 怎样判断跑通

先确认启动命令正常退出。下面的命令适用于普通固定输入和正式 LooGLE，只读结果文件，也可以由合作者在收到结果目录后离线执行。先把 RUN 设为要检查的目录，使用普通 Python 3，禁用优化模式。离线检查需要 result.json、exit.json、dma-closed.json、driver-before.json、driver-after.json，正式打流另需 end-verify.json 和 summary.json。若设备记录不宜外传，由运行人在原机执行并只分享脱敏输出。

```bash
python - "${RUN:?请设置结果目录}" <<'PY'
import json, sys
from pathlib import Path
if not __debug__:
    raise SystemExit("请关闭 Python 优化模式")
root = Path(sys.argv[1])
def load(name):
    return json.loads((root / name).read_text())
r = load("result.json")
assert r["status"] == "PASS" and load("exit.json")["exit_code"] == 0
assert load("driver-before.json") == load("driver-after.json")
receipt = load("dma-closed.json")
assert receipt["dma_closed"] is True and not receipt.get("failed")
if r.get("mode") == "loogle-serve":
    assert r["dma_closed"] and r["mps_stopped"] and r["pages"] == 16255
    rank = load("end-verify.json")["ranks"][0]
    assert rank["verified_pages"] == 16255
    assert rank["gpu_free"] == rank["gpu_size"] and rank["host_free"] == rank["host_size"]
    summary = load("summary.json")
    for band in ("low", "high"):
        s = summary[band]
        assert s["requests"] == 24
        print(band, s["rps"], s["ttft"], s["itl"], s["read_amplification"])
else:
    assert r["real_ssd"] and r["populated"]["io"]["cpu_write_bytes"] > 0
    if r["input_tokens"] == 1024:
        assert r["input_sha256"] == "6347d56eb946aedb5f6b9a487b8e6d5c2544a649be16ce26ab2ea95be45335e6"
    assert len(r["samples"]) == 4
    assert {(s["cache"], s["mode"]) for s in r["samples"]} == {
        (c, m) for c in ("cold", "hot") for m in ("sequential", "batched")}
    outputs = []
    for s in r["samples"]:
        req = s["requests"]
        batch = s["mode"] == "batched"
        assert [x["batch"] for x in req] == ([2] if batch else [1, 1])
        if s["cache"] == "cold":
            start = s["initial"]
            assert start["gpu_free"] == start["gpu_size"] and start["host_free"] == start["host_size"]
            io = req[0]["io_delta"]
            assert io["cpu_read_bytes"] + io["gpu_read_bytes"] > 0
            print("cold IO", io)
        if batch:
            stats = req[0]["stats_delta"]
            if r["policy"] == "dense":
                assert stats["DECODE_b2"] > 0
            else:
                assert stats["attention_multi_request_calls"] > 0 and stats["released"] == 2
        outputs.extend(o["output_ids"] for x in req for o in x["outputs"])
        print(s["cache"], s["mode"], s["service_with_drain_seconds"])
    assert len(outputs) == 8 and len(outputs[0]) == r["output_tokens"]
    assert all(x == outputs[0] for x in outputs)
    print(r["policy"], r["input_sha256"], outputs[0][:18])
print("结果文件检查通过，运行人仍需确认进程与设备已释放")
PY
```

该脚本的 LooGLE 分支专门检查正式两档，只有 high 的短测不能当正式结果提交。**实盘运行人还要确认**私有 MPS 已正常停止、libnvm 引用回到 0，driver-before.json 与 driver-after.json 一致。缺少 DMA 回执、进程异常或引用未释放时，停止后续硬件任务，保留结果目录和进程，联系设备负责人。不要强杀 daemon、清理 MPS、切换驱动或继续试跑。

**1K/18 实测参照**　输入 token 摘要为 `6347d56eb946aedb5f6b9a487b8e6d5c2544a649be16ce26ab2ea95be45335e6`。Mix 冷 B2 首次读取中，SSD→CPU 为 24772608 字节、SSD→GPU 为 33030144 字节，3528 个逻辑片段合为 1764 条命令。以下为 12 月 16 日的历史参照，本轮复核了 Mix 的八份输出，便于定位版本、模型和选块差异。对照以同策略的一致性为准，跨策略输出可以不同。

```text
Mix        [8800,35,220,18,481,422,1154,6517,2954,323,6517,2954,220,18,481,422,19856,659]
两种 Dense [8800,35,220,18,481,422,1154,6517,2954,1154,323,6517,2954,220,18,481,422,19856]
```

## 9. 交给 AI 的源码导航与排查顺序

先找启动器实际选中的 runner，再沿入口追踪。SGLang 下文的 G 代表 [python/sglang/srt/mem_cache/storage/granulekv/](https://github.com/Xhkkji/sglang/tree/xhk/sglang-main/python/sglang/srt/mem_cache/storage/granulekv)。GranuleKV 下文的 K 代表 [gids_module/granulekv/](https://github.com/Xhkkji/GranuleKV/tree/main/gids_module/granulekv)。

| 要查的问题 | 从这里开始 |
|---|---|
| 选了哪个后端、加载哪份代码、为什么拒绝启动 | [启动器](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/scripts/run_cache_backend.py) 的 resolve_route、invocation、describe 和 scripts/cache_deployment.py。查看 revisions.json、deployment.json、console.log |
| 何时写 SSD、清缓存和计时 | [单卡入口](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/scripts/bench_granulekv_mix.py) → [固定输入](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/test/manual/granulekv/pair_comparison.py) → 同目录 mix_workloads.py、mix_performance.py |
| 为什么送到 CPU、如何补回 GPU | G/sparse_engine.py → sparse_mix_policy.py 的 plan_window → sparse_policy.py、sparse_execution.py、sparse_residency.py。分层全量对照看 dense_streaming.py |
| 置信度如何选 CPU 页 | G/sparse_confidence_policy.py → G/sparse_mix_policy.py。短测与统计见 test/manual/granulekv/confidence_experiment.py、confidence_observer.py |
| 共享前缀是否正确、尾页何时能复用 | G/sparse_prefix.py、sparse_shared.py、sparse_tail.py。看完整 token 比对、页所有者、在途标志和完成条件 |
| 读命令为何变少、异步完成在哪里 | G/readv.py、runtime.py、daemon_connector.py → K/client.py、daemon.py、executor.py、io.py → [原生 IO](https://github.com/Xhkkji/GranuleKV/blob/main/gids_module/direct_kv_io.cu)。对照 io_delta 与 granulekv-daemon-*/daemon.log，CPU→GPU 传输不能重复算成 SSD 读取 |
| LooGLE 权重、分词或前缀不匹配 | [单卡预检](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/test/manual/granulekv/loogle_single.py) → G/loogle_tp1.py、loogle_corpus.py → [HTTP 回放](https://github.com/Xhkkji/sglang/blob/xhk/sglang-main/test/manual/granulekv/loogle_single_http.py)。检查模型路径、权重、轨迹、完整页与问题后缀 |
| 只有部分结果、请求无进展 | 先看 exit.json、console.log、daemon.log、dma-closed.json。记录最后进展和错误，区分排队、IO、模型与退出阶段，不自行重启 |

### 可以直接发给 AI 的任务说明

> 请先阅读这份交接文档和两个合作分支的交接资料，检查我的机器、账号、两个仓库的分支和提交、Python 依赖、权重、输入和缺失路径。先做只读检查、dry-run 与路由单测。请用自己的话复述从 Prefill 写回、冷热重置、混合读取、按需补取到尾页写回与释放的链路，并列出本机能完成及暂时缺条件的步骤。
>
> 在获得对应资源授权后按第 4～8 节逐项验证。先原生，再单卡 Mix 1024/18，再分层 Dense。长测与正式打流按已安排的时段执行。没有受审的 g202 部署时只做可执行的部分，给出要交给设备负责人的命令和所需材料。不要自行改代码、改分支、推送、改权限、切驱动、重建前缀或占用他人 GPU。任何一条实盘命令退出后先核对 DMA、MPS 和设备引用。
>
> 最后按“已实测、仅静态检查、未验证”分别汇报，附两个 SHA、环境版本、命令、结果目录、实际输入摘要、输出一致性、冷读 CPU/GPU 字节、B2 合批证据、资源回收状态和首个失败位置。不要把历史参考值填作本机结果。

### 回传给维护人的材料

优先回传脱敏的版本、命令、结果摘要和上述核对结论。固定输入提供四组含排空时间，LooGLE 提供两档请求数、吞吐、TTFT 和 ITL 分位数、读放大及任务质量。若失败，保留原始日志，只分享定位所需的错误片段。不要发送账号凭据、完整权重、裸盘内容、设备授权文件或带原始请求的未审查日志。
