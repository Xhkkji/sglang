# SGLang 与 GranuleKV 合作版本

单机 A40，单卡 Qwen2.5-7B-Instruct 或双卡 Qwen2.5-14B-Instruct-1M。先用原生路径验证环境，需要访问 SSD 时再由设备负责人核对本机部署。所有正式入口使用当前 checkout 的源码。

## 1. 准备两个仓库

个人工作目录下并排放置 [Xhkkji/sglang](https://github.com/Xhkkji/sglang/tree/xhk/sglang-main) 与 [Xhkkji/GranuleKV](https://github.com/Xhkkji/GranuleKV)，目录名分别为 `sglang`、`GranuleKV`。合作者使用 SGLang `xhk/sglang-main` 与 GranuleKV `main`。请先读[复现交接](GRANULEKV_HANDOFF.md)，其中第 6 节末尾单列置信度短测。普通单卡和双卡 Mix 不启用该实验。已有工作区先检查分支、工作区和本地资料，禁止覆盖他人的 checkout。本文命令从 sglang 根目录执行。

```bash
git status -sb
git rev-parse HEAD
git -C ../GranuleKV status -sb
git -C ../GranuleKV rev-parse HEAD
bash scripts/run_cache_backend.sh --help
bash scripts/run_cache_backend.sh sglang --policy native --dry-run
bash scripts/run_cache_backend.sh granulekv --policy mix --task loogle --tp 1 --dry-run
```

`route.ready` 表示已经实现，`missing_paths` 列出本地缺少的材料。预览不查询设备、不创建实验目录、不申请 DMA，也不能代替实盘授权和运行时校验。

在个人环境准备 Python 3.11、匹配 SGLang 的 PyTorch / CUDA 13、FlashInfer 0.6.18、GCC/G++ 13 和已编译的内核依赖。g202 的参考环境为 `sglang-strata-a40`。脚本优先使用 `GKV_PYTHON`，其后检查当前用户目录下的同名环境，最后使用 PATH 中的 python3。可复制 [环境配置示例](scripts/granulekv-env.example.sh) 到仓库外，设置自己的绝对路径后再 source。不要修改共享 Conda 环境。

- 原生服务需要本地 7B 权重和 FlashInfer 修复。使用项目固定的上游 #4401 修复，安装在独立目录。下列准备命令仅在对应目录尚未创建时执行。
- GranuleKV 使用 [用户态构建说明](https://github.com/Xhkkji/GranuleKV/blob/main/README.md)，再单独编译 SGLang Tensor bridge。使用与运行环境匹配的 Python 解释器。
- 未经部署审查，不要对其他机器套用 g202 的配置。不在其他人的目录构建，也不要拷贝其 SSD 元数据。

```bash
export GKV_PYTHON="$(command -v python)"
export CXX=/usr/bin/g++-13 CC=/usr/bin/gcc-13
export GKV_FLASHINFER="$(realpath ..)/dependencies/flashinfer-0.6.18-4401"
"$GKV_PYTHON" scripts/dependencies/flashinfer-4401/prepare.py "$GKV_FLASHINFER"
export SGLANG_GRANULEKV_BRIDGE="$(realpath ..)/dependencies/sglang-granulekv-torch-bridge"
"$GKV_PYTHON" python/sglang/srt/mem_cache/storage/granulekv/native/setup.py build_ext \
  --build-lib "$SGLANG_GRANULEKV_BRIDGE" --build-temp "$SGLANG_GRANULEKV_BRIDGE/build"
```

## 2. 选择调用入口

| 后端与策略 | serve | compare | loogle |
|---|---|---|---|
| sglang native | 单卡原生 HiCache | — | — |
| granulekv dense | 单卡全量恢复 | 单卡常驻或分层 Dense | — |
| granulekv mix | 单卡 Mix 服务 | 单卡、双卡 | 单卡、双卡 |
| sglang strata、granulekv mixsparse_strata | 预留 | — | — |

`serve` 为默认任务，监听 127.0.0.1 的 30000 端口。保留旧服务参数，Mix 服务关闭 overlap。正式固定实验和 LooGLE 使用独立 runner 和原生 overlap。单卡实验 FP16、page16、FlashInfer eager，双卡 BF16、page16、DCA eager。当前共享分支没有启用两条 Strata 路线。原生 Strata 研究分支单独维护。

选择一张空闲 A40 的完整 UUID。双卡沿用已审查的 g202 GPU2、GPU3，需同时空闲。一次只运行一条命令。

```bash
nvidia-smi --query-gpu=index,uuid,memory.free --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv
# 在当前 shell 中 export GKV_GPU 为上一步选定的 GPU-… UUID
bash scripts/run_cache_backend.sh sglang --policy native --gpu "$GKV_GPU"
```

以下实盘命令仅限已批准的运行环境。设备由操作员预先准备，普通入口不会切换驱动。GPU/CPU 缓存按实验协议重置，SSD 前缀和目录保留。

```bash
bash scripts/run_cache_backend.sh granulekv --policy dense --task compare --tokens 1024
bash scripts/run_cache_backend.sh granulekv --policy dense --task compare --dense-streaming --tokens 1024
bash scripts/run_cache_backend.sh granulekv --policy mix --task compare --tokens 1024 --io-mode 32
bash scripts/run_cache_backend.sh granulekv --policy mix --tp 2 --task compare
```

单卡输入支持 1024、32768、131072。常驻 Dense 不接受 128K。短输入需要固定的 `GKV_INPUTS` JSONL，保留原始 token 哈希。单卡 128K 使用 `GKV_NARRATIVE_QA` 第 14 条记录并核对分词哈希。双卡 compare 固定 131072 输入、32 输出，使用同一 JSONL 最长记录在 14B tokenizer 下重分词。32K/18 的双卡组合未通过一致性检查，不在统一入口开放。

比较时先写入完整历史并排空，再进行冷、热恢复。先后两次 B1 保留中间缓存，B2 同时提交。Dense 常驻与分层全量 Attention 分开报告。Mix 按稀疏选块读取，默认同层 K/V 配对，`--io-mode 16/32/64/auto` 对应不同读取上限。Auto 最多合并到 128 KiB，写回保持原路径。

## 3. 多文档 LooGLE

使用预先交付并验证过的 12 篇文档轨迹目录。7B 与 14B 的分词、KV、权重指纹及 SSD 目录不可互换。普通入口只接受已有 READY 前缀，绝不自动建池。单卡可通过 `GKV_LOOGLE_TP1_DATA` 设置目录，双卡使用 `GKV_LOOGLE_TP2_DATA`，命令行 `--data` 优先。

```bash
bash scripts/run_cache_backend.sh granulekv --policy mix --tp 1 --task loogle
bash scripts/run_cache_backend.sh granulekv --policy mix --tp 2 --task loogle
```

每组 4 篇，组间清 GPU 和 CPU 驻留，组内允许前缀复用。正式测量使用 SGLang HTTP 客户端和流式 /generate，每个请求输出 32 token。单卡端口 31872，双卡端口 31871。单卡 GPU 40048 token 槽，CPU 8 GiB。双卡每 rank GPU 65536 token 槽，CPU 16 GiB。双卡正式矩阵自带 32 KiB 和 Auto 对照。GC、提前交付和 Bubble 等诊断不默认开启。

详见 [单卡复现](test/manual/granulekv/TP1_REPRODUCTION.md) 和 [双卡复现](test/manual/granulekv/LOOGLE_TP2.md)。首次建池和重新建池均不属于普通复现流程。

## 4. 结果与安全

- `--run` 指向全新的结果目录。默认在 `GKV_RESULTS` 或相邻 experiments 目录生成唯一子目录。服务日志见 server.log，单卡对照见 result.json，双卡对照另见 model-result.json。单卡 LooGLE 见 summary.json，双卡正式矩阵结束后可用 `python test/manual/granulekv/loogle_summary.py "$RUN"` 离线核对。
- 区分 Engine 的服务及排空时间和 HTTP 的 TTFT、ITL、吞吐。诊断、预热和建池不计入正式性能。查看真实读写字节、逻辑片段与物理命令计数。
- g202 仅允许既有授权的 49 盘。需要受审配置、设备锁、MPS 和 SSD 元数据。其他账户没有自动继承硬件访问权限。锁是设备级互斥的必要条件，不得为不同工作区换锁以绕开互斥。
- 禁止写入盘头、7B/256K、7B/LooGLE 以及两个 14B 持久区。元数据丢失时中止。严禁运行旧版 2 GiB 写入或自行选择盘尾。
- 正常退出核对 PASS、DMA 关闭凭据、私有 MPS 退出、libnvm 引用归零。缺少凭据时保留现场，停止后续硬件任务，不强杀服务或切换驱动。
- 项目维护见 [开发 skill](.agents/skills/sglang-granulekv-development/SKILL.md) 和 [设备部署 skill](https://github.com/Xhkkji/GranuleKV/blob/main/.agents/skills/granulekv-bam-bringup/SKILL.md)。提交代码前核对个人 fork 和目标分支，日常开发使用 cache-linker。
