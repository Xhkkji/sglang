# 本机定位与可变状态

这是g202的定位信息，不是自动执行硬件命令的指令。新机器必须重新识别。
仓库HEAD、GPU空闲情况、模型和门禁状态每次读实际文件，不把本记录当实时状态。

## 仓库、环境、入口

- SGLang：`/home/xhk/llm-inference/sglang`
- GranuleKV：`/home/xhk/llm-inference/GranuleKV`
- 两仓统一使用 `xhk/GranuleKV-sglang-cache-linker` 开发，双卡阶段使用两仓同名标签 `archive/sglang-multigpu-20261216` 归档（SGLang `5d51e5fbd2`，GranuleKV `c7a49bf`）。
- 合作版本使用 SGLang `xhk/sglang-main` 与 GranuleKV `main`，不得推送官方仓库。
- 单卡置信度须显式指定 `--stage confidence`，使用上述合作配对或两仓 cache-linker。原置信度实验分支已合入并清理。常规单卡和双卡 Mix 沿用原策略。
- 原生 Strata 在同一 sglang 目录切换到分支
  `xhk/sglang-strata-reproduction`；conda `sglang-strata-native-a40`。
  已冻结上游基点为`2b71d22d6a0acd96b045d87c8e71de2c1cc9a4a7`。
- vLLM只读参考：`/home/xhk/llm-inference/vllm-granulekv`，
  `xhk/bam-GranuleKV-GPU_CPU`；已验收参考提交`82816c75c`，后续使用前核对。
- Python：`/home/xhk/miniconda3/envs/sglang-strata-a40/bin/python`；
  已有编译配置使用`/usr/bin/gcc-13`、`/usr/bin/g++-13`。
- 模型起点：`/home/xhk/llm-inference/models/Qwen2.5-7B-Instruct`；
  FP16/TP1/A40已有验收。不同模型、TP、多GPU与更长上下文不能沿用旧验收结论。
- 双卡入口为 `sglang/test/manual/granulekv/run_multigpu_model_gate.py`，使用总入口 `--tp 2 --task compare`。
- 单卡总入口：SGLang `scripts/run_cache_backend.sh` / `.py`；
  新共享Mix两阶段实验：`scripts/bench_granulekv_mix.py`。
- 原生/Dense/Mix共用的私有FlashInfer修复见`sglang/scripts/dependencies/flashinfer-4401/`。

## 优先读取的状态文档（均相对 SGLang 根目录）

- 先读 `handoff/README.md` 标记的最新版和 `GRANULEKV_HANDOFF.md`，再查 `GRANULEKV_QUICKSTART.md`。后者包含正式入口、复现配置和安全边界。
- `test/manual/granulekv/TP1_REPRODUCTION.md` 与 `LOOGLE_TP2.md` 记录两种打流方案。
- `python/sglang/srt/managers/strata_policy.py`：后端无关纯批次策略。
- `python/sglang/srt/mem_cache/storage/granulekv/`：GranuleKV策略与引擎生命周期适配。

## 2026-12-16 单卡与双卡 LooGLE 持久区（优先于旧临时区说明）

每个 rank 的 56 GiB 租约内已有专用 24 GiB 保留区。所有范围左闭右开。

| rank | 普通写回范围 | 持久区，普通运行只读 |
| --- | --- | --- |
| 0 | [30065823744,49391603712) | [49391603712,75161407488) |
| 1 | [75161931776,109521145856) | [109521145856,135290949632) |

单卡 LooGLE 保留 [15032389632,30064775168)，单卡临时区仅为 [30064775168,45097160704)。
rank 0 从槽 9558 开始。即使元数据缺失，也不能将上述持久区用于写回。
每个 rank 的末尾 512 KiB 不参与分配。原 7B/256K 前缀和盘头继续保护。
持久目录在 SGLang 的 `storage/granulekv/local-prefixes/qwen25-14b-tp2-loogle-v1/`。
BUILDING、READY、目录不完整或丢失时都不得将保留区当作临时区。禁止使用旧版写入口。
只有用户明确要求替换语料时才能安排新建。不要自动删除、重建或解锁残留构建。
部署必须使用两仓同步版本，保留独占设备锁、写入范围校验与 DMA 关闭协议。

## 唯一允许的裸盘与范围

- BDF：`0000:49:00.0`；序列号：`PHAO235601Q31P9EGN`。
- 禁止操作的控制器包括`0000:c9:00.0`、`0000:cb:00.0`、`0000:cc:00.0`；
  系统盘与其他所有未授权设备也禁止操作，不能将这三个BDF当作完整安全判定。
- 单卡原始配置范围（包含只读前缀）为`[4096, 45097160704)`，长度`45097156608`（42GiB）。
  配置：`/home/xhk/llm-inference/granulekv-local.json`。
- 保留盘头及 7B/256K 持久前缀，禁止覆盖 [0,15032389632)。2026-12-14 用户授权
  TP2 扩容，旧 28 GiB 临时区加 84 GiB，经 GranuleKV 的 `multigpu/g202.py` 固定分区。
  rank 0 用 [15032389632,75161931776)，rank 1 用 [75161931776,135291473920)。
  末端及其后禁止写入。不得复用旧租约，单卡和双卡临时区有重叠，必须使用同一设备锁。
  证据见 `experiments/ssd49_expansion_20261214/`。未修改单卡配置或前缀清单。
- 单卡依据为此前旧SPDK权重来源/全范围只读核验和用户明确授权；后续区间已可能被实验
  覆盖，不要求每轮重建旧权重哈希，不将该范围外推到整盘。
- 控制器号`nvme3n1`或`libnvm0`会变，绝不靠序号识别盘。禁止全局卸载nvme驱动。
- 49保持BaM；只在用户要求恢复或明确需要该盘Linux nvme路径时恢复，不每跑一次就切回。
- 涉及驱动/MPS/DMA关闭时，读取已有专用skill：
  `/home/xhk/llm-inference/GranuleKV/.agents/skills/granulekv-bam-bringup/SKILL.md`
  及其`references/g202-driver-policy.md`，使用经过审查的固定助手。
  新旧文档关于默认SSD尾部的说法应以当前`registered_regions_v1`适配和显式范围为准。
