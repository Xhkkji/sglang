# g202：SGLang / GranuleKV 双链路

## 2026-12-05：当前两级启动入口与Strata审查

总开关组织为 `sglang --policy native/strata` 和
`granulekv --policy dense/mixsparse_strata`。Strata两条路线尚未接通实际调度，
目前仅支持`--dry-run`查看缺口，正式启动会明确拒绝；不会把原生或Mix冒称Strata。
旧`native`和显式`granulekv --policy mix`保留；裸`granulekv`现在默认Dense。
可用`--gpu GPU-…`选择空闲GPU，原模型/命令配置保留。
完整调用链、上游实现/PR审查、A40实验口径与缺口以
[Strata基线与路线说明](STRATA_BASELINE_AND_ROUTES.md)为准。
下文各日期条目保留历史证据，其“默认mix/没有Strata开关/固定GPU0”等说明
不再代表当前总入口。最新共享恢复仍走Mix bench的Engine/RPC，未改成旧HTTP链路。

## 2026-12-04：当前允许SSD范围扩大为42GiB

已按用户要求完整核验旧SPDK专家权重的剩余区域，后续实验默认使用49盘
`[4096,45097160704)`，长度45097156608字节（42GiB）。本机配置为
`/home/xhk/llm-inference/granulekv-local.json`；`run_cache_backend`默认读取它，
`bench_granulekv_mix.py`也指向该配置。若shell曾设置`SGLANG_GRANULEKV_CONFIG`
为旧文件，显式改指向此文件即可；不新增产品策略开关。

配置层拒绝盘头及此范围外的地址，daemon传递同一明确范围；GranuleKV已有64位
offset/length和descriptor边界检查继续生效，无IO内核或BaM构建改动。
旧2GiB历史配置/验收脚本保留不改，可作为合法子区间复现；下文2GiB均为历史记录。
数据来源、完整只读核验与限制见
`../experiments/ssd49_full_weights_audit_20261204/README.md`。
本次新增40GiB只读核验，没有在新范围写入数据，也没有声称大范围GPU DMA或
128K模型验收通过。盘头及42GiB以外未知内容不覆盖；49保持BaM、保护盘不动。

当前Mix主链路进度以[test/manual/granulekv/MIX_REPRODUCTION.md](../test/manual/granulekv/MIX_REPRODUCTION.md)
为准：共享前缀恢复、窗口混合异步IO、真实B2 Attention及冻结32K/512冷热计时已通过；
1930页压力门禁待空闲GPU验收，不能把后文较早的固定层实现描述当成最新状态。

## 2026-12-03 最新接线：固定层GPU_CPU Sparse Mix验收完成

Mix正式factory已串接请求级Sparse：原生Prefill → 私有资源交接 →
逐层选块 → window4/lead1反馈预取 → 同步纠错 → GPU Attention → CPU写回。
SSD缺页采用固定层CPU/GPU目的地，CPU就绪后H2D；有效CPU副本优先复用。
CPU不做Attention。生命周期与策略位于storage/granulekv，GranuleKV核心未修改。
生产开关仍只有native/granulekv及dense/mix。Dense沿用原协调器，native原样；
Mix使用默认预算32、eager/关闭overlap，启动脚本派生40,048 KV槽以容纳交接峰值。
仍保留全量CPU backing，不支持PD、TP>1、CUDA graph、mixed Extend/Decode或原生重算撤回。

193项CPU回归、1K默认预算32正常/强制缺页、共享host、native/Dense回归通过；
HTTP默认32的8K/512双请求及flush重跑、关闭通过（模拟SSD）。真实49盘固定层Mix
1K默认预算32完整生命周期及8K预算1压力门禁B1/B2均已通过。
本轮详细证据和历史边界见[固定层Mix验收](GRANULEKV_MIXED_RESTORE.md)。
以下较早的“生产mix仅固定层恢复”“尚未接入”等段落为历史实现记录，以本节为准。


2026-12-02：已独立回移 FlashInfer 上游 #4401，修复极端负 QK 导致 Attention
错误输出零的问题。总启动入口的 native / Dense / Mix 统一使用私有修复副本，
保留原 conda 安装；首次使用新机器需按
[依赖准备与验收记录](dependencies/flashinfer-4401/README.md) 创建副本。
本轮原失败张量、上游 24 项回归、1K/8K 模型数值门禁和 1K Dense 模拟恢复对照通过；
没有真实 SSD 操作，尚未完成 Sparse serving 接线。

2026-12-01 **Dense 本轮正确性和正常生命周期验收完成**：

- 已回移上游写回流同步修复 `1a51b65c1e`，native 1K 模型 KV／输出／logits 回归通过。
- 模拟 SSD 补齐 8K 输入／512 输出／共享前缀双请求，首次写回、冷/热恢复均通过。
- 真实 49 盘的 1K／32输出／B1 冒烟和 8K／512输出／B2 同样通过，正常 DMA close、MPS stop。
- 8K真实用例 CPU WRITE 499122176 bytes，冷/热各 SSD→GPU 468844544 bytes，历史 H2D 为0。
- 实际写入源、SSD读回和forward前GPU恢复页按逐页字节摘要严格校验；相同缓存状态下
  native 与 Dense 输出精确相同，top8 logits通过固定atol=.03/rtol=.01。
- 完整重算与缓存复用之间的原生FP16分歧已独立归因，用户同意采用相同状态native对照；
  不放宽I/O完整性，不把不同输出历史的logits当作相同输入比较。
- 真实覆盖范围仍只有49盘 `[4096,2147487744)`；49保持BaM，其他盘未操作。
- B2为相同输入的共享前缀场景；未宣称独立前缀并发I/O、性能收益、Sparse或PD已验收。

本机证据：`../experiments/dense_acceptance_20261201/{README.md,summary.json}`。
复现入口：`test/manual/granulekv/run_dense_loop.py` 生成native或mock结果，
`run_dense_real.py <新目录>` 管理固定设备与自有MPS。
测试参数 `GRANULEKV_TEST_NATIVE=1` 生成native参考；Dense用
`GRANULEKV_TEST_REFERENCE=<native目录>` 比较相同缓存状态。两者需相同
`GRANULEKV_TEST_TOKENS`、`GRANULEKV_TEST_OUTPUT`、`GRANULEKV_TEST_BATCH`。
所有测试先source既有A40 env.sh；生产开关没有增加，GranuleKV核心不变。

2026-12-01 Sparse 后续实现：新增选块、逐层驻留状态机和 mixed READ 接口，
历史 111 项 CPU 回归通过（2026-12-02 对当前 GranuleKV 测试集合复验 104 项通过），
但尚未接入模型。因逻辑前缀与物理页表/释放接口的重大
衔接问题，按用户要求暂停；当前生产 `mix` 仍为固定层混合，不是 GPU_CPU Sparse。
具体证据、已实现内容和未完成边界见 [Sparse 接入状态](GRANULEKV_SPARSE_STATUS.md)。

两个仓库都在 `xhk/GranuleKV-sglang-cache-linker` 分支。
按用户要求，改动前已提交并推送检查点：SGLang `c7d12666e`、GranuleKV `03f118f3d`。
2026-12-01 按用户授权提交并推送层级混合实现检查点；GranuleKV 核心无新增修改。
该检查点的真实模型 + 模拟 SSD 验证已通过，真实 SSD 写回仍未验收。
启动入口为 backend 总开关和仅作用于 GranuleKV 的 policy，默认 `native`：

```bash
cd /home/xhk/llm-inference/sglang
./scripts/run_cache_backend.sh native
# 完成下述可写区域配置后才能启动：
./scripts/run_cache_backend.sh granulekv
./scripts/run_cache_backend.sh granulekv --policy dense
./scripts/run_cache_backend.sh granulekv --policy mix
```

脚本固定使用 xhk 的 `sglang-strata-a40` conda Python、GPU0、Qwen2.5-7B-Instruct；
检查 GPU 和 30000 端口空闲，不停止已有进程。日志、命令和仓库 HEAD 放在
`/home/xhk/llm-inference/experiments/cache_<mode>_<时间>/`。时间采用 Asia/Shanghai。

## 当前验证边界

2026-12-01 第 2 步真实硬件门禁通过。已核验旧 SPDK 可再生权重范围
`[4096,2147487744)`（2GiB），配置文件为
`experiments/ssd49_range_audit_20261201/granulekv-local.reviewed.json`。
CPU 工具全量读取该区间的 SHA 与原生成器重建结果一致；用户随后授权继续原计划。
该区间现在已开始用于实验，不再保持旧 SPDK 权重原样，不能直接恢复旧 IMPORT=0 实验。

运行 `test/manual/granulekv/run_hardware_gate.py <新结果目录>` 前，source 原 A40 env.sh，
并设置 `SGLANG_GRANULEKV_CONFIG` 指向上述已核验文件。脚本固定 GPU0、检查空闲及两个仓库分支，
只使用自己创建的 MPS，不切驱动。两轮各 128KiB CPU WRITE 后，同批 GPU/CPU READ 逐字节一致；
范围外 READ 提交被拒绝、相邻范围内页未变，descriptor 全部回收。
另成功注册并解除 8,000,634,880-byte CPU host allocation。没有创建模型快照。
结果：`experiments/granulekv_stage2_20261201_attempt1/result.json`，状态 PASS，
`dma-closed.json` 已生成、自有 MPS 已停止，49 继续保持 BaM。
本门禁只验证小规模混合 I/O 与大 CPU allocation 注册，不代表模型闭环已经通过。

第 3 步结束写回实现（**已通过上述模型与真实SSD验收**）：正常请求插入已计算的完整页后，
在释放尾页和请求锁之前调用协调器完成 D2H、CPU→SSD 及排空；已有 CPU 页丢失 SSD
副本时补写，未完成/中止请求不执行主动结束保存。额外 GPU/host 锁在全部成功后释放，
失败保留到 DMA-safe close。正常 close 先消费未提交 SSD 写入的 D2H ack，再关闭 runtime。
当前相关 CPU 回归 73 项通过；模型与真实 SSD 证据见本文开头。

历史门禁顺序（现已完成本文开头列明的代表性用例）：先运行既有 `run_mock_correctness.py` 对 Dense/mix/native 回归 KV、logits
及输出；再使用 `run_dense_loop.py` 从 1K/32-token/B1 冒烟推进到 1K/8K、512-token、B1/B2。
该测试默认模拟 SSD；真实模式需要 `GRANULEKV_TEST_REAL=1`、已通过的
`GRANULEKV_HARDWARE_GATE=<第二步result.json>`、已核验范围配置和自有 MPS 环境。
`GRANULEKV_TEST_TOKENS`、`GRANULEKV_TEST_OUTPUT`、`GRANULEKV_TEST_BATCH` 仅为测试参数。
每个请求结束后，诊断钩子读回所有已完成完整页，逐页核对实际写入源；新版本另核对 GPU KV，
不生成大 KV 快照。测试记录输出及含诊断读回的总时间，不能作为性能收益数据。
生产入口仍只有 native/granulekv 和 dense/mix 两级选择。

2026-12-01 第 1 步：新增独立 `storage/granulekv/policy.py`，默认 `mix` 保留既有路径。
`dense` 保留 GPU 命中、屏蔽 CPU 历史命中；缺失历史全部层 SSD→GPU，随后 D2H
补全 HiCache 副本。没有有效 SSD 副本或没有可用目标空间时重算，不回退历史 H2D。
两策略共用 coordinator、runtime、CPU 写回、所有权与完成发布，不修改 GranuleKV 核心。
launcher 将策略传入子进程并记录在 deployment.json；`native --policy ...` 明确拒绝。
直接启动 Engine 时可用 `SGLANG_GRANULEKV_POLICY=dense`；它只在 GranuleKV backend 中读取。

这一阶段只验收读取策略及已有生命周期回归：**尚未补齐请求结束新增完整页的主动写回与排空**。
因此测试侧 drain、已完成 CPU 备份的 SSD 写入，不能当作第 3 步完整闭环的证据。
第 2 步因未确认 49 盘可覆盖区间暂停，用户要求先完成第 1 步。
本轮记录：`experiments/granulekv_dense_stage1_20261201/`；模型门禁使用内存模拟 SSD，
GPU0 / Qwen2.5-7B-Instruct FP16 / 1K 输入 / 4-token 输出，仅验证正确性。
71 项单测通过；Dense、mix 和 native 的 1K 模型门禁均通过，包括输出、KV、固定 logits
容差、双请求及关闭检查；Dense/mix 另含部分 GPU 前缀与 SSD 后缀拼接。Dense 热/冷各恢复 57,802,752 字节到 GPU，
CPU READ 和历史 H2D 均为 0。模型结果位于同级 `granulekv_{dense,mix,native}_stage1_20261201_1k/`。
新增统计 `dense_restores`、`history_h2d_bytes`；后者是 adapter 内的历史 H2D，
测试另外拦截普通 HiCache H2D，防止绕过 adapter 的流量漏计。

- 本轮 GPU0 / xhk `sglang-strata-a40` 环境 / 真实 Qwen2.5-7B-Instruct：
  内存模拟 SSD 的 1K、4K、8K CPU 写回及固定层混合恢复通过。
  GPU 和 CPU 驱逐后填 NaN，恢复 KV 逐位相等；输出 token 相同；
  logits 按实际输出 token 位置对齐，使用预先固定的 `atol=0.03, rtol=0.01`。
- 4K/8K 额外通过恢复后的再次 CPU 命中、共享前缀双请求、reset 和正常关闭。
- native 的 8K 重算/GPU 命中/CPU 恢复/共享前缀双请求回归通过，仍用 page_first。
- 1K 最终验证还通过 GPU 496-token 前缀 + SSD 512-token 后缀拼接，以及每阶段的树结构检查。
- 50 项 CPU 单测通过，覆盖 CPU-only WRITE、混合路由、发布门槛、分配失败、取消、部分 I/O 失败
  与 DMA 关闭失败的所有权保留，以及原 Linker 接口回归。
- **本轮没有真实 SSD WRITE，也没有验证 8GB HiCache host pool 的真实 DMA 注册；
  内存模拟测试不能替代实际 SSD 写回闭环或性能实验。**
- 检查点中的历史真实 SSD 证据：56 个 GPU allocation 注册成功，2×32KiB READ
  与只读备份一致，drain/close 通过。这是先前 GPU-only 路径的证据。
- 控制器故障、断电、SIGKILL 不在已验证范围内。

本轮结果入口：`/home/xhk/llm-inference/experiments/granulekv_layer_mixed_20261129/validation.json`。
8K 首次测试因把中间 prefill 的 logits 当作最终输出而失败；修正测试对齐后重跑通过，
旧失败目录保留，未放宽容差。

## native 基线与新链路

native 使用原来的 HiCache：FP16、context=16384、max-total-tokens=20000、page=16、
max-running-requests=2、mem-fraction=0.80、seed=42；CPU HiCache `hicache_size=8`（8×10⁹ bytes）、write_through、
kernel、page_first。native 不导入 GranuleKV 扩展，不启动 MPS，不更换 SSD 驱动。

```text
native:
Scheduler → UnifiedRadixCache → 原 CacheController / HiCache
          → GPU ↔ CPU host pool（原 SGLang 链路）

granulekv:
Scheduler → UnifiedRadixCache → 原 CacheController / HiCache（GPU ↔ CPU）
                            → GranuleKVCoordinator（引擎内的所有权协调）
                            → GranuleKVStorage / GranuleKVRuntime
                            → BlockStore + GPU Layout / HostLayout
                            → granulekv.io.GranuleKVIO → granulekv_native.so
                            → BaM libnvm → 0000:49:00.0
```

GranuleKV 模式仍启用 HiCache，host layout 固定为 `layer_first`，其余使用
`cache/write_through/kernel`。复用原 CPU pool，不创建第二套 CPU KV pool。
GPU/CPU 页分配、树锁、请求、SSD slot/lease、代际和完成发布均在 SGLang 内；
GranuleKV 只执行地址/长度/读写 descriptor。生产入口不再附着旧 GPU-only Linker，
避免其提前返回分支跳过正常 HiCache 事件。旧 `linker.py` 仅保留兼容参考和既有测试。

`GranuleKVStorage` 提供 host-index v1/v2 API，与混合恢复共享同一 runtime 和目录。
它由协调器使用，不再作为第二个 stock L3 backend 启动 prefetch 线程。
旧的任意 tensor get/set API 明确拒绝；仅支持注册的完整 MHA KV host pool。

## 生命周期与固定层划分

1. **写回**：正常 HiCache GPU→CPU → 等待 D2H ack → CPU 节点持锁 →
   预留 SSD slot（pending 不可命中）→ CPU 地址提交所有层 K/V WRITE →
   全部成功才将目录置为 valid → scheduler 消费 Future 并释放 host lock。
   GPU 地址 WRITE 在 submit **之前**拒绝。树分裂由原 host lock 机制维护。
2. **查询**：mix 保留 GPU/CPU 命中优先；dense 仅保留 GPU 命中，屏蔽 CPU 命中及其 load-back 锚点。
   需要 SSD 时按完整 token 前缀计算链式页哈希，
   从 GPU 命中位置向后查 SSD。匹配时先取得 SSD lease 和 CPU 空闲页预留，
   资源不足就回到重算。此保守版本不会在匹配过程中驱逐 CPU 前缀以腾空间。
3. **回读**：分配 GPU 页并等待先前 producer/forward fence；mix 在 Qwen 的 28 层中，
   层 0–3 的 SSD READ 指向 GPU，层 4–27 指向 CPU；同一提交批次交错两类 descriptor。
   I/O 完成后层 4–27 使用 HiCache 的每层 H2D；层 0–3 显式 D2H 补全 CPU 副本。
   D2H 当前使用临时 CPU tensor 后写入原 pool，尚未优化此额外拷贝。
   dense 的全部 28 层直接从 SSD 读入 GPU，然后 D2H 补全 CPU 副本，历史 H2D 为零。
4. **发布**：只有所有层的 GPU-valid 和 CPU-valid 均成立、CUDA stream 完成，
   才将 GPU 与 CPU 页挂到前缀树并释放 SSD lease。重复/共享前缀由树的 insert
   处理重复 GPU 槽位，已有 CPU 页保留、新分配的重复 CPU 页释放。
   本轮 scheduler 阻塞等待整次恢复，**没有 I/O/forward 重叠，也没有性能收益结论**。
5. **取消/淘汰**：尚未 load 的请求释放 CPU 预留和 SSD lease；已开始的同步恢复
   必须完成或进入失败关闭。SSD 只淘汰无 pin 的有效页；CPU 页再次触摸会重新检查
   SSD 目录并尝试补写。带 cache_salt/extra_key/bigram 的请求不进入 token-only SSD 哈希；
   mix 使用原 GPU/CPU 路径，dense 保留 GPU 命中并重算缺失部分，不经 CPU 恢复。
6. **flush/reset**：等待 I/O、原 D2H/H2D 和 ack，释放未消费的 lease/锁，再清树、
   host pool 和目录并递增 generation。不擦盘；没有跨重启目录恢复。
7. **错误**：部分写入不发布，部分恢复不插树；错误终止推理，不伪装成 cache miss。
   在 I/O 失败时保留 host lock、GPU/CPU 页与 SSD lease；只有 close 确认 DMA 静止
   后才释放。必须先关闭 CQ runtime，再做设备级同步，避免被 persistent kernel 卡住。
8. **退出**：Engine.shutdown 请求 scheduler 关闭确认；HTTP graceful shutdown 同样等待。
   launcher 只有收到 `dma-closed.json` 才停止自有 MPS；49 盘继续保持 BaM。
   退出不恢复 nvme，缺失安全关闭确认则保留现场。进程强杀不在 Python 保证范围内。

同一部署设备仍持有独占文件锁，只协调本 adapter，不约束绕过它的其他程序。

## 前缀粒度

Radix tree 按 token 序列匹配，复用边界向下对齐 `page_size=16`；节点可跨多个 page。
请求通常保留末尾一个 token 参与计算，因此重复的 1024-token 输入命中 1008 tokens。
SSD 目录一项对应完整的 16-token 全层 K/V page；NVMe 的 4KiB 对齐是物理 I/O 约束，
不是 token 前缀匹配粒度。8GB host cache 和 SSD 容量不是同一个概念。

## 磁盘范围与 MPS

唯一目标：`0000:49:00.0` / `PHAO235601Q31P9EGN`，namespace 1，1920383410176 bytes。
禁止更换 `0000:c9:00.0`（系统盘）、`0000:cb:00.0`、`0000:cc:00.0`。
脚本使用已审阅的 root-owned `granulekv-bam-g202` 助手，仅切这一块盘。

`granulekv-local.example.json` 中的 offset/bytes 故意为 null。
必须先明确这块盘上的可覆盖区域及备份方案，再填写：

```text
/home/xhk/llm-inference/granulekv-local.json
  bdf / serial：固定身份
  ssd_offset：区域起点（bytes，4KiB 对齐）
  ssd_bytes：区域大小（bytes，4KiB 对齐）
```

未配置时启动脚本在任何驱动操作前退出。配置同时约束 Python slot 分配和 native descriptor 边界。
这不是额外的算法开关，而是机器部署事实；没有预置默认可写区域。
Qwen2.5-7B FP16 的每个 16-token KV page 为 917504 bytes；1K 前缀约 56MiB，
8GiB 区域约容纳 9362 页（149792 tokens），可作为后续讨论的区域大小，**当前未分配该区域**。

GranuleKV 模式启动同用户、GPU0 专属目录的 MPS，使用 `io_active` CQ service 生命周期；
只停止自己启动且无剩余客户端的 MPS。运行期间不能另开未受协调的 BaM 程序。

按用户 2026-11-29 的要求，49 盘在实验间保持 BaM；仅用户要求恢复，或具体基线确实需要
Linux nvme 块设备时恢复。当前 native 基线只使用 GPU/CPU HiCache，不访问该 SSD，
因此不需要为运行 native 切回驱动。保留驱动不代表保留 CQ、DMA mapping、GPU allocation 或 MPS；
每次仍须正常关闭这些运行时资源。本规则不安装开机自动绑定服务。
快捷切换流程见 GranuleKV 的 `.agents/skills/granulekv-bam-bringup/references/g202-driver-policy.md`。

## 文件关系与编译

- SGLang editable installation 指向 `/home/xhk/llm-inference/sglang/python/sglang`。
- GranuleKV 源码由 launcher 的进程级 `PYTHONPATH` 指向 `../GranuleKV/gids_module`。
- `granulekv/io.py` 加载本仓库 `gids_module/build/granulekv_native/granulekv_native.so`。
- 这里没有新增跨仓库源码软链，也没有把 adapter 复制进另一个 Python 环境。
- GranuleKV 专用 KV allocation 的 backing 向上补齐到 64KiB；Tensor shape、token 容量和 NHD 排列不变。
  native 仍用原 `torch.zeros` 路径。

修改前检查点中的 GranuleKV C++/CUDA 扩展已重编译；本轮仅改 SGLang Python，无需重新编译 BaM 或 native 扩展。仅更换 nvme/BaM 绑定本身不要求每次重编译。
改动 `direct_kv_io.cu`、控制器头文件或 Python ABI/CUDA toolkit 时需要重新构建 native 扩展。
内核 module 本轮没有重新替换；仍用已审阅的 root-owned 模块快照。
不要把 gcc13 的 SGLang JIT 配置误当作 BaM 模块构建配置；本机 native 构建使用 gcc12 和 conda CUDA13，
CUDA runtime 必须链接该 toolkit 的 `lib/libcudart_static.a`。

## 复测

CPU 合约和失败注入测试（不打开 SSD、不初始化 CUDA）：

```bash
/home/xhk/miniconda3/envs/sglang-strata-a40/bin/python -m pytest -q \
  test/registered/unit/mem_cache/test_granulekv_adapter.py \
  test/registered/unit/mem_cache/test_unified_cache_linker.py \
  test/registered/unit/mem_cache/test_granulekv_mixed.py
```

真实模型 + 内存 I/O 替身（仅在 GPU0 空闲时执行）：

```bash
source /home/xhk/llm-inference/experiments/strata_a40_20261128_071856/env.sh
/home/xhk/miniconda3/envs/sglang-strata-a40/bin/python \
  test/manual/granulekv/run_mock_correctness.py
```

该手动测试默认复用阶段 A 的 1K 输入，自动创建新结果目录；可用 `GRANULEKV_TEST_INPUTS`
指定同格式输入文件、`GRANULEKV_TEST_RUN` 指定全新目录。
`GRANULEKV_TEST_TOKENS=4096|8192` 用于较长前缀，`GRANULEKV_TEST_NATIVE=1` 运行原生对照。
这些变量仅属于手动测试工具，不是生产启动开关。测试替身只在测试进程注入，生产启动不提供替身或静默回退。

首版只支持单 GPU、TP=PP=CP=1、普通完整注意力 MHA、稳定 NHD KV allocation、Python TreeCore。
不支持 MLA/DSA、SWA/Mamba、量化 KV、session、speculation、PD 分离或多 GPU。
后续 2P2D/TP=2 需要单独设计跨 rank 目录一致性、完成归约、GPU 注册和通信路径。

请求级 SSD→GPU 同步 Sparse 过渡进度、真实模型验收与未完成项见
[GRANULEKV_SPARSE_TRANSITION.md](GRANULEKV_SPARSE_TRANSITION.md)。生产 mix 尚未切换。
