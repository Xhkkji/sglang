# g202：SGLang / GranuleKV 双链路

两个仓库都在 `xhk/GranuleKV-sglang-cache-linker` 分支；本次没有 commit 或 push。
启动入口只有一个模式参数，默认 `native`：

```bash
cd /home/xhk/llm-inference/sglang
./scripts/run_cache_backend.sh native
# 完成下述可写区域配置后才能启动：
./scripts/run_cache_backend.sh granulekv
```

脚本固定使用 xhk 的 `sglang-strata-a40` conda Python、GPU0、Qwen2.5-7B-Instruct；
检查 GPU 和 30000 端口空闲，不停止已有进程。日志、命令和仓库 HEAD 放在
`/home/xhk/llm-inference/experiments/cache_<mode>_<时间>/`。时间采用 Asia/Shanghai。

## 当前验证边界

- native：真实模型重新计算、GPU 命中、CPU HiCache 恢复通过；KV 恢复逐位相等，输出 token 相等，logits 满足预设容差。
- GranuleKV adapter：真实模型 + **内存 I/O 替身**完成回写、GPU 驱逐/NaN 污染、回读；同样检查 KV、logits 和输出。
- 真实 SSD：Qwen 形状的 SGLang KV pool 共 56 个 GPU allocation 注册成功；两次各 32KiB 的 READ 与先前只读备份一致；drain/close 通过。
- **尚未做真实 SSD WRITE 或模型 SSD 回写闭环；不能据此宣称端到端 SSD 复现或性能收益。**
- NVMe 错误状态解析、地址边界和 CPU 注入失败路径已有测试；真实控制器故障/断电/进程 SIGKILL 未验证。

详细结果：`/home/xhk/llm-inference/experiments/sglang_granulekv_20261129_041608/`。

## native 基线与新链路

native 使用原来的 HiCache：FP16、context=16384、max-total-tokens=20000、page=16、
max-running-requests=2、mem-fraction=0.80、seed=42；CPU HiCache 8GiB、write_through、
kernel、page_first。native 不导入 GranuleKV 扩展，不启动 MPS，不更换 SSD 驱动。

```text
native:
Scheduler → UnifiedRadixCache → 原 CacheController / HiCache
          → GPU ↔ CPU host pool（原 SGLang 链路）

granulekv:
Scheduler → UnifiedRadixCache → UnifiedCacheLinkerWrapper
          → GranuleKVLinker → BlockStore + Layout
          → 单个 I/O 工作线程 → granulekv.io.GranuleKVIO
          → granulekv_native.so → BaM libnvm → 指定 SSD
```

adapter 直接对 SGLang GPU KV pool 做 I/O，不复制出第二套 GPU KV pool，也不串接 CPU HiCache。
SGLang 负责前缀匹配、GPU 分配/淘汰、请求和树节点锁；adapter 负责会话内 SSD 页目录、
slot/LRU、查询占用、地址转换、完成发布；GranuleKV 只接受地址/长度/操作并管理 NVMe I/O。

## 生命周期

1. **写回**：树节点持锁 → 预留 SSD slot（pending 不可命中）→ CUDA event 等待 KV 生产完成 →
   分层提交 K/V descriptor → 所有层完成后目录才发布有效页 → FIFO offload ack 释放树锁。
2. **回读**：前缀哈希查目录并占用 slot → SGLang 分配 GPU 页、插入树并持锁 →
   `start_layer_wise_loading()` → 分层 READ → 对应层确认完成后允许 forward 使用 →
   全部完成释放 SSD 查询占用，再由 scheduler 消费 ack 释放树锁。
3. **CUDA Graph**：捕获的图绕过 Python KV getter；回放前等待本批全部层完成。
   普通 eager forward 使用逐层等待。目前不能将图回放路径描述为实现了 I/O/计算逐层重叠。
4. **取消/正常结束**：未采用的 lookup 占用会释放；已插入树的回读不提前释放 GPU 页，继续 drain 到完成。
5. **淘汰**：SSD 仅淘汰无占用的有效页；树上的历史 external 标记不作为命中真值。
   后续触摸会重新检查回写，避免 SSD 淘汰后永远无法再次缓存。
6. **flush/reset**：等待 I/O 队列完成，清目录和计数器，wrapper 释放未消费的树锁。
   不擦盘；旧字节因为会话目录丢弃而不可寻址。没有跨进程重启恢复目录。
7. **错误**：失败页不发布成功；读取错误传递到 forward，拒绝使用旧 KV。
   关闭先 drain；失败时 native 尝试禁用这一块控制器并确认 RDY=0 后才解除 DMA 映射。
   若不能确认安全，保留资源引用并报错，不把失败伪装成 cache miss。
8. **退出**：HTTP graceful shutdown 等待 scheduler 收尾；Engine.shutdown 先请求 I/O 关闭确认。
   launcher 只有收到本次 `dma-closed.json` 才停止自有 MPS；49 盘保持 BaM 绑定，不在每次结束时恢复 nvme。
   缺失确认时保留现场并报错。强杀进程/系统崩溃无法靠 Python 保证 DMA 生命周期，需人工诊断。

adapter 对同一部署设备持有独占文件锁；该锁只协调使用本 adapter 的进程，不约束绕过它的其他 BaM 程序。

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

本次 GranuleKV C++/CUDA 扩展已重编译；仅更换 nvme/BaM 绑定本身不要求每次重编译。
改动 `direct_kv_io.cu`、控制器头文件或 Python ABI/CUDA toolkit 时需要重新构建 native 扩展。
内核 module 本轮没有重新替换；仍用已审阅的 root-owned 模块快照。
不要把 gcc13 的 SGLang JIT 配置误当作 BaM 模块构建配置；本机 native 构建使用 gcc12 和 conda CUDA13，
CUDA runtime 必须链接该 toolkit 的 `lib/libcudart_static.a`。

## 复测

CPU 合约和失败注入测试（不打开 SSD、不初始化 CUDA）：

```bash
/home/xhk/miniconda3/envs/sglang-strata-a40/bin/python -m pytest -q \
  test/registered/unit/mem_cache/test_granulekv_adapter.py \
  test/registered/unit/mem_cache/test_unified_cache_linker.py
```

真实模型 + 内存 I/O 替身（仅在 GPU0 空闲时执行）：

```bash
source /home/xhk/llm-inference/experiments/strata_a40_20261128_071856/env.sh
/home/xhk/miniconda3/envs/sglang-strata-a40/bin/python \
  test/manual/granulekv/run_mock_correctness.py
```

该手动测试默认复用阶段 A 的 1K 输入，自动创建新结果目录；可用 `GRANULEKV_TEST_INPUTS`
指定同格式输入文件、`GRANULEKV_TEST_RUN` 指定全新目录。测试替身只在测试进程注入，生产启动不提供替身或静默回退。

首版只支持单 GPU、TP=PP=CP=1、普通完整注意力 MHA、稳定 NHD KV allocation、Python TreeCore。
不支持 MLA/DSA、SWA/Mamba、量化 KV、session、speculation、CPU HiCache 并用、PD 分离或多 GPU。
后续 2P2D/TP=2 需要单独设计跨 rank 目录一致性、完成归约、GPU 注册和通信路径。
