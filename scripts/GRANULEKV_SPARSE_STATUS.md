# GPU_CPU Sparse 接入状态（2026-12-01）

**状态：部分实现，停在请求/物理页表接口审查；不是可运行的 Sparse Mix。**

本轮按用户要求遇到重大接口问题暂停，不以修改 native 基线、虚假地址、
全量恢复后再选块，或关闭 radix cache 的办法强行接通。
生产 `granulekv --policy mix` 仍为此前固定层混合恢复，未改其含义。
Dense 请求结束闭环已在 2026-12-01 完成真实 SSD 模型验收（`f7bfca428f`）；
Sparse 的模型验收尚未开始。没有新增生产开关。

## 已实现但未接入模型调用链

代码位于 `python/sglang/srt/mem_cache/storage/granulekv/`：

- `sparse_policy.py`：单 Query 的完整页 K min/max 摘要、GQA 每头预算选块、
  稳定排序后取并集、初始/近期页、未满历史页和当前页，以及上次实际选集反馈。
  默认 page16 / budget32 / window4 / lead1。摘要缺失报错，不使用 tail-only
  或 Dense 作为隐式替代。window/lead 是待接调度配置，尚无预取执行器。
  参考 vLLM GPU_CPU `82816c75` 的 SolidAttention-style 语义，不声明等同论文。
- `sparse_residency.py`：单层有限 GPU 槽目录；共享页与请求私有页的 owner/generation；
  分离 CPU/GPU/SSD 有效性；传输/Attention completion ticket；逐 token append、
  D2H 完成后才允许复用、CPU→SSD 完整页发布、取消私有尾页、故障隔离。
  这是调度线程调用的状态机，不是已连接的 CUDA event/HiCache 分配器。
- `sparse_io.py`：按页、按层生成 CPU/GPU 混合 READ，复用现有 Layout，整批
  校验后才能提交，拒绝重复目标及范围错误。runtime 新增 `read_sparse_async`，
  使用既有 SSD lease 和工作线程；等待调用者提供的目标 fence 后执行。
  返回完成只表示该批目标有效，不发布完整 radix 前缀。
- `test_granulekv_sparse.py`：31 项 CPU 测试。包括独立标量选块参考、
  不同 head 选集并集、稳定 tie、模拟完整页写回/恢复的逐字节检查、
  有限槽连续回收、错误 generation、取消及在途 I/O 保护。

原有 80 项测试加新增 31 项共 **111 passed**。
日志：`../../experiments/granulekv_sparse_offline_20261201/unit-tests.log`。
初次回归未 source 现有实验环境，系统旧 C++ 编译器不能识别 `-std=c++20`；
使用既有环境指定的 gcc/g++-13 后通过，没有改编译要求或测试容差。

## 暂停原因：逻辑历史与物理驻留尚未形成完整的引擎接口

本轮核查发现不能只在 coordinator 的 restore 或 Attention 前后加钩子：

| 位置 | 现有约定 | Sparse 必须解决的区别 |
| --- | --- | --- |
| `managers/schedule_policy.py` 的 `add_one_req` | `len(req.prefix_indices)` 决定前缀、待算 token 和准入预算 | 逻辑历史长度、驻留槽容量和待算长度不能混算 |
| `mem_cache/allocation.py` 的 `alloc_for_extend` / `write_cache_indices` | prefix 长度就是实际索引向量长度，按该长度读取向量 | 部分驻留不能作为完整前缀写入公共表 |
| `alloc_for_decode` | 从公共 `req_to_token` 取最后物理位置，再延长页 | 每层的当前页位置和回收代次可能不同 |
| `layers/attention/flashinfer_backend.py` | 全部层从同一请求索引表推导完整 KV 访问 | 需要逐层且按实际选集构造的专用页表 |
| `unified_radix_cache.py` 的 unfinished/finished cache | 请求行可直接插入完整 GPU radix 节点，再按 token 范围释放 | Sparse 部分驻留不能这样插树或释放 |

已用真实 `write_cache_indices` 的 CPU 分支做最小契约测试：逻辑前缀32 token、
物理驻留16 token 时写表因长度不匹配失败。测试没有调用 GPU kernel。
若只改前缀长度却仍调用原 GPU writer，其读取长度会超出短索引向量；
填假索引又会把无效 KV 暴露给 Attention/释放逻辑。两种做法均未采用。

检查过现有 HiSparse：`arg_groups/hisparse_hook.py` 限制为 DSA/DeepSeek V4，
并要求 `disable_radix_cache`；其池和 allocator 面向 DSA/MLA，不能直接替代
本轮要求的 Qwen GQA、普通 NHD MHA、HiCache 和前缀复用链路。

这属于用户约定的“大问题先停”节点。原计划中的逻辑/物理分离仍需落实为
同时覆盖准入、分配、逐层 Attention、缓存发布和释放的引擎接口，不能将
现有这些辅助模块通过零散分支强行串联后声称生命周期完成。

## 尚未完成

1. 专用请求状态、逻辑历史长度与有界物理槽的引擎衔接，及共享 HiCache host lease。
2. FlashInfer Sparse Attention 适配和单 token Extend/Decode 接入；
   全 Prefill 到 Sparse 的交接；window4/lead1 的预测、实际纠错及 CUDA fence。
3. Mix 的全层结束写回和取消排空串联；不能使用 Dense 的完整 GPU 节点假设。
4. 模型级独立参考、选集回放、1K/8K B1/B2 冷/热与512输出的完整验收脚本和执行。
5. 对应阶段的中文 commit/push。工作区部分实现未提交、未推送。

## 2026-12-02 阶段 0 复验

使用 xhk 的 `sglang-strata-a40` 环境并 source 既有 A40 `env.sh`，运行：

```bash
python -m pytest -q test/registered/unit/mem_cache/test_granulekv*.py
```

结果：**104 passed**。这是本次选定测试集合的数量，前述 111 是历史运行的
更大集合，不混作同一次结果。包含 Sparse 的 31 项离线测试；无 GPU 模型运行、
无原始 SSD I/O、无驱动操作。新增 runtime 方法没有生产调用者，原有 Dense 和
固定层 mix 的恢复入口未改。此次只提交已复验的辅助模块检查点，不宣称动态
GPU_CPU Mix 可用。后续按逻辑/物理接口、同步 Sparse、动态 Mix、Strata 调度
逐阶段验收后提交；生产 mix 只能在完整验收后切换语义。

## 机器和分支

- SGLang/GranuleKV 均为 `xhk/GranuleKV-sglang-cache-linker`，Dense 已提交并推送。
- GranuleKV 仓库干净，核心无改动；vLLM GPU_CPU 仓库仅只读参考。
- 使用 xhk 的 `sglang-strata-a40`；本轮无 GPU kernel/模型运行，无 MPS 操作。
  GPU0 其他任务反复占用，未终止或影响任何现有进程。
- 49（序列号 PHAO235601Q31P9EGN）仍绑定 BaM；c9/cb/cc 仍为 nvme。
  本轮没有 raw SSD READ/WRITE、驱动切换、sudo 操作或数据清理。
- 后续真实 I/O 仍只允许审核后的 `[4096, 2147487744)`，没有扩大范围。
