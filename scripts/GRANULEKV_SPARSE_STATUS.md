# GPU_CPU Sparse 接入状态（更新于 2026-12-03）

## 最新：固定层GPU_CPU Sparse已接入正式mix并通过验收

层窗口预取的1K/8K真实SSD门禁已通过；固定层GPU_CPU的1K真实盘、8K共享池
模拟SSD和默认预算32的HTTP 8K/512已通过。CPU作为缓存/H2D源，Attention在GPU。
生产factory的dense/mix互斥装配及launcher参数已验证；真实49盘
Mix 8K压力门禁B1/B2及正式factory默认32的1K完整生命周期均通过。详见[固定层Mix记录](GRANULEKV_MIXED_RESTORE.md)。

下文均为较早检查点，不能用历史“未实现”判断当前代码。动态CPU容量裁剪、
Strata带宽调度和性能复现仍未完成，未声称完整原GPU_CPU/Strata复现已经结束。


## 最新：请求级同步 Sparse 的真实模型/SSD 过渡验收通过

2026-12-03：真实Qwen2.5-7B的28层Prefill交接、持续Sparse Decode、同步
SSD→GPU补取、CPU整页写回及请求生命周期已接通。模拟SSD全块路径1K/32
B1/B2输出token与原生完全一致；真实49盘1K/32和8K/512的B1/B2均通过。
8K门禁完成42,924次请求层执行，1,629个写回整页读回逐字节一致；严格内存
检查、CPU/GPU/SSD回收、DMA关闭与自有MPS退出均通过。CPU回归163项通过。

生产native/Dense/固定层mix不变，动态Mix仍不启用。GranuleKV核心没有修改。
下一步回到原计划的层级预测预取、GPU/CPU混合目的地与CPU缓存/H2D（Attention仍在GPU），再融入Strata。
详细链路、限制、数值容差与证据见[同步过渡验收](GRANULEKV_SPARSE_TRANSITION.md)。
以下为历史检查点；其中“尚未接入”等状态以本节为准。

## 历史：独立 Sparse backend 单层模型回放通过

2026-12-03 新增未注册生产的 GranuleKV 专用 eager B1 backend 原型；复用已有
同步执行器，隔离 metadata 初始化与逐层 forward。149 项 CPU 回归通过；
Qwen2.5-7B 第 27 层的 8 个独立 CPU/GPU 池回放场景通过。Sparse 在本次
原生 Attention 之前自己恢复历史与写入新 KV，原生页表和检查范围内 KV 不变。
没有 SSD 操作，没有改变 native/Dense/固定层 mix。
详见 [单层 backend 验收边界](GRANULEKV_SPARSE_BACKEND.md)。
下一项是整请求多层生命周期及 Prefill 交接，之后再接 scheduler 准入；
完整模型 Sparse serving、动态 mix 和 Strata 预取仍未验收。

## 2026-12-02：同步执行器真实盘检查点通过；准入契约已建立

独立同步执行器完成真实 GPU/HiCache/SSD 取块、追加、Attention、D2H 和全层
CPU 写回闭环。137 项 CPU 回归通过；模拟与真实 49 盘各 32 个层步骤通过，
每层仅 10 个 GPU 页槽，CPU/GPU 租约全部回收，自有 MPS 已停止。已新增
namespace-safe 持久化 key 和专用 `SparseAdmissionController`，CPU 回归 140 项通过，
模拟执行器复验通过。准入控制器尚未接 scheduler 或真实 pool，暂不宣称服务门禁生效。
用户确认容量不足时等待、单请求超限时拒绝，已接纳 Sparse 请求不做原生撤回重算。
详见 [同步执行器验收及撤回差异](GRANULEKV_SPARSE_EXECUTION.md)。
完整 Sparse 模型 serving 和动态 Mix 仍未验收，原开关与生产行为不变。

## 当前检查点：阶段 1 基础契约完成，生产接线待推进

- 多 Query 选块、原生页租约、逐层映射、请求 step/generation、Attention 适配
  已完成基础验证；1K/8K 模型门禁的源码哈希与依赖修复验收时完全一致。
- 新增 SparseHostLease：借用 HiCache host 页时，在 host 锁内将数据复制到
  请求独占的 lease 页，复制完成即释放树节点锁；多个请求可安全复用同一
  HiCache 前缀而不共享 lease 页。关闭时固定检查全部层的引用，取消后仍有
  在途目标则拒绝释放。
- CPU 134 项通过；既有 GPU 契约及 Qwen 1K/8K 模型数值验证通过。
  模型门禁仍以 native resident KV 为源，不代表 Sparse SSD serving 可用。
- 下一步同步执行器串接选块、恢复、追加、Attention、D2H 和回收，之后再接
  scheduler 的准入/分配/缓存发布。生产 mix 保持固定层混合直到完整验收。
- Strata 接口边界：复用 L2TransferEngine 的逐层搬运与 CUDA completion；
  不把 Sparse 部分选集发布为原生 LayerDoneCounter 的完整层或完整 radix 前缀。
  选块与预取调度分离；请求/步骤/层的完成代次由 Sparse 生命周期持有。

证据：`../../experiments/sparse_stage1_20261202/result.json`。
以下小节保留历史诊断过程，旧的“未验证/阻塞”描述以本节当前状态为准。


## 2026-12-02：FlashInfer 独立修复已验收

已将上游 #4401 完整回移到私有依赖副本，保留原 conda 安装。
原失败张量不缩放回放、上游 24 项回归、1K/8K 模型内数值门禁均通过；
1K/32/B1 native 与模拟 Dense 冷/热恢复对照也通过。
详见 [依赖验收记录](dependencies/flashinfer-4401/README.md)。
下文的数值失败为历史记录，当前该阻塞已解除；Sparse 完整取块/回收/serving
接线仍未完成，本轮未提交这些接线代码，生产 Mix 仍为固定层混合。

## 2026-12-02：数值失败已定位，尚未应用依赖修复

用户要求定位后，增加模型门禁失败时的三路输出和引用页取证。在GPU1确认
layer27/head10、13 的 native 与 CompactAttention 输出逐元素完全一致；
共同偏离FP32参考，最大差5.07421875。根因是本机 FlashInfer 0.6.18 FA2
把在线softmax最大值初始化为有限的-50000，实际QK整行低于该值时输出全零。
真实张量等价缩放回放和恒定V最小用例均确认该边界；没有放宽容差。
上游已有完整修复 PR #4401，提交 `d7f2c64647585b641590e309c75974519dea17db`；
本机依赖尚未修改/重编译，因此不能把原模型门禁标为通过。

取证：`../../experiments/granulekv_sparse_diagnosis_20261202_gpu1/README.md`。
仍未push本轮未验收的Sparse实现；GranuleKV核心、原生链路和SSD驱动未改。

## 2026-12-02：用户确认多 Query Extend 后的进度（未提交）

按用户确认，不修改原生前缀匹配/page16 分块，在 GranuleKV Sparse 模块内增加：

- 多 Query chunk envelope 评分（沿 Query 维 max 后每 head top-k）、完整当前页集合；
  不用最后 Query 代替 chunk，也不把预算扩成每 Query top-k 的并集。
- 按本次真实追加跨度发布 valid_tokens，跨层完成票据隔离、实际工作集预留，
  以及不同逻辑历史/物理页映射、请求步进代次和原生分配器独占租约。
- 独立 CompactAttention 适配及 CPU/GPU/模型内测试入口；均未接入生产 factory。

验收结果：

1. `test_granulekv*.py`：**131 passed**（xhk 的 sglang-strata-a40 环境）。
2. GPU1 UUID `GPU-cfa93a9f-ec9d-4e1d-7130-4733ac28a5c4`：真实原生 MHA 池、
   原生分配器、B2、两层不同页映射、1/16/17/33 Query 和部分尾页，8 个场景通过；
   FP32 原始逻辑位置/因果遮罩参考最大绝对误差 0.000500083，原生租约全部回收。
3. Qwen2.5-7B FP16/1K 模型内测试 **失败**：全块模式的 Decode Attention 与
   FP32 参考有 256/3584 个元素超出 atol=rtol=0.002，最大绝对差 5.07421875。
   尚未完成该步的原生输出对照，不能据此归因于原生 SGLang 或 GranuleKV。

按用户约定停止后续运行；没有放宽容差，没有推送本轮未验收实现。
错误发生于测试进程使用 native resident KV 源验证新 Attention 适配时，
未启动 GranuleKV runtime、没有 SSD I/O 或驱动操作。测试进程退出后 GPU1
无计算客户端；GPU0 他人任务未操作。阶段 0 的已验收远端 `e6a8de96fb` 保持不变。

GPU 契约结果：`../../experiments/granulekv_sparse_attention_20261202_gpu1/result.json`。
模型失败现场：`../../experiments/granulekv_sparse_model_20261202_gpu1.log`。
当前卡点是模型数值门禁，阶段 1 尚未整体完成；下文是历史离线检查点说明。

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
