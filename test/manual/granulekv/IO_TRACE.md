# TP2 Mix 实际描述符采集

仅在 g202 的多卡工作区执行，先核对 49 盘租约、持久前缀清单、两张卡的 UUID 和空闲状态。使用 sglang-strata-a40 环境，从 sglang 根目录运行。相邻的 GranuleKV 目录使用同名多卡分支 `xhk/GranuleKV-sglang-multigpu`，切换分支后请重新构建用户态扩展。启动时会在 paths.json 记录导入路径，在 sglang-version.json 和 granulekv-version.json 分别记录两仓分支、提交和工作区改动，另记录 GranuleKV 扩展 SHA256。保留既有 7B 前缀，实验将覆盖两个 rank 各自 56 GiB 租约前部的临时数据，禁止覆盖末端 24 GiB 持久区。旧 14 GiB/rank 轨迹可离线分析，回放只复用相对偏移并使用新部署的地址。

```bash
export GRANULEKV_TP_GATE_OVERLAP=1 GRANULEKV_TP_IO_TRACE=1
export PYTHONPATH="$PWD/python:$PWD/../GranuleKV/gids_module"
export SGLANG_GRANULEKV_ROOT="$(realpath ../GranuleKV)"
t=test/manual/granulekv
GRANULEKV_TP_GATE_TOKENS=8192,34816 GRANULEKV_TP_GATE_OUTPUT=4 python "$t/run_multigpu_model_gate.py" --run "$SHORT"
python "$t/analyze_io_trace.py" "$SHORT"
GRANULEKV_TP_GATE_TOKENS=131072 GRANULEKV_TP_GATE_OUTPUT=32 python "$t/run_multigpu_model_gate.py" --run "$LONG"
python "$t/analyze_io_trace.py" "$LONG"
```

SHORT 和 LONG 各使用全新绝对目录。运行完成必须检查两 rank 的 runtime-closed、owner-closed 和 result.json。每个长度先生成完整前缀，随后执行关闭记录的冷 B2、开启记录的冷 B1、冷 B2 和 CPU 热 B2，核对输出、IO 字节和工作集。采集会影响执行时间，不作性能测量。

每个 npy 文件是一笔原始逻辑提交，文件名包括输入长度、场景、rank、进程内序号和提交类型，保留元素顺序。prefetch 对应可推测的四层读取，demand 对应实际缺页，write 为 CPU 写回。字段 ssd 是 rank 内字节偏移，以 1,572,864 取商得到 slot，余量以 32,768 取商得到层，剩余的 0 或 16,384 指示 K/V。region 和 offset 为注册区编号及区内偏移，gpu 区分目标。没有记录原始指针、KV 或提示词正文。

analysis.json 以长度、rank、场景、操作、目标及假设分组。original 保留顺序，slot 仅在该次提交内按地址排序。direct 要求区内偏移同步连续，prp 假设可映射同类离散内存段。上限取 32、64、128 KiB。分析不跨提交、slot、目标或地址空洞。merged_byte_fraction 统计属于多片段命令的有效字节占比，command_reduction 统计减少的命令比例。无对应提交的操作不生成条目。候选只用于离线分析，不向设备提交。

## 双卡多段读取

仅影响 TP2 GranuleKV Mix 读取。未设置 `GRANULEKV_TP_IO_MODE` 时自动配对同层 K/V，上限 32 KiB。
`16` 强制走原始描述符，`32`、`64` 分别限制上限，`auto` 放宽到 128 KiB。
每次只处理一个提交，不能跨页槽、CPU/GPU 类别或地址空洞。未协商能力的旧服务
在默认模式记录警告并保留原路径，显式请求多段读取时拒绝执行。写回不变。
旧轨迹采集固定使用 16 KiB。使用同一分支的 GranuleKV 重新构建用户态 CUDA 扩展。
复用本文件开头的工作区、环境与安全检查，确保每次运行使用新目录。

```bash
unset GRANULEKV_TP_IO_TRACE GRANULEKV_TP_IO_MODE
export GRANULEKV_TP_GATE_OVERLAP=1
GRANULEKV_TP_GATE_DIAGNOSTICS=1 GRANULEKV_TP_IO_MODE=auto \
  GRANULEKV_TP_GATE_TOKENS=8192,34816 GRANULEKV_TP_GATE_OUTPUT=4 \
  python "$t/run_multigpu_model_gate.py" --run "$DIAGNOSTIC"
GRANULEKV_TP_PERFORMANCE=1 GRANULEKV_TP_PRP_MATRIX=1 \
  GRANULEKV_TP_GATE_TOKENS=131072 GRANULEKV_TP_GATE_OUTPUT=32 \
  python "$t/run_multigpu_model_gate.py" --run "$MATRIX"
python "$t/summarize_prp_matrix.py" "$MATRIX"
GRANULEKV_TP_GATE_DIAGNOSTICS=1 GRANULEKV_TP_DEMAND_PROBE=1 \
  GRANULEKV_TP_GATE_TOKENS=8192 GRANULEKV_TP_GATE_OUTPUT=4 \
  python "$t/run_multigpu_model_gate.py" --run "$DEMAND"
```

性能矩阵在空闲、排空、清缓存边界切换模式。先核对两卡实际选页摘要，再轮转五轮，
每轮每种模式单独冷 B1、冷 B2 后清 GPU 做热 B2。TTFT 取批内较晚首 token，
TPOT 取较慢请求，服务时间含写回排空。四层上限的冷 B2 TTFT 相比 32 KiB
再降至少约 5% 才选作长测候选。128 输出仅做一轮确认，不能据此判断尾延迟。
诊断与性能互斥。缺页诊断只在独立请求中从首个窗口的两类目标同时省略第 0 页，
从而要求真实 SSD 按需补取四层 K/V。
