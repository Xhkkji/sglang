# TP2 Mix 实际描述符采集

仅在 g202 的独立 IO 工作区执行，先核对 49 盘租约、持久前缀清单、两张卡的 UUID 和空闲状态。使用 sglang-strata-a40 环境，从 sglang-io-opt 根目录运行。并列的 GranuleKV-io-opt 必须单独构建用户态扩展，启动时会记录实际导入路径。保留既有 7B 前缀，实验将覆盖两个 rank 各自的 14 GiB 临时区中的模型数据。

```bash
export GRANULEKV_TP_GATE_OVERLAP=1 GRANULEKV_TP_IO_TRACE=1
export PYTHONPATH="$PWD/python:$PWD/../GranuleKV-io-opt/gids_module"
export SGLANG_GRANULEKV_ROOT="$(realpath ../GranuleKV-io-opt)"
t=test/manual/granulekv
GRANULEKV_TP_GATE_TOKENS=8192,34816 GRANULEKV_TP_GATE_OUTPUT=4 python "$t/run_multigpu_model_gate.py" --run "$SHORT"
python "$t/analyze_io_trace.py" "$SHORT"
GRANULEKV_TP_GATE_TOKENS=131072 GRANULEKV_TP_GATE_OUTPUT=32 python "$t/run_multigpu_model_gate.py" --run "$LONG"
python "$t/analyze_io_trace.py" "$LONG"
```

SHORT 和 LONG 各使用全新绝对目录。运行完成必须检查两 rank 的 runtime-closed、owner-closed 和 result.json。每个长度先生成完整前缀，随后执行关闭记录的冷 B2、开启记录的冷 B1、冷 B2 和 CPU 热 B2，核对输出、IO 字节和工作集。采集会影响执行时间，不作性能测量。

每个 npy 文件是一笔原始逻辑提交，文件名包括输入长度、场景、rank、进程内序号和提交类型，保留元素顺序。prefetch 对应可推测的四层读取，demand 对应实际缺页，write 为 CPU 写回。字段 ssd 是 rank 内字节偏移，以 1,572,864 取商得到 slot，余量以 32,768 取商得到层，剩余的 0 或 16,384 指示 K/V。region 和 offset 为注册区编号及区内偏移，gpu 区分目标。没有记录原始指针、KV 或提示词正文。

analysis.json 以长度、rank、场景、操作、目标及假设分组。original 保留顺序，slot 仅在该次提交内按地址排序。direct 要求区内偏移同步连续，prp 假设可映射同类离散内存段。上限取 32、64、128 KiB。分析不跨提交、slot、目标或地址空洞。merged_byte_fraction 统计属于多片段命令的有效字节占比，command_reduction 统计减少的命令比例。无对应提交的操作不生成条目。候选只用于离线分析，不向设备提交。
