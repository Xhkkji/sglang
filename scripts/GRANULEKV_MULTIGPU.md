# 独立多卡分支：接口与阶段验收

2026-12-13；分支 `xhk/GranuleKV-sglang-multigpu`，未合并原单卡分支。

已验证 GPU2/GPU3 各自通过独立 SQ/CQ 访问 SSD49，单主机 controller/Admin Queue
所有者，两卡各自 resident CQ 服务。保留混合提交、部分目的地 ready、complete 回收。
新连接器位于 `storage/granulekv/multigpu`，仅通过显式部署入口使用；原 TP1
DaemonConnector 仍是默认。新 owner 只持有一次 SSD 锁，关闭一个 rank 不关闭兄弟 rank。

rank0 批准区间 `[15032389632,30064775168)`，rank1 `[30064775168,45097160704)`。
原 256K 前缀 `[4096,15032389632)` 的权威元数据继续在原 sglang/local-prefixes。
部署、GPU UUID、rank 身份、区域范围在 IPC 分配前校验；CPU 是唯一写回源。

BF16 改动只涉及原始字节散列与 compact Attention 的 dtype 支持。FP16 散列不变。
FP16 原 FP32 oracle 门槛 atol=rtol=0.002 保留。BF16 新门槛为独立原生 FA2 对照
逐位相等（显式逻辑位置 mask、非分页输入）。24 组 B1/B2/B4 的结果全相等；相对
FP32 的旧门槛仍单独记录：4 组各有 1 个数值超限，原生 FA2 存在完全相同偏差，
不能称 BF16 通过了旧 FP16/FP32 门槛。模型级质量仍需下一阶段验证。

验收：49项CPU回归；FP16 28Q/4KV、BF16 20Q/4KV各24组单层Attention。
`test/manual/granulekv/run_multigpu_daemon_gate.py` 使用私有MPS和两个独立IPC客户端，
各rank写/读1200×4KiB，覆盖混合GPU/CPU目的地、超descriptor池refill、并发请求，
BF16原始字节完全一致。rank/owner关闭凭据齐全、MPS已停、libnvm refcnt=0。
该门禁写入各rank已批准scratch起点，不触及持久化前缀，也不切换任何驱动。

本机证据：`experiments/gkv_tp2_daemon_20261213`、
`experiments/gkv_bf16_native_contract_20261213`。
当前仅完成独立IO/IPC/Attention阶段；TP2模型、跨rank选块及生命周期仍待实现验收。
