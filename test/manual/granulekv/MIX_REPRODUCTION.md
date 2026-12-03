# GPU_CPU Mix 复现进度（2026-12-03）

目标：对齐 vLLM `82816c75c` 与交接 release 的两阶段实验，至 32K。
仅在 `xhk/GranuleKV-sglang-cache-linker` 修改，阶段验收后中文提交、推送。
GranuleKV 核心不改；仅真实 49 盘的已批准 2 GiB，不用模拟 SSD 验收。

## 已验证：准备边界

`scripts/bench_granulekv_mix.py --run <新目录> --stage populate` 使用正式
factory、Engine 和 scheduler RPC。原生 Prefill 期间不申请 Sparse 工作集；
完整历史页经 CPU 写入 SSD，提交后只保留页身份、摘要和校验值。
`cold` 清除 GPU/CPU KV 并保留 SSD 目录；`verify` 从真实 SSD 读回，逐层
比较完整 K/V SHA256，然后释放诊断缓冲。普通 flush 仍清除目录。

真实证据：`../experiments/mix_populate_real_20261203_v2/`。
Qwen2.5-7B-Instruct FP16，A40 GPU0，page16，1K/8K，原生 chunk1024。
分别验证 64/512 页；清缓存后 GPU 40048 slots、host 139520 slots 全部归还；
Sparse 预留为 0，逐层读回通过，DMA 关闭、MPS 停止，49 保持 BaM。
126 项 Sparse CPU 测试通过。v1 因客户端收到输出时 native HiCache 尚未
完成退出确认而停止；v2 仅在客户端等待原生 idle 门禁，没有放宽门禁。

这个检查点只完成准备/清驻留/读回，不宣称正式 Sparse 恢复完成，也不提供
有效性能数据。默认既有 Mix 暂保留，实验 cold 状态拒绝未接入的正式恢复，
不会悄悄退回完整 Prefill。

## 后续依次完成

1. 共享 SSD/CPU/GPU 历史引用、私有尾页、原生尾部规则下的 Sparse Extend。
2. window4/lead1 的预测并集→GPU、历史补集→CPU，真实 Q 纠错；替换奇偶层。
3. B2 每层一次批量 Attention；不再两个 B1 拼接。
4. 真实 1K/8K 门禁，再用冻结正文完成32K/512、B1/B2、cold/hot。
5. 计时排除 populate/warmup/oracle，包含必要写回排空；保留 Strata 策略接口。

128K 不在本轮；不扩大 SSD 范围、不整体升级 SGLang、不改原生基线策略。

## 已验证：共享前缀恢复与尾部 Extend

`--stage restore --tokens 1024 8192 --output 2 --validate` 的真实证据在
`../experiments/mix_shared_restore_real_20261203_v3/`：B1/B2 共336次层级
FP32因果Attention参考、40437页独立真实SSD读取与实际GPU历史字节比较通过。
各输入B1/B2输出一致；正式恢复每请求只重算16-token尾部，不完整Prefill。
历史SSD/CPU身份及逐层GPU副本共享，私有尾部隔离；GPU池2135页，空闲仍
保留时计入原生总量守恒检查，未禁用泄漏检查。1K/18 B1/B2也已通过v2。
正常退出DMA关闭、自有MPS停止、49保持BaM。共享引用取消/回收另有CPU测试。

此阶段先用真实SSD→GPU纠错验证共享目录；窗口CPU补集和批量Attention仍未
接入，因此不是完整Mix性能验收，不得把本轮计时作为性能。
