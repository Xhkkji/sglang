# 持续预取与 vLLM 性能对齐（2026-12-07）

起点SGLang ba4195a729、GranuleKV 8fe6588，集成分支保持
`xhk/GranuleKV-sglang-cache-linker`。参考vLLM 82816c75c的
`Worker._prefetch_next_layer_one`与`_reserve_gpu_slots(prediction=True)`。
本轮fetch后upstream/main d98460b246，新增DSA/KDA/Mamba等提交没有对应的
GranuleKV逐层预取修复，不整体升级或更改原生Strata/Dense路径。

## 问题与最小修正

此前把初次SSD mixed的window union复用到每一步H2D，每一层都搬入四层预测
并集，且预测可以调用实际需求的淘汰逻辑。128K B2 H2D因此约31.5GiB，旧vLLM
约3.27GiB。独立真实SSD诊断见`experiments/mix_perf_audit_20261207/AUDIT.md`。

首次SSD读取仍使用窗口并集/CPU补集；完成backing后按各层自己的预测先过滤
GPU命中、pending和无host backing的页，只用空闲槽与预测余量，绝不预测淘汰。
实际选块、预算、LRU、Attention、完成票据与请求生命周期不变。H2D继续复用
原生L2TransferEngine；不强套HiCache整层就绪语义，不修改GranuleKV异步协议。

## 预取阶段验证

- 381项CPU回归通过；补充验证按层候选、无空闲时不淘汰、pending/缺host跳过。
- `mix_layer_prediction_gate_20261207`：1K/8K真实SSD、输出18、冷B1/B2热B2，
  不同尾部对独立请求一致，9576次逐层FP32检查和SSD回读通过，正常DMA关闭。
- `mix_layer_prediction_128k_20261207`：128K/512，Qwen2.5-7B FP16/A40/TP1、
  page16/budget32/window4/lead1、GPU2135页/层、CPU32776页，原生overlap、eager。
  B1冷/热121.10/99.27秒，B2冷/热186.39/164.49秒；四组完整输出与修正前逐token
  一致。正常DMA关闭，计时含Engine输出与drain，无数值oracle/profiler。

旧vLLM V100S B2冷/热251.002/259.964秒，当前相同实验参数已更快，但硬件和
引擎不同，这只是系统实测比较，不是同硬件算法加速比。最终CPU优化后的成绩另列。
