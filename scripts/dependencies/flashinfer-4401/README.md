# FlashInfer #4401 独立回移（2026-12-02）

本机 FlashInfer 0.6.18（构建 `69ff11fc4954396d98326656dc85debd2223f637`）
使用有限的 `-50000` 初始化在线 softmax 最大值。Qwen2.5-7B 的真实 QK
可能整行低于此值，导致 Attention 错误输出零；原生与 CompactAttention 均受影响。

这里保留上游 [PR #4401](https://github.com/flashinfer-ai/flashinfer/pull/4401)
完整提交 `d7f2c64647585b641590e309c75974519dea17db` 的原始 diff。
回移全部 11 个实现文件，包含真无穷和全遮罩/空 split-KV 的 NaN 防护。
没有只改常量，没有缩放 Query，也没有放宽验证容差。

## 安装与使用

使用 xhk 的 `sglang-strata-a40` conda 环境执行一次：

```bash
cd /home/xhk/llm-inference/sglang
source /home/xhk/llm-inference/experiments/strata_a40_20261128_071856/env.sh
python scripts/dependencies/flashinfer-4401/prepare.py \
  /home/xhk/llm-inference/dependencies/flashinfer-0.6.18-4401
```

目标已存在时拒绝覆盖；本机已经完成。脚本核验原版版本、构建 SHA 和补丁 SHA，
复制安装包后应用补丁，生成逐文件哈希清单。原 conda 安装不变，无需 pip 升级。
私有副本禁用旧 AOT 缓存，并使用独立 JIT 工作目录重新编译。

`scripts/run_cache_backend.sh` / `.py` 自动校验并加载该副本，native、Dense、Mix
共用相同依赖，原有两个策略开关不变。`deployment.json` 记录依赖及清单哈希。
缺少副本或修复文件哈希变化时启动失败，不静默使用旧内核。

直接运行测试时，在原实验 env 后执行：

```bash
source scripts/dependencies/flashinfer-4401/env.sh
# 再显式设置 CUDA_VISIBLE_DEVICES 为经检查空闲的物理 GPU UUID。
python -m pytest -q scripts/dependencies/flashinfer-4401/test_upstream_regression.py
python scripts/dependencies/flashinfer-4401/replay.py \
  ../experiments/granulekv_sparse_diagnosis_20261202_gpu1/failure.pt \
  /tmp/flashinfer-4401-new-replay.json
```

`replay.py` 的输出路径须不存在；输入是本机已捕获的可信张量快照，未纳入 Git。
`env.sh` 只设置本 shell 的依赖环境。独立启动且未 source 它的旧实验仍使用原安装；
总启动入口统一使用修复版，比较性能时应同时重跑 native 与 GranuleKV。

## 验收结果与边界

本机 A40 / Qwen2.5-7B-Instruct FP16：

- 上游原函数回归 24 项通过，覆盖极端负值、遮罩、空 split-KV，包含 FP16/BF16。
- 原失败张量不改 Q/K/V/scale，split 开/关均通过原 `atol=rtol=0.002`。
  原错误 head 不再输出零。
- 1K、8K 模型内门禁通过：每组全块 252 次、稀疏选集 196 次层级检查，
  包含 B2 和多 Query Extend；4 个生成 token，保留原逐元素组合容差。
- 当前工作区 GranuleKV CPU 回归 131 项通过（其中含尚未提交的 Sparse 单测）。
- 已提交 Dense 链路的 native 与模拟 SSD 对照通过：1K 输入、32 输出、B1，
  CUDA Graph 和正常 overlap 开启；首次写回、冷/热恢复 token 精确相同，
  top8 logits 使用既有 `atol=.03/rtol=.01`，字节完整性和正常退出检查通过。

机器可读证据见 [validation.json](validation.json)，完整日志在
`/home/xhk/llm-inference/experiments/flashinfer_4401_20261202/`。
首次模型运行在数值检查后遇到测试报告 RPC 返回值假设错误；修复测试报告收集后
重新执行 1K/8K 均通过，保留第一次失败记录。

本次没有真实 SSD I/O 或驱动操作，没有重做此前 8K/512 Dense 真实盘验收，
也没有验证 Hopper 等其他架构。Sparse 模型门禁使用原生驻留 KV 验证 Attention；
完整 Sparse 的取块、回收和 serving 接线仍待完成，生产 Mix 仍是固定层混合。
本提交只交付依赖修复，不包含尚未完成的 Sparse 实现。
