# 单卡 7B 复现

先按 [共享指南](../../../GRANULEKV_QUICKSTART.md) 准备个人环境和实际设备授权。合作配对为 SGLang `xhk/sglang-main` 与 GranuleKV `main`。默认 Mix 保持原有补集策略，显式单卡实验见[交接手册第 6 节](../../../GRANULEKV_HANDOFF.md)。A40、Qwen2.5-7B-Instruct、FP16、page16、FlashInfer eager，固定输入实验与 LooGLE 使用原生 overlap。

## 固定输入

```bash
bash scripts/run_cache_backend.sh granulekv --policy mix --task compare --tokens 1024 --output 18 --dry-run
bash scripts/run_cache_backend.sh granulekv --policy mix --task compare --tokens 1024 --output 18
bash scripts/run_cache_backend.sh granulekv --policy dense --task compare --tokens 1024 --output 18
bash scripts/run_cache_backend.sh granulekv --policy dense --task compare --dense-streaming --tokens 1024 --output 18
```

`GKV_GPU` 必须指向空闲 GPU。固定输入 `GKV_INPUTS` 由材料维护人提供，使用 input_ids 和 token_sha256 字段。默认 Mix 读上限为 32 KiB。先完成原生 Prefill，写回完整页并排空。冷恢复前清空 GPU、CPU 驻留，热恢复仅清 GPU。串行 B1 两次之间保留缓存，与实际 B2 同批比较。查看 result.json 中每次采样的耗时和输出。不要把分层 Dense 与常驻 Dense 混为同一口径。

## 多文档 HTTP

```bash
bash scripts/run_cache_backend.sh granulekv --policy mix --task loogle --tp 1 --data "$GKV_LOOGLE_TP1_DATA"
```

12 篇文档，使用 7B tokenizer 和聊天模板，验证完整问题共同前缀。按 16 token 对齐并为 Extend 留下至少一个 token。共 16255 个逻辑页、16233 个物理页。三组各 4 篇，每篇 2 个请求。预热与校准后，按固定轨迹运行两档速率，各 24 个请求，每请求 32 输出。正式阶段 CPU 预算 8 GiB，GPU 40048 token 槽，每层 Sparse 2135 页。

确认 result.json 为 PASS、dma-closed.json 已关闭、私有 MPS 已退出。summary.json 含吞吐、首 token 时延、token 间隔和读放大。原始组结果和 daemon 日志可核对逻辑读与物理传输。该实验只测已登记的文档，不能外推到所有开放输入。

不运行前缀构建。持久化索引缺失、用户无权访问或摘要不符时联系部署维护人。禁止重用任何旧裸盘地址。
