# 双卡 14B 复现

先完成 [共享指南](../../../GRANULEKV_QUICKSTART.md) 的环境检查。使用 SGLang `xhk/sglang-main` 与 GranuleKV `main`。双卡沿用原 Mix，不启用单卡置信度实验。需要 g202 已审核且同时空闲的 GPU 2 和 GPU 3、已准备的只读模型和完整的双 rank 持久前缀清单。单卡 LooGLE 数据目录不能当作双卡清单。

```bash
bash scripts/run_cache_backend.sh granulekv --policy mix --tp 2 --task compare --dry-run
bash scripts/run_cache_backend.sh granulekv --policy mix --tp 2 --task compare
bash scripts/run_cache_backend.sh granulekv --policy mix --tp 2 --task loogle --data "$GKV_LOOGLE_TP2_DATA"
```

- 模型为 Qwen2.5-14B-Instruct-1M，BF16、TP2、DCA、page16、chunk1024、eager 与 overlap。每张卡有自己的读写队列和地址范围，两个 rank 共享一个 SSD 控制器。
- compare 使用固定输入 128K、输出 32，对比保留缓存的两次 B1 和同时提交的 B2。包含请求交付与排空，排除 Prefill、预热与重置。检查 model-result.json 的逐请求结果和 result.json 中的关闭状态。
- loogle 只使用 READY 前缀。端口 31871，单卡 65536 token 槽，每 rank 16 GiB CPU。按 manifest 核对 12 篇已登记文档及两份 SSD 分片，冷清并完整回读后再启动 HTTP。
- 每组 4 篇，按固定轨迹和校准吞吐选择 8、16 或 32 请求的统一规模。低、高两档速率分别为标定吞吐的 50%、90%。贪心生成 32 token。标准矩阵使用 32 KiB 合并，额外对照 Auto。完整矩阵较长，不能把短程诊断解释为正式吞吐。
- 正式矩阵完成后，设置 RUN 指向结果目录，运行 `python test/manual/granulekv/loogle_summary.py "$RUN"` 核对 owner 日志与两 rank 的逻辑请求、物理命令、传输字节和响应。
- 对照 result.json、两 rank 和 owner 的 dma_closed、mps_stopped 及 libnvm 引用。缺少关闭证据时保留现场，不能继续新一轮。严禁在复现中重建或解锁持久区。
