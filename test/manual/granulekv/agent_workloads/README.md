# 多轮工作负载离线准备（2026-12-30）

面向 Qwen2.5-14B-Instruct-1M BF16 TP2。只用本地 tokenizer 和记录的消息，工具输出作为文本处理。离线工具不会启动引擎、申请 GPU、访问 NVMe 裸盘或执行语料中的代码。其他模型须先复核模板和 KV 几何。

## 直接使用 g202 共享数据

在 SGLang 实验分支根目录使用本人的工作区和已有的 Python 环境。合作者用自己的账号运行，输入目录只读。已有数据不必重新分词。

```bash
export GKV_DATASETS=/home/xhk/llm-inference/datasets
export GKV_MODEL_14B=/data/xhk/models/Qwen2.5-14B-Instruct-1M
export PYTHONPATH="$PWD/python"
export CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false
T="$PWD/test/manual/granulekv/agent_workloads"
D="$(mktemp -d "$HOME/agent-analysis.XXXXXXXX")"
python "$T/capacity.py" --datasets "$GKV_DATASETS" --model "$GKV_MODEL_14B" --output "$D/capacity.json"
python -m pytest --noconftest -q "$T/test_agent_workloads.py"
```

读取数据根目录的 README.md 和 manifest.json 核对来源。容量输出中的 schedule 是 [子集会话序号, 调用序号]，序号从零开始。width 为交错的会话数，每组轮询一次处理一个调用，组内会话结束后再进入下一组。它与模型实际 batch 大小、线上请求速率是不同的参数。

## 重新生成子集

只在独立的新输出目录中重建。要求本地 PyArrow、NumPy、Transformers、SGLang 和原版 Qwen2.5 tokenizer。原始数据相对 GKV_DATASETS 存放在 swe-smith/raw/tool-*.parquet、tau-bench/raw/gpt-4o-{airline,retail}.json 与 sharegpt/raw/ShareGPT_V3_unfiltered_cleaned_split.json。只在 raw 中放入清单中的文件。

```bash
python "$T/prepare.py" --datasets "$GKV_DATASETS" --model "$GKV_MODEL_14B" --workers 4 --output "$D/index"
python "$T/build_sets.py" --datasets "$GKV_DATASETS" --index "$D/index" --model "$GKV_MODEL_14B" --output "$D/views"
python "$T/capacity.py" --datasets "$D/views" --model "$GKV_MODEL_14B" --output "$D/rebuilt.json"
```

- prepare.py 按原始任务划分筛选和验证集，保留 Parquet 行组或 JSON 记录位置。ShareGPT 的 row 是经过固定排序和筛选后的行号。遇到无法表示的消息时计入 excluded.json。W3 的文本型工具返回仍按原始 user 角色渲染，单独标识 observation。
- build_sets.py 选取前 4～8 次连续调用，按任务去重。入选样本逐次调用聊天模板，复核提示长度、前一轮实际序列的公共 token、输出长度。输出 token 来自记录回答正文，不含停止符。数据集没有完整的在线模型入参，未补造工具定义。实际生成或模板不同须重新核对前缀。
- frozen.jsonl 保存消息和每次调用边界。回放第 i 次调用时只用 messages[:calls[i].assistant_index]，不读未来回答。agentic.json 提供原生 AgenticTraceDataset 的增量格式。原生多轮客户端会追加本次生成的回答，并简化 role/content 以外的字段，不能据此声称还原了原始工具执行或验证了真实 SSD 恢复。
- capacity.py 统计 16-token 完整逻辑页及生成增量，用父页与 token 序列联合去重。复用距离按两次访问间不同页的字节数计算。假设按顺序完整扫描历史、GPU 与 CPU 互斥存放、统一 LRU，扣除每 rank 的 192 个私有 CPU 槽。不含逐层稀疏选页、重复副本、DCA 块身份、异步完成及尾页峰值。输出是容量敏感性估计。Mooncake 两条独立的生产轨迹仅用于时间和前缀局部性校准，缺少该目录时跳过校准。

受限 HTTP 入口只支持已审核的 LooGLE 池，不能将这些 JSON 替换为 LooGLE 清单。真实 SSD 数据由设备负责人按两仓交接手册核验。已有实盘可通过 GranuleKV 的 tests/manual/revisit_io.py 在关闭后核对逐出和补读。

## 解读容量输出

- subsets 中每组独立从空缓存开始。sensitivity 下的 pressure+small4、6、8 分别把 4 个较长会话与 small 前 4、6、8 个会话交错。long-first4 单独考察验证集的第一个四会话窗口，均使用清单顺序。每组重新按 token 和整条父前缀去重。
- unique_gib 为本组整个过程出现过的完整页总量。预算键如 6/4 表示每 rank GPU 6 GiB 和 CPU 4 GiB。miss_fraction 的分母为重复读取次数，不含首次读取，reloaded_gib 为模拟重复读取超出两级缓存的累计流量。不能由它推出实盘流量或 SSD 分区需求。
- 6/16、16/32 和 20/64 供跨容量推算。现有双卡受限 HTTP 入口仅允许 6/4、6/8 与 32 KiB 合并。使用 GranuleKV 的复查工具时，CPU 逐出且 GPU 仍有副本的次数、GPU 逐出后已有 CPU 就绪页的次数、两种逐出标记均出现后的缺页次数分别查看。后者只记录事件标记，不提供逐出先后或会话边界。
