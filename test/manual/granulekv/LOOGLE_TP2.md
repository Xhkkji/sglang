# g202 双卡 LooGLE 持久池

使用两个原仓库的 xhk/GranuleKV-sglang-multigpu 分支。GranuleKV 需包含 96f5276 的写入保护，
SGLang 需包含 TP2 corpus 导入逻辑。只在 GPU2 和 GPU3 空闲且原生扩展版本匹配时启动。
双卡私有 MPS、独占锁、49 盘身份校验、关闭回执沿用现有 daemon gate。
始终保留旧 7B/256K 目录和原单卡配置。不得在旧版 TP2 上运行写入测试。

## 一次性准备

源文件为本机 datasets/loogle-strata-4b50b4cb 下的 shortdep_qa.jsonl 和 longdep_qa.jsonl。
在 14B 的 chat template 下先对完整问题分词，再提取文档公共前缀，按 16 token 向下取整并留出末 token。
loogle_documents.json 以文档 SHA256 固定 12 篇文档和顺序，每四篇一组。每组固定 8、16、32 请求三种轨迹。
模型为本机 Qwen2.5-14B-Instruct-1M，BF16，TP2，DCA，chunk1024，page16，禁用 CUDA Graph，开启 overlap。
构建使用 mem_fraction_static=0.90，不设置 max_total_tokens，逐文档只做原生 Prefill。构建用的 1 token 不计入性能。

使用 xhk 的 sglang-strata-a40 环境，从 sglang 根目录运行。需要本机已经构建的 GranuleKV 扩展。
现有数据目录可直接复用。下面展示首次准备的命令，仅在没有持久池且已获准构建时执行。

```bash
t=test/manual/granulekv
root="$(realpath ..)"
export PYTHONPATH="$root/GranuleKV/gids_module:$root/sglang/python"
export SGLANG_GRANULEKV_ROOT="$root/GranuleKV"
export LD_LIBRARY_PATH="$root/GranuleKV/bam/build/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2
e="$root/experiments/gkv_loogle_tp2_20261214"
python "$t/loogle_data.py" "$root/datasets/loogle-strata-4b50b4cb" "$e/data"
python "$t/loogle_run.py" build "$e/data" "$e/build"
```

每 rank 的保留槽位为 [21845,38229)。槽位相对于各自的 SSD 租约，大小 1.5 MiB。
正常运行时分配器排除保留区，连接器和 owner 检查写范围。构建时仅允许写入保留区。
元数据位于 SGLang 的 storage/granulekv/local-prefixes/qwen25-14b-tp2-loogle-v1 目录。
同一目录存在时拒绝新建，包括不完整的 BUILDING。禁止删除目录绕过检查。
两个 rank 均通过逐层完整回读、独立清单及 DMA 关闭检查后才发布 READY。
数据按模型和配置绑定，权重、token、分片、槽位映射、摘要、目录或校验失败均拒绝服务。

## 只验证导入

每次使用新的绝对输出目录。verify 在一个新进程中导入目录，冷清、全量回读、切换三组后退出。
正式服务也会执行相同的导入和回读，无需先另跑 verify。启动、导入、校验、预热不计入 HTTP 请求延迟。

```bash
python "$t/loogle_run.py" verify "$e/data" "$e/verify-$(date +%s)"
```

退出时检查 result.json 的 PASS、两 rank 和 owner 的 dma_closed、mps_stopped 和 libnvm 引用计数。
未确认 DMA 关闭时保留进程和资源，不强杀、不切换驱动。
