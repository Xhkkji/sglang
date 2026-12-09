# 完整尾页写回去重（2026-12-09）

只补齐当前Mix共享恢复路径的写回判断，不改GranuleKV核心、原生SGLang/Strata、
页边界或策略开关。先比较“从第一个token到本页最后一个token”的完整序列，
包含当前正在写回的token，不用请求原始前缀相同或生成结果相同代替判断。

## 调用与判断

- `SparseDispatchBackend.init_forward_metadata`在原生future-map解析之后捕获实际
  forward的input_ids。overlap下CPU侧req.output_ids可能落后，不能拿它代替本次
  计算输入。CUDA输入在forward流上clone，避免后续采样缓冲复用改变身份。
- `TailTokens`保留已验证历史，按计算顺序追加本次Extend/Decode的实际token。
  只有写回完整页时才把尚未归档的少量token搬回CPU；不每步重算256K哈希。
  Extend输入还须逐token匹配原始prompt对应片段；负数/漏步/重复步直接拒绝。
- `SparseSession._persist_new_full_pages`等所有层完成Attention和D2H后，进入
  独立的`sparse_tail.py`。未满页不进入这条路径。
- 用模型配置namespace、extra_key/cache_salt、Sparse配置、完整前缀长度与
  增量SHA256筛选候选，再逐token精确比较完整序列，包含页末token。
  哈希只是筛选，即使碰撞也不能误共用。历史任何位置不同均不能共用。
- 相同token序列下，再逐字节比较该页所有层K/V（CPU已有副本），不给数值容差。
  Sparse路径或批量浮点误差导致KV不同，则各自写回；不因输出token相同强行合并。

## 写回与引用

现有executor.persist在完整SSD写回成功后才返回，因此同一调度线程的后续请求
直接复用已提交页，无需新造在途写回协议。成功之前不会发布可复用候选。

新页先用原请求的已预留SSD槽写入，成功后转为共享物理页。匹配请求把自己的
逻辑storage key挂到该槽并增加引用，退回其未使用的预留槽，不重复写SSD。
GPU/CPU尾页与逻辑PageKey仍保持请求私有，不改变Attention、选块或计算结果。
后续SSD读取继续使用原request lease定位，包括别名页，不绕过异步IO接口。

请求结束/取消先排空IO与计算；移除该请求的比较候选，再释放SSD引用和私有
CPU/GPU资源。原写入请求先退出时，其余请求仍可读取同一SSD槽。最后一个引用
退出才回收；重复写入已共享完整页、直接绕过共享退役接口均被拒绝。

本轮是**同时存活请求之间的完整尾页SSD去重**。没有把生成尾页插入原生radix，
没有扩展为跨进程/跨请求结束后的持久生成缓存；固定256K持久前缀保持原有语义。
候选仅引用活跃请求已有token和host页，不复制整份KV，也不长期保存尾页快照。

## 验证范围

CPU用例覆盖：仅末token不同、早期前缀不同、隔离信息不同、哈希强制碰撞、
相同token但KV不同、未满页、写回失败、两种请求退出顺序、禁止重写、SSD引用
与既有共享前缀pin释放。GPU测试仍使用真实49盘，系统盘/其他盘不操作。

上游检查：2026-12-09 fetch main为d1d867169c；最近缓存改动涉及page_unified、
PD/window预留等，没有本机GranuleKV私有尾页适配，不整体更新引擎。vLLM参考
保留既有异步executor/CQ和dirty KV/D2H释放边界，本轮生命周期仅由SGLang维护。

最终短门禁：`experiments/tail_dedup_verified_20261209` PASS。Qwen2.5-7B FP16、
单A40、page16、1024-token共享前缀、输出18、原生overlap/eager、真实49盘。
相同序列冷B2共4页完整尾页只写2页，热B2同样只写2页。相同1024-token前缀后
分别追加当前token 18/19的反例：2页分别写回，去重0；每个请求的输出与独立B1
参考一致。全轮6916次逐层FP32 Attention检查、20页完整尾页真实SSD回读均通过，
正常DMA关闭/MPS退出。CPU回归411项通过。

`tail_dedup_final_gate_20261209`保留FAIL：最初反例修改了已有完整SSD前缀内部
最后token，被既有match_restore直接拒绝；没有更改匹配规则，而是改为相同
完整前缀后追加不同当前token。该失败轮正常关闭DMA，不是未知DMA异常。

256K复核：`experiments/tail_dedup_256k_20261209` PASS。复用既有14GiB前缀，
无完整Prefill；Qwen2.5-7B FP16/A40/page16/GPU2135页每层/CPU65544页，
overlap/eager，各输出4token。B1与B2各读取15031468032字节历史KV；
B2尾页写回由此前1835008字节降为917504字节，与B1一致，明确命中1页去重。
所有输出均为[572,11,323,279]，完整SSD导入校验通过，manifest不变；
正常DMA关闭/MPS退出/refcnt0，49保持BaM，系统盘和其他盘未操作。
这只验收写回去重与短恢复，不声称长decode性能已完成。
