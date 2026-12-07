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

## 页标识查询开销

PageKey是不可变身份，重复dict/set访问原先每次重算三元组哈希；缓存此哈希，
相等规则仍包含namespace、identity和private owner/generation。pickle通过构造器
重建，不能把进程内随机字符串哈希传给不同seed的进程。没有改storage_key的
SHA256格式或SSD目录身份，也没有用短哈希替代完整相等判断。

384项CPU回归通过，包含不同hash seed进程恢复测试。独立1638400次查询小测
从0.281秒降到0.138秒，只反映该CPU片段，不代表端到端提速。

`mix_layer_hash_32k_20261207`正式32K/512：B1冷/热66.584/63.644秒，B2冷/热
110.286/106.554秒，完整输出与ba4195a729的四组参考逐token一致，正常DMA关闭。
相同GPU/CPU预算，B1/B2冷态H2D均0.8633GiB、热态均0.8940GiB，共享页未重复搬运。
旧vLLM B2冷/热143.901/141.623秒；本机B2相对2×B1热态折算1.195倍，不能称为
实测连续顺序请求对。最终128K性能与压力/取消门禁仍另列。

`mix_layer_hash_128k_20261207`：最终128K/512 B1冷/热103.050/89.464秒，B2冷/热
169.555/146.983秒；所有输出与修正前本地四组参考一致。H2D和仅预取修正阶段
逐样本计数完全相同，B2冷/热2.4884/2.5192GiB。正常DMA关闭，退出码0。

| B2各输出512token | 旧vLLM/V100S秒 | 修正前SGLang/A40秒 | 修正后SGLang/A40秒 | 旧vLLM÷修正后 |
| --- | ---: | ---: | ---: | ---: |
| 32K cold | 143.901 | 163.947 | 110.286 | 1.30 |
| 32K hot | 141.623 | 160.587 | 106.554 | 1.33 |
| 128K cold | 251.002 | 343.360 | 169.555 | 1.48 |
| 128K hot | 259.964 | 323.050 | 146.983 | 1.77 |

同样的输入hash、模型精度、页/选块预算、GPU2135 slots/层、CPU8200/32776 slots，
计时均包含输出/写回排空，准备不计入。旧vLLM与本机硬件不同，表格不当作纯引擎
加速比。单次短跑不证明所有负载都更快。热态2×B1/B2：32K1.195、128K1.217，
只作串行工作量折算；没有把它称为实测顺序执行。

B2共513步（包括原生overlap丢弃lookahead），14364次双请求Attention，28728个
请求层。保持已有原生批次合并，没有重写scheduler。逐请求准备仍有优化空间，
但当前目标已达到，不为进一步提速扩散到新的批次资源协议或改变选块质量。

`mix_layer_hash_b4_20261207`：最终32K/18冷B1/B2/B4及热B4、不同输出长度、
取消共享owner后幸存者输出、取消后再次恢复、两个不同正文各两个共享owner全部
PASS，正常DMA关闭。持续小GPU池压力用独立observer另测，不混入上述性能成绩。

`mix_layer_hash_pressure512_20261207`：32K/512，B1每层965槽、不同正文B2每层1930槽，
两份正文各冷热B1及不同正文冷热B2六组全部PASS。B1 A/B各10744/23362次淘汰，
再次分配5390/13481；B2冷热各29670次淘汰、15263次再次分配。逐step持续回收
覆盖门禁通过，每个请求输出与独立B1一致，A同时与既有2135槽正式参考一致。
计时含诊断observer，不列入性能。正常DMA关闭、退出码0、libnvm refcnt0，49保持
BaM，其他保护盘驱动不变。全轮未修改GranuleKV核心及原生Strata工作树。
