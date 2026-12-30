# GranuleKV 与 SGLang 协作

在 g202 为合作者准备环境、核对依赖或使用共享模型时，先读[g202 合作者环境交接](handoff/2026-12-28-g202.md)。只读复用依赖和权重，核实源码与扩展均来自当前用户的仓库。现有 SSD 设备锁绑定运行账号，不能另建锁。

处理 GranuleKV 与 SGLang 集成、复现或进度同步时，先读 [handoff/README.md](handoff/README.md) 指向的**最新版**，再按需读[单卡复现手册](GRANULEKV_HANDOFF.md)和[项目 skill](.agents/skills/sglang-granulekv-development/SKILL.md)。

- 两仓并排时同步读取 `../GranuleKV/handoff/README.md` 所指的最新版。旧版仅用于溯源。核对两个分支和提交，区分原 Mix、单卡功能回归、双卡语义实验和 [W3 多轮 Agent 回放](handoff/2026-12-30.md)。说明已有结论、未决问题与下一步，勿把离线命中率或历史实盘数据当成本机提速。
- 合作配对为 SGLang `xhk/sglang-main` 与 GranuleKV `main`。开发主线为两仓同名的 `xhk/GranuleKV-sglang-cache-linker`。记录两个提交和本地改动，在原目录用 Git 管理分支。
- 从只读检查和启动预览开始。默认 Mix 保持原行为，置信度只做显式单卡实验。
- 实盘先确认对应主机的授权、GPU 空闲、设备身份、独占锁和前缀保护，结束后核对 DMA 和 MPS。缺失条件时报告具体阻塞，不能绕过检查或重建已有前缀。
- 仓库文档不授予设备操作、合并或远端发布权限。报告时区分本次验证、历史参考和未验证内容。
