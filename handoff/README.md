# SGLang 推理与预取交接目录

**最新版　[2026-12-26 · 受限缓存与语义预取](2026-12-26.md)**

合作分支固定为 SGLang `xhk/sglang-main` 和 GranuleKV `main`。先从上面的最新版了解进度和限制。要运行时再查[单卡复现手册](../GRANULEKV_HANDOFF.md)。两仓并排时，对应仓库的索引位于 `../GranuleKV/handoff/README.md`（从本仓根目录计算），也可查看[GranuleKV 在线索引](https://github.com/Xhkkji/GranuleKV/blob/main/handoff/README.md)。

## 版本记录

| 日期 | 状态 | 适用范围 |
|---|---|---|
| [2026-12-26](2026-12-26.md) | 当前 | 受限 CPU 槽位、共同访问预取、双卡核验与单卡合作范围 |
| [2026-12-22](https://github.com/Xhkkji/sglang/blob/76fc7b09e622d7d17725c9b9431547c4d3018532/GRANULEKV_HANDOFF.md) | 仅供溯源 | 单卡 7B 复现与显式置信度对照。仍有效的步骤已保留在当前手册 |

历史链接固定到当日提交。完整仓库也可用 `git show 76fc7b09e6:GRANULEKV_HANDOFF.md` 只读查看，无需切换分支。旧版命令、设备信息和性能结论不作为当前操作依据。

后续同步时新建日期页，更新本索引、根目录 README 与手册入口。只保留一份现行操作步骤，变更或废弃的做法从现行步骤移除。个人实验报告、输入、日志和运行输出 不进入交接目录。
