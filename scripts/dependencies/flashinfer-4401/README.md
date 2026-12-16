# FlashInfer #4401 修复

原生、Dense 与 Mix 共用同一个独立 FlashInfer 0.6.18 overlay。补丁来自 [上游 PR #4401](https://github.com/flashinfer-ai/flashinfer/pull/4401)，提交 d7f2c64647585b641590e309c75974519dea17db。修复极小 QK 值下在线 softmax 初始化及空分片处理。

使用 [共享指南](../../../GRANULEKV_QUICKSTART.md) 中的准备命令。prepare.py 只接受固定版本，要求目标目录尚未创建。runtime.py 会核对修复版本及改动文件的 SHA256。不要修改共享 Python 安装或借用他人的编译缓存。
