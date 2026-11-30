# 维护指南

[English](CONTRIBUTING.md)

此仓库维护工作区工具与文档。vLLM 源码修改在任务工作树中进行，遵循该版本的贡献指南。
可复用代理指令使用英文，根目录 README.md 使用中文，README.en.md 使用英文，命令保持一致。

使用临时 Git 仓库验证初始化和工作树操作：

```bash
python3 -m unittest discover -s .agents/scripts/tests -v
python3 -m pytest .agents/skills/vllm-gpu-image-deploy/tests -q
```

GPU 检查需在匹配的 NVIDIA 环境运行，明确记录实际验证范围。历史结果保留时间与适用限制，
凭据及本地服务器资料不提交到 Git。
