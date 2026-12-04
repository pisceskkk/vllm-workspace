# vLLM GPU 工作区

[English](README.en.md)

用于官方 vLLM 源码开发、NVIDIA GPU 实机验证与实验记录管理。
`AGENTS.md` 提供代理入口，工具依赖保存在当前工作区内。

## 目录

| 路径 | 用途 |
| --- | --- |
| `vllm/` | 独立的官方 vLLM 源码仓库，保留上游内容 |
| `.worktrees/<task>/` | 各任务的独立源码工作树 |
| `.agents/scripts/`、`.agents/lib/` | 工作区助手、GPU 辅助脚本与共享库 |
| `.agents/skills/vllm-gpu-image-deploy/` | CUDA 镜像部署与源码覆盖技能 |
| `.agents/skills/vllm-modelrunner-v2/` | ModelRunner V2 架构边界、编码准则与 PR 检视技能 |
| `.vaws-local/machines/` | GPU 服务器端点清单，使用前探测 |
| `.vaws-local/tasks/` | 任务记录与实验输出 |
| `workspace.json` | 本地仓库、Fork 与资源路径配置 |

## 开发

工作区创建时从官方 `main` 检出源码；实际 revision 记录在
`.vaws-local/setup/source.json`。源码与工作区各自管理 Git 状态。
首次快照若使用浅克隆，旧提交比较需要额外 fetch 或 `git fetch --unshallow upstream`。
`origin` 指向已选个人 Fork，`upstream` 指向官方仓库。

```bash
python3 .agents/scripts/repo_init.py --vllm-fork pisceskkk/vllm --no-input
git -C vllm fetch upstream main
python3 .agents/scripts/workspace.py task-init .worktrees/demo --title demo --records .vaws-local/tasks/demo/records --results .vaws-local/tasks/demo/runs
python3 .agents/scripts/workspace.py worktree-add vllm .worktrees/demo/vllm --ref upstream/main --branch feat/demo
```

编辑前阅读所选源码版本的 `AGENTS.md` 和贡献指南。
格式检查在任务源码目录内执行：

```bash
pre-commit run --from-ref <base> --to-ref <head> --hook-stage manual
```

## 远端与 GPU 工具

日常远端文件读写、增量补丁、容器内命令执行与后台长耗时作业轮询优先使用常驻的 `mindie-remote-dev` MCP 工具（`remote_*`）。

`.agents/scripts/README.md` 列出了针对整包镜像部署后初始化、源码覆盖同步、服务生命周期、在线正确性和基准评测的 `gpu_*.py` 辅助入口。服务器清单（`.vaws-local/machines/endpoints.json`）包含 H20、H100 和 H200 目标记录；当前空闲状态、容器和挂载需要实测。执行者身份保存在 `.vaws-local/user.json`，持久化远程脚本目录应包含该身份。

```bash
python3 .agents/scripts/gpu_workspace.py setup --host HOST --container CONTAINER --vllm-repo vllm
```

后续 `gpu_*.py` 命令通过 `--workspace-config PATH` 复用已验证目标。
GSM8K 等数据集评估使用官方 vLLM 的基准/评估入口，记录实际数据集、服务参数与指标。

## 网络代理

需要代理的命令使用本机 `8080` 端口和 `p_atlas` 用户。账号密码保存在被 Git 忽略的
`.vaws-local/proxy.ps1`，PowerShell 会话在同一终端调用中执行 `. .\.vaws-local\proxy.ps1`
即可加载；Bash 会话设置 `PROXY_HOST` 后执行 `source .vaws-local/proxy.sh`。
本机请求使用 `127.0.0.1`；远程请求选择同网段可达的本机 IPv4 地址。详见 [代理指南](.agents/network-proxy.md)。

## 本地验证

在 Windows PowerShell 中运行前先加载本地工具环境 `. .\.vaws-local\windows-env.ps1`（提供 `.venv` 与 `bash`）：

```bash
python3 -m unittest discover -s .agents/scripts/tests -v
python3 -m pytest .agents/skills/vllm-gpu-image-deploy/tests -q
```

在客户端工作区/项目选择器中登记本工作区根目录即可复用代理指令与技能。
