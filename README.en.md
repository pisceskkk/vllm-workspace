# vLLM GPU workspace

[中文](README.md)

Develop official vLLM source, validate it on NVIDIA GPUs, and manage task evidence.
`AGENTS.md` is the agent entry point. Tool dependencies live inside this workspace.

| Path | Purpose |
| --- | --- |
| `vllm/` | Independent official vLLM checkout, preserving upstream content |
| `.worktrees/<task>/` | Independent source worktrees grouped by task |
| `.agents/scripts/` and `.agents/lib/` | Workspace helpers, GPU scripts, and shared libraries |
| `.agents/skills/vllm-gpu-image-deploy/` | CUDA image deployment and source overlays |
| `.agents/skills/vllm-modelrunner-v2/` | ModelRunner V2 architecture boundaries, coding rules, and PR review gates |
| `.vaws-local/machines/` | GPU endpoint inventory; probe before use |
| `.vaws-local/tasks/` | Task notes and raw outputs |
| `workspace.json` | Local repository, fork, and resource configuration |

## Development

The initial source snapshot comes from official `main`; its revision is recorded in
`.vaws-local/setup/source.json`. Source and workspace have separate Git state. If the
initial clone is shallow, fetch older commits or run `git fetch --unshallow upstream`
before comparisons requiring older history. `origin` is the selected fork and
`upstream` is the official repository.

```bash
python3 .agents/scripts/repo_init.py --vllm-fork pisceskkk/vllm --no-input
git -C vllm fetch upstream main
python3 .agents/scripts/workspace.py task-init .worktrees/demo --title demo --records .vaws-local/tasks/demo/records --results .vaws-local/tasks/demo/runs
python3 .agents/scripts/workspace.py worktree-add vllm .worktrees/demo/vllm --ref upstream/main --branch feat/demo
```

Read the source revision's `AGENTS.md` and contribution guide before editing. Run
format checks in the target source checkout:

```bash
pre-commit run --from-ref <base> --to-ref <head> --hook-stage manual
```

## Remote and GPU tools

Prefer the installed `mindie-remote-dev` MCP tools (`remote_*`) for routine remote
file inspection, incremental edits, container command execution, and background job
supervision.

[.agents/scripts/README.md](.agents/scripts/README.md) describes the `gpu_*.py` helpers
for target setup, full Python source-overlay sync, service lifecycle, online
correctness, and benchmarks. The host list (`.vaws-local/machines/endpoints.json`)
records H20, H100, and H200 targets; recheck availability, containers, and mounts
before running. Executor identity lives in `.vaws-local/user.json`; include it in
persisted remote script directories.

```bash
python3 .agents/scripts/gpu_workspace.py setup --host HOST --container CONTAINER --vllm-repo vllm
```

Reuse verified targets through `--workspace-config PATH`. Use official vLLM
benchmark/evaluation entrypoints for datasets such as GSM8K and record the actual
dataset, serving parameters, and metrics.

## Network proxy

Commands needing the proxy use this workstation's port `8080` and user `p_atlas`.
Run `. .\.vaws-local\proxy.ps1` in PowerShell (or set `PROXY_HOST` and run
`source .vaws-local/proxy.sh` in Bash). Local clients use `127.0.0.1`; remote
clients use a reachable workstation IPv4 address on their subnet. See the
[proxy guide](.agents/network-proxy.md) for details.

## Local validation

On Windows PowerShell, dot-source `. .\.vaws-local\windows-env.ps1` first so `.venv` and `bash` are on `PATH`:

```bash
python3 -m unittest discover -s .agents/scripts/tests -v
python3 -m pytest .agents/skills/vllm-gpu-image-deploy/tests -q
```

Register this workspace root in your client's workspace/project picker to load the shared instructions and skills.
