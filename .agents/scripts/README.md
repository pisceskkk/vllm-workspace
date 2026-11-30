# Workspace and GPU commands

Use Python 3 and Git. Worktree operations require Git support for
`git worktree add --relative-paths`. Run examples from the workspace root.
Paths used by workspace.py are relative to its workspace, including from another
current directory; `--root PATH` explicitly selects a workspace.

## Source setup

Verify GitHub authentication with `gh api --hostname github.com user --jq .login`
(sign in with `gh auth login --hostname github.com` and run `gh auth setup-git --hostname github.com`
if needed; keep tokens out of commands and files). Then:

```bash
python3 .agents/scripts/repo_init.py --vllm-fork pisceskkk/vllm --no-input
```

The initializer clones official vLLM main into vllm/ when needed, configures
upstream for the official repository and origin for the selected fork, and saves
the fork in ignored workspace.json. Existing checkouts, branches and edits are
preserved. A saved fork can be reused with --no-input. --github-user OWNER selects
OWNER/vllm; --vllm-fork takes precedence. --depth N limits a new clone's history;
fetch or unshallow before comparisons requiring older merge bases.
gpu_repo_init.py exposes the same command.

## Tasks and worktrees

```bash
python3 .agents/scripts/workspace.py task-init .worktrees/demo --title demo --records .vaws-local/tasks/demo/records --results .vaws-local/tasks/demo/runs
python3 .agents/scripts/workspace.py worktree-add vllm .worktrees/demo/vllm --ref upstream/main --branch feat/demo
python3 .agents/scripts/workspace.py worktree-remove vllm .worktrees/demo/vllm --dry-run
```

worktree-add defaults to detached HEAD when --branch is omitted. worktree-remove
uses Git, preserves the branch and supports --dry-run. directory-remove removes
only its selected directory or symlink; inspect with --dry-run first. task-init
refuses occupied metadata/link paths and uses relative links for records/results.
Commands emit JSON and return a nonzero exit code on failure.

## NVIDIA GPU tools

| Entry | Purpose |
| --- | --- |
| gpu_workspace.py | Probe a host/container; create or inspect a local target config |
| gpu_remote_exec.py | Execute one explicit command inside a selected container |
| gpu_code_parity.py | Compare or synchronize the selected Python source overlay |
| gpu_serving.py | Start, inspect, log or stop one named service |
| gpu_benchmark.py | Launch a GPU serving benchmark |
| gpu_correctness.py | Run deterministic online-response checks |
| gpu_change_validation.py | Map a source diff to validation requirements |
| gpu_performance_regression.py | Compare numeric performance metrics |
| gpu_upstream_sync.py | Inspect or apply a source revision with a clean-checkout guard |

Use --help for each entrypoint. For example, select the host and the actual
container from a fresh observation, then initialize its target:

```bash
python3 .agents/scripts/gpu_workspace.py setup --host HOST --container CONTAINER --vllm-repo vllm
```

Setup writes `.vaws-local/gpu-workspaces/<host>-<container>.json` after probing
GPU visibility, Docker, workspace mounts and free space. Subsequent commands use
`--workspace-config PATH`. The shared libraries are in `../lib/`. For interactive
remote debugging, incremental edits, or long-running background jobs, prefer the
installed `mindie-remote-dev` MCP tools (`remote_*`).

For Docker-save deployment, read
../skills/vllm-gpu-image-deploy/SKILL.md and its acceptance reference. Keep local
receipts and raw outputs under .vaws-local/. Hardware availability and model
storage must be verified before a test.
