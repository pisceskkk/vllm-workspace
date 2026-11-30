# Workspace guidance

This workspace supports upstream vLLM development and NVIDIA GPU testing.
Read [CONTRIBUTING.md](CONTRIBUTING.md) before modifying workspace tools or docs.
See [.agents/README.md](.agents/README.md) for layout rules and
[.agents/scripts/README.md](.agents/scripts/README.md) for helper commands.

## Source development

- `vllm/` is an independent checkout of official vLLM (`origin` = personal fork,
  `upstream` = `https://github.com/vllm-project/vllm.git`). Keep upstream source
  and platform support intact.
- Create task checkouts under `.worktrees/<task>/` via `workspace.py` (see
  [.worktrees/README.md](.worktrees/README.md)). Read the target checkout's
  `AGENTS.md` and contribution guide before editing.
- Use descriptive branch prefixes (`feat/`, `fix/`, etc.) and preserve existing
  edits and branches.
- Store task notes in `.vaws-local/tasks/<task>/records/` and outputs in `runs/`.
- Run `pre-commit run --from-ref <base> --to-ref <head> --hook-stage manual` in
  the target source checkout for the changed range.

## GPU execution

- Use native local tools for local work. For routine remote file inspection,
  incremental edits, container commands, and background job supervision, use the
  `mindie-remote-dev` MCP tools (`remote_*`) instead of ad-hoc manifests or
  repeated checksums.
- Use `.agents/scripts/gpu_*.py` and the `vllm-gpu-image-deploy` skill for
  Docker-save image deployment, container target setup (`gpu_workspace.py`), and
  full Python source overlay sync (`gpu_code_parity.py`).
- Check `.vaws-local/machines/endpoints.json` and
  [.vaws-local/machines/README.md](.vaws-local/machines/README.md) for host
  inventory and access rules (e.g., `h20-62` requires MCP-only execution).
  Always re-verify `nvidia-smi`, active processes, container state, mounts, and
  free space before running workloads.
- Read `user_id` from `.vaws-local/user.json` before remote execution, include
  it in persisted script directories (e.g., `/workspace/scripts/<user_id>/`),
  and run from that directory as `cwd`.
- Keep weights and large artifacts on verified data-volume mounts, and limit
  cleanup to task-owned, explicitly selected resources.

## Network proxy

For commands needing the enterprise proxy, see
[.agents/network-proxy.md](.agents/network-proxy.md). Load `.vaws-local/proxy.ps1`
in PowerShell (or `source .vaws-local/proxy.sh` in Bash with `PROXY_HOST` set).
Keep credentials out of tracked files and command output.

## Organization and anti-sprawl

- Keep `AGENTS.md` concise as an index of workspace invariants; do not duplicate
  CLI usage or task history here.
- **Script-first**: solidify reusable, fixed-step workflows into deterministic
  scripts in `.agents/scripts/` (with shared helpers in `.agents/lib/`) rather
  than creating skills.
- **Skills only when needed**: reserve `.agents/skills/<name>/` for multi-stage
  or judgment-heavy workflows that require agent guidance beyond a CLI entrypoint.
- **No fragmented docs**: keep reference docs consolidated under `.agents/` and
  never place one-off notes or task records there (use `.vaws-local/tasks/`).
