# Task checkouts

Create one task directory per change. Each source checkout is a Git worktree of
vllm/. Worktrees share branches and remotes but have independent files and HEAD.

```bash
python3 .agents/scripts/workspace.py task-init .worktrees/demo --title demo --records .vaws-local/tasks/demo/records --results .vaws-local/tasks/demo/runs
python3 .agents/scripts/workspace.py worktree-add vllm .worktrees/demo/vllm --ref upstream/main --branch feat/demo
```

Read repository instructions at the selected source revision before editing.
If the source clone is shallow, fetch the required base and task commits first.
Keep task notes and experiment output in the linked records/ and results/ paths.
Use worktree-remove for a checkout and directory-remove for the task directory.
