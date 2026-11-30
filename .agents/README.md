# Agent resources

This directory holds reusable workspace automation and minimal operational docs.

## Layout

- `scripts/` — deterministic CLI entrypoints for workspace, Git worktree, and
  NVIDIA GPU workflows (documented in [scripts/README.md](scripts/README.md)).
- `lib/` — shared Python modules imported by `scripts/`.
- `skills/` — agent skills (also linked from `.claude/skills` and `.codex/skills`).
- `network-proxy.md` — workstation proxy configuration for PowerShell and Bash.

## Anti-sprawl rules

- **Prefer scripts over skills**: turn reusable, fixed-step procedures into
  standalone scripts in `scripts/` (backed by `lib/` when logic is shared).
- **Keep skills narrow**: add a skill under `skills/` only when a workflow
  genuinely requires agent judgment or multi-stage orchestration beyond a CLI.
- **Avoid micro-docs**: update `scripts/README.md` or this file instead of
  creating new top-level `.md` files for short setup notes.
- **Separate task state**: keep task notes, probes, and experiment outputs in
  `.vaws-local/tasks/` and task checkouts in `.worktrees/`.
