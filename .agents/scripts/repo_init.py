#!/usr/bin/env python3
"""Initialize an independent official vLLM checkout and configure its remotes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

UPSTREAM = "https://github.com/vllm-project/vllm.git"


def _git_bin() -> str:
    if pinned := os.environ.get("MINDIE_GIT_BIN"):
        return pinned
    if found := shutil.which("git"):
        return found
    if os.name == "nt":
        for var, fallback in (("ProgramFiles", r"C:\Program Files"), ("ProgramFiles(x86)", r"C:\Program Files (x86)")):
            base = Path(os.environ.get(var, fallback)) / "Git"
            for rel in ("cmd/git.exe", "bin/git.exe"):
                candidate = base / rel
                if candidate.is_file():
                    return str(candidate)
    return "git"


def git(root: Path, *args: str, allowed: tuple[int, ...] = (0,)) -> str:
    process = subprocess.run(
        [_git_bin(), "-C", str(root), *args],
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"},
        text=True, capture_output=True,
    )
    if process.returncode not in allowed:
        raise RuntimeError(process.stderr.strip() or f"git exited {process.returncode}")
    return process.stdout.strip()


def fork_url(value: str) -> str:
    value = value.strip()
    if not value or value.startswith("-") or any(c.isspace() for c in value):
        raise ValueError("Provide a fork URL or GitHub OWNER/REPOSITORY.")
    if "://" in value or value.startswith("git@"):
        return value
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", value):
        return f"https://github.com/{value.removesuffix('.git')}.git"
    raise ValueError("Provide a fork URL or GitHub OWNER/REPOSITORY.")


def set_remote(repo: Path, name: str, url: str) -> None:
    if name in git(repo, "remote").splitlines():
        git(repo, "config", "--local", "--replace-all", f"remote.{name}.url", url)
    else:
        git(repo, "remote", "add", name, url)
    git(repo, "config", "--local", "--unset-all", f"remote.{name}.pushurl", allowed=(0, 5))


def run(args: argparse.Namespace) -> dict:
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError("--root must be an existing workspace directory.")
    config = root / "workspace.json"
    template = config if config.exists() else root / "workspace.json.example"
    settings = json.loads(template.read_text()) if template.exists() else {}
    if not isinstance(settings, dict) or not isinstance(settings.get("forks", {}), dict):
        raise ValueError("workspace.json and forks must be JSON objects.")
    owner = args.github_user
    if owner and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", owner):
        raise ValueError("Provide a GitHub username or organization name.")
    selected = args.vllm_fork or (f"{owner}/vllm" if owner else settings.get("forks", {}).get("vllm"))
    if not selected or "YOUR_GITHUB_USER" in selected:
        raise ValueError("Provide --vllm-fork or --github-user, or save forks.vllm in workspace.json.")
    origin = fork_url(selected)
    repo = root / "vllm"
    initialized = False
    if (repo / ".git").exists():
        if Path(git(repo, "rev-parse", "--show-toplevel")).resolve() != repo.resolve():
            raise ValueError("vllm/ must be the root of its own source repository.")
    else:
        if repo.exists() and (not repo.is_dir() or any(repo.iterdir())):
            raise ValueError("vllm/ is occupied; preserve it and select a clean destination.")
        options = ["--depth", str(args.depth)] if args.depth else []
        git(root, "clone", "--origin", "upstream", "--single-branch", "--branch", "main",
            "--no-tags", *options, args.upstream_url, str(repo))
        initialized = True
    set_remote(repo, "origin", origin)
    set_remote(repo, "upstream", args.upstream_url)
    settings["repositories"] = {**settings.get("repositories", {}), "vllm": "vllm"}
    settings["forks"] = {**settings.get("forks", {}), "vllm": origin}
    temporary = config.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(settings, indent=2) + "\n")
    temporary.replace(config)
    return {"operation": "repo-init", "initialized": initialized,
            "head": git(repo, "rev-parse", "HEAD"),
            "repositories": {"vllm": {"origin": origin, "upstream": args.upstream_url}},
            "config": "workspace.json"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--vllm-fork")
    parser.add_argument("--github-user")
    parser.add_argument("--upstream-url", default=UPSTREAM, help="official source URL or selected mirror")
    parser.add_argument("--depth", type=int, help="optional positive history depth for a new clone")
    parser.add_argument("--no-input", action="store_true", help="accepted for scripted setup; no prompts are used")
    args = parser.parse_args(argv)
    if args.depth is not None and args.depth < 1:
        parser.error("--depth must be positive")
    try:
        print(json.dumps(run(args)))
        return 0
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        print(json.dumps({"operation": "repo-init", "error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
