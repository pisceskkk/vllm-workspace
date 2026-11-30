"""Verify source initialization and existing edits using local Git fixtures."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="gpu-workspace-test-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.seed = self.base / "upstream"
        self.seed.mkdir()
        self.env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull,
                    "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_COUNT": "0",
                    "GIT_AUTHOR_NAME": "Fixture", "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
                    "GIT_COMMITTER_NAME": "Fixture", "GIT_COMMITTER_EMAIL": "fixture@example.invalid"}
        self.git(self.seed, "init", "-b", "main")
        (self.seed / "source.txt").write_text("initial\n")
        self.git(self.seed, "add", ".")
        self.git(self.seed, "commit", "-m", "fixture")
        (self.root / "workspace.json").write_text(json.dumps({"forks": {"vllm": "alice/vllm"}, "custom": 1}))

    def git(self, cwd, *args):
        return subprocess.run(["git", "-C", str(cwd), *args], env=self.env,
                              check=True, capture_output=True, text=True).stdout.strip()

    def command(self, script, *args, success=True):
        result = subprocess.run([sys.executable, str(SCRIPTS / script), "--root", str(self.root), *args],
                                cwd=self.base, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return json.loads(result.stdout)

    def init(self, *args, success=True):
        return self.command("repo_init.py", "--upstream-url", str(self.seed), *args, success=success)

    def test_rerun_preserves_dirty_checkout_and_clears_push_override(self):
        self.assertTrue(self.init()["initialized"])
        repo = self.root / "vllm"
        self.git(repo, "checkout", "-b", "feat/in-progress")
        (repo / "source.txt").write_text("unfinished\n")
        before = self.git(repo, "rev-parse", "HEAD")
        self.git(repo, "config", "remote.origin.pushurl", "https://example.invalid/old")
        self.assertFalse(self.init("--no-input")["initialized"])
        self.assertEqual(self.git(repo, "branch", "--show-current"), "feat/in-progress")
        self.assertEqual(self.git(repo, "rev-parse", "HEAD"), before)
        self.assertEqual((repo / "source.txt").read_text(), "unfinished\n")
        self.assertEqual(self.git(repo, "remote", "get-url", "--push", "origin"), "https://github.com/alice/vllm.git")
        self.assertEqual(json.loads((self.root / "workspace.json").read_text())["custom"], 1)

    def test_invalid_fork_and_occupied_destination_preserve_files(self):
        before = (self.root / "workspace.json").read_bytes()
        self.init("--vllm-fork", "bad value", success=False)
        self.assertFalse((self.root / "vllm").exists())
        self.assertEqual((self.root / "workspace.json").read_bytes(), before)
        (self.root / "vllm").mkdir()
        occupied = self.root / "vllm/local.txt"
        occupied.write_text("keep\n")
        self.init(success=False)
        self.assertEqual(occupied.read_text(), "keep\n")

    def test_worktree_and_records_use_workspace_paths_from_other_cwd(self):
        self.init()
        self.command("workspace.py", "task-init", ".worktrees/demo", "--records", ".vaws-local/tasks/demo/records")
        result = self.command("workspace.py", "worktree-add", "vllm", ".worktrees/demo/vllm", "--branch", "feat/demo")
        self.assertEqual(Path(result["directory"]), Path(".worktrees/demo/vllm"))
        checkout = self.root / ".worktrees/demo/vllm"
        self.assertEqual(self.git(checkout, "branch", "--show-current"), "feat/demo")
        records = self.root / ".worktrees/demo/records"
        self.assertTrue(records.is_symlink())
        self.assertEqual(records.resolve(), self.root / ".vaws-local/tasks/demo/records")
        link_target = os.readlink(records).removeprefix("\\\\?\\")
        self.assertFalse(os.path.isabs(link_target))
        self.command("workspace.py", "worktree-remove", "vllm", ".worktrees/demo/vllm")
        self.assertFalse(checkout.exists())
        self.assertIn("feat/demo", self.git(self.root / "vllm", "branch"))


if __name__ == "__main__":
    unittest.main()
