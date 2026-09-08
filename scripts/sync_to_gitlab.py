"""Mirror D:/WOLF source files to D:/WOLF/gitlab/wolf.

Usage:
    python scripts/sync_to_gitlab.py            # sync only
    python scripts/sync_to_gitlab.py --commit   # sync + auto-commit in gitlab/wolf
"""

from __future__ import annotations
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

EXCLUDE_DIRS = {".git", "artifacts", "Robust-Gymnasium", "gitlab", "logs", ".venv", "__pycache__"}
EXCLUDE_SUFFIXES = {".pyc", ".swp"}
EXCLUDE_NAMES = {".DS_Store"}
# Files that exist only in gitlab/wolf and must not be overwritten by the sync
PRESERVE_IN_DST = {".gitignore"}


def _should_skip(path: Path, root: Path) -> bool:
    parts = path.relative_to(root).parts
    if any(p in EXCLUDE_DIRS for p in parts):
        return True
    if path.name in EXCLUDE_NAMES:
        return True
    if path.relative_to(root) == Path(path.name) and path.name in PRESERVE_IN_DST:
        return True  # top-level files that gitlab/wolf owns independently
    if path.suffix in EXCLUDE_SUFFIXES:
        return True
    if path.name.endswith(".egg-info"):
        return True
    return False


def sync(src: Path, dst: Path) -> tuple[int, int]:
    """Copy src → dst, delete files in dst not in src. Returns (copied, deleted)."""
    copied = deleted = 0

    # Copy / update
    for src_path in src.rglob("*"):
        if _should_skip(src_path, src):
            continue
        rel = src_path.relative_to(src)
        dst_path = dst / rel
        if src_path.is_dir():
            dst_path.mkdir(parents=True, exist_ok=True)
        else:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            if not dst_path.exists() or src_path.stat().st_mtime > dst_path.stat().st_mtime:
                shutil.copy2(src_path, dst_path)
                copied += 1

    # Delete files in dst that are no longer in src
    for dst_path in list(dst.rglob("*")):
        rel = dst_path.relative_to(dst)
        # Never touch .git, Robust-Gymnasium, or dst-owned files
        if rel.parts and rel.parts[0] in {".git", "Robust-Gymnasium"}:
            continue
        if len(rel.parts) == 1 and rel.name in PRESERVE_IN_DST:
            continue
        src_path = src / rel
        if not src_path.exists():
            if dst_path.is_file():
                dst_path.unlink()
                deleted += 1
            elif dst_path.is_dir() and not any(dst_path.iterdir()):
                dst_path.rmdir()

    return copied, deleted


def git(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git"] + cmd, cwd=cwd, capture_output=True, text=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", action="store_true", help="Auto-commit in gitlab/wolf after sync")
    args = parser.parse_args()

    wolf_root = Path(__file__).resolve().parent.parent
    gitlab_root = wolf_root / "gitlab" / "wolf"

    if not (gitlab_root / ".git").exists():
        sys.exit(f"ERROR: {gitlab_root} is not a git repo.")

    print(f"Syncing {wolf_root} -> {gitlab_root} ...")
    copied, deleted = sync(wolf_root, gitlab_root)
    print(f"Sync done: {copied} copied, {deleted} deleted.")

    if args.commit:
        result = git(["status", "--porcelain"], cwd=gitlab_root)
        if not result.stdout.strip():
            print("Nothing to commit in gitlab/wolf.")
            return

        log = git(["log", "-1", "--pretty=%h %s"], cwd=wolf_root)
        source_info = log.stdout.strip()

        git(["add", "-A"], cwd=gitlab_root)
        git(["commit", "-m", f"sync: [{source_info}]"], cwd=gitlab_root)
        print(f"\nCommitted in gitlab/wolf.")
        print("Deploy: cd gitlab/wolf && git push")


if __name__ == "__main__":
    main()
