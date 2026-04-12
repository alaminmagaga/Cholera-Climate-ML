"""
push_in_batches.py
------------------
Pushes local project files to GitHub in small safe batches.

Usage:
    python scripts/push_in_batches.py
    python scripts/push_in_batches.py --dry-run
    python scripts/push_in_batches.py --batch-mb 100 --max-file-mb 50
    python scripts/push_in_batches.py --repo-root "c:/path/to/repo" --branch master
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


# ── helpers ──────────────────────────────────────────────────────────────────

def run(cmd: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True,
        check=check, encoding="utf-8", errors="replace"
    )


def git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    return run(["git"] + args, cwd=cwd, check=check)


def mb(size_bytes: int) -> float:
    return size_bytes / 1_048_576


def bar(done: int, total: int, width: int = 30) -> str:
    filled = int(width * done / total) if total else 0
    return f"[{'#' * filled}{'.' * (width - filled)}] {done}/{total}"


# ── core logic ────────────────────────────────────────────────────────────────

def get_untracked_and_modified(repo: Path) -> list[Path]:
    """Return all files git sees as untracked or modified (respects .gitignore)."""
    result = git(["status", "--porcelain", "-u"], repo)
    files: list[Path] = []
    for line in result.stdout.splitlines():
        if len(line) < 4:
            continue
        status = line[:2].strip()
        raw = line[3:].strip().strip('"')
        # handle renames: "old -> new"
        if " -> " in raw:
            raw = raw.split(" -> ")[-1]
        p = repo / raw
        if p.exists() and status not in ("D", "DD"):
            files.append(p)
    return files


def is_ignored(path: Path, repo: Path) -> bool:
    result = git(["check-ignore", "-q", str(path)], repo, check=False)
    return result.returncode == 0


def collect_eligible_files(
    repo: Path,
    max_file_mb: float,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """
    Walk the working tree for untracked/modified files.
    Returns (eligible, skipped_large).
    """
    candidates = get_untracked_and_modified(repo)

    eligible: list[tuple[Path, int]] = []
    skipped: list[tuple[Path, int]] = []

    for p in candidates:
        if not p.is_file():
            continue
        size = p.stat().st_size
        if mb(size) > max_file_mb:
            skipped.append((p, size))
        else:
            eligible.append((p, size))

    # sort by size ascending so small files fill batches tightly
    eligible.sort(key=lambda x: x[1])
    return eligible, skipped


def make_batches(
    files: list[tuple[Path, int]],
    batch_bytes: int,
) -> list[list[tuple[Path, int]]]:
    """Split files into batches where each batch total <= batch_bytes."""
    batches: list[list[tuple[Path, int]]] = []
    current: list[tuple[Path, int]] = []
    current_size = 0

    for f, size in files:
        if current and current_size + size > batch_bytes:
            batches.append(current)
            current = []
            current_size = 0
        current.append((f, size))
        current_size += size

    if current:
        batches.append(current)

    return batches


def push_batch(
    repo: Path,
    batch: list[tuple[Path, int]],
    batch_num: int,
    total_batches: int,
    branch: str,
    dry_run: bool,
) -> bool:
    """Stage, commit, and push one batch. Returns True on success."""

    print(f"\n{'='*60}")
    print(f"  Batch {batch_num}/{total_batches} — "
          f"{len(batch)} files — "
          f"{mb(sum(s for _, s in batch)):.1f} MB")
    print(f"{'='*60}")

    rel_paths = [str(p.relative_to(repo)) for p, _ in batch]

    for i, (p, size) in enumerate(batch, 1):
        rel = p.relative_to(repo)
        print(f"  {bar(i, len(batch))}  {mb(size):6.1f} MB  {rel}")

    if dry_run:
        print("  [dry-run] skipping git add / commit / push")
        return True

    # stage files
    print("\n  Staging files...")
    # add in sub-batches of 200 paths to avoid ARG_MAX issues
    chunk = 200
    for i in range(0, len(rel_paths), chunk):
        git(["add", "--"] + rel_paths[i:i + chunk], repo)

    # check if there's anything to commit
    status = git(["status", "--porcelain"], repo)
    if not status.stdout.strip():
        print("  Nothing new to commit in this batch — skipping.")
        return True

    msg = f"Batch upload {batch_num}/{total_batches}: {len(batch)} files ({mb(sum(s for _,s in batch)):.1f} MB)"
    print(f"  Committing: {msg}")
    git(["commit", "-m", msg], repo)

    print(f"  Pushing to origin/{branch}...")
    result = git(["push", "origin", branch], repo, check=False)
    if result.returncode != 0:
        print(f"  ERROR pushing batch {batch_num}:\n{result.stderr}")
        return False

    print(f"  Batch {batch_num} pushed successfully.")
    return True


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Push project files to GitHub in safe size-limited batches."
    )
    p.add_argument(
        "--repo-root", type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Root of the git repository (default: parent of this script's directory)"
    )
    p.add_argument(
        "--branch", default="master",
        help="Remote branch to push to (default: master)"
    )
    p.add_argument(
        "--batch-mb", type=float, default=200,
        help="Max total MB per batch/push (default: 200)"
    )
    p.add_argument(
        "--max-file-mb", type=float, default=95,
        help="Skip individual files larger than this many MB (default: 95)"
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be done without actually committing or pushing"
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo: Path = args.repo_root.resolve()
    batch_bytes = int(args.batch_mb * 1_048_576)

    print(f"Repository : {repo}")
    print(f"Branch     : {args.branch}")
    print(f"Batch limit: {args.batch_mb} MB")
    print(f"Max file   : {args.max_file_mb} MB")
    print(f"Dry run    : {args.dry_run}")

    # verify it's a git repo
    result = git(["rev-parse", "--git-dir"], repo, check=False)
    if result.returncode != 0:
        print(f"ERROR: {repo} is not a git repository.")
        sys.exit(1)

    print("\nScanning for untracked / modified files...")
    eligible, skipped = collect_eligible_files(repo, args.max_file_mb)

    if skipped:
        print(f"\n  Skipping {len(skipped)} file(s) above {args.max_file_mb} MB:")
        for p, size in skipped:
            print(f"    {mb(size):7.1f} MB  {p.relative_to(repo)}")

    if not eligible:
        print("\nNo eligible files to push. Repository is up to date.")
        return

    total_size = sum(s for _, s in eligible)
    print(f"\n  {len(eligible)} eligible files — {mb(total_size):.1f} MB total")

    batches = make_batches(eligible, batch_bytes)
    print(f"  Split into {len(batches)} batch(es) of up to {args.batch_mb} MB each\n")

    failed_batches: list[int] = []

    for i, batch in enumerate(batches, 1):
        success = push_batch(
            repo=repo,
            batch=batch,
            batch_num=i,
            total_batches=len(batches),
            branch=args.branch,
            dry_run=args.dry_run,
        )
        if not success:
            failed_batches.append(i)

    print(f"\n{'='*60}")
    if failed_batches:
        print(f"  DONE with errors. Failed batches: {failed_batches}")
        print("  Re-run the script to retry failed batches.")
        sys.exit(1)
    else:
        if args.dry_run:
            print("  Dry run complete. No changes were made.")
        else:
            print(f"  All {len(batches)} batch(es) pushed successfully.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
