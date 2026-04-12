from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

BYTES_PER_MB = 1_048_576
DEFAULT_BATCH_MB = 200.0
DEFAULT_MAX_FILE_MB = 95.0
DEFAULT_STAGE_CHUNK_SIZE = 200


class GitCommandError(RuntimeError):
    """Raised when a git command fails."""

    def __init__(self, command: Sequence[str], stderr: str, returncode: int) -> None:
        message = f"Command failed ({returncode}): {' '.join(command)}"
        if stderr.strip():
            message = f"{message}\n{stderr.strip()}"
        super().__init__(message)
        self.command = list(command)
        self.stderr = stderr
        self.returncode = returncode


@dataclass(frozen=True)
class CommandResult:
    stdout: str
    stderr: str
    returncode: int


@dataclass(frozen=True)
class ChangeItem:
    status: str
    display_path: Path
    stage_paths: tuple[str, ...]
    size_bytes: int

    @property
    def is_deletion(self) -> bool:
        return "D" in self.status


@dataclass(frozen=True)
class BatchPlan:
    index: int
    items: tuple[ChangeItem, ...]
    total_bytes: int


@dataclass(frozen=True)
class PushConfig:
    repo_root: Path
    remote: str
    branch: str
    batch_bytes: int
    max_file_bytes: int
    dry_run: bool
    commit_prefix: str
    stage_chunk_size: int


@dataclass(frozen=True)
class PushOutcome:
    pushed_batches: int
    pushed_items: int
    skipped_items: tuple[ChangeItem, ...]


def format_mb(size_bytes: int) -> str:
    return f"{size_bytes / BYTES_PER_MB:.1f} MB"


def build_progress(current: int, total: int, width: int = 30) -> str:
    if total <= 0:
        filled = 0
    else:
        filled = int(width * current / total)
    return f"[{'#' * filled}{'.' * (width - filled)}] {current}/{total}"


def run_command(command: Sequence[str], cwd: Path, check: bool = True) -> CommandResult:
    try:
        completed = subprocess.run(
            list(command),
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"Unable to run command: {' '.join(command)}\n{exc}") from exc

    result = CommandResult(
        stdout=completed.stdout,
        stderr=completed.stderr,
        returncode=completed.returncode,
    )
    if check and result.returncode != 0:
        raise GitCommandError(command, result.stderr, result.returncode)
    return result


def git(repo_root: Path, args: Sequence[str], check: bool = True) -> CommandResult:
    return run_command(["git", *args], cwd=repo_root, check=check)


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than 0")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than 0")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Push local git changes in safe size-limited batches, while respecting .gitignore."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the git repository root. Defaults to the parent of this script directory.",
    )
    parser.add_argument(
        "--remote",
        default="origin",
        help="Remote name to push to. Default: origin.",
    )
    parser.add_argument(
        "--branch",
        default="",
        help="Branch to push to. Defaults to the current checked-out branch.",
    )
    parser.add_argument(
        "--batch-mb",
        type=positive_float,
        default=DEFAULT_BATCH_MB,
        help=f"Maximum total batch size in MB. Default: {DEFAULT_BATCH_MB}.",
    )
    parser.add_argument(
        "--max-file-mb",
        type=positive_float,
        default=DEFAULT_MAX_FILE_MB,
        help=f"Skip individual files above this size in MB. Default: {DEFAULT_MAX_FILE_MB}.",
    )
    parser.add_argument(
        "--commit-prefix",
        default="Batch upload",
        help="Commit message prefix for generated commits.",
    )
    parser.add_argument(
        "--stage-chunk-size",
        type=positive_int,
        default=DEFAULT_STAGE_CHUNK_SIZE,
        help=f"Maximum number of paths per git add call. Default: {DEFAULT_STAGE_CHUNK_SIZE}.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the batch plan without staging, committing, or pushing.",
    )
    return parser.parse_args()


def ensure_git_repository(repo_root: Path) -> None:
    result = git(repo_root, ["rev-parse", "--show-toplevel"], check=False)
    if result.returncode != 0:
        raise RuntimeError(f"{repo_root} is not a git repository.")


def detect_current_branch(repo_root: Path) -> str:
    result = git(repo_root, ["branch", "--show-current"])
    branch = result.stdout.strip()
    if not branch:
        raise RuntimeError("Unable to determine the current git branch.")
    return branch


def ensure_remote_exists(repo_root: Path, remote: str) -> None:
    result = git(repo_root, ["remote"])
    remotes = {line.strip() for line in result.stdout.splitlines() if line.strip()}
    if remote not in remotes:
        raise RuntimeError(f"Git remote '{remote}' was not found in this repository.")


def parse_status_entries(repo_root: Path) -> list[ChangeItem]:
    result = git(repo_root, ["status", "--porcelain=v1", "-z", "--untracked-files=all"])
    entries = result.stdout.split("\0")
    changes: list[ChangeItem] = []
    index = 0

    while index < len(entries):
        entry = entries[index]
        index += 1
        if not entry:
            continue
        if len(entry) < 4:
            continue

        status = entry[:2]
        first_path = entry[3:]
        stage_paths: tuple[str, ...]
        display_path_text = first_path

        if "R" in status or "C" in status:
            if index >= len(entries):
                raise RuntimeError("Malformed git status output for rename or copy entry.")
            second_path = entries[index]
            index += 1
            display_path_text = second_path
            stage_paths = (first_path, second_path)
        else:
            stage_paths = (first_path,)

        display_path = repo_root / display_path_text
        size_bytes = 0
        if "D" not in status and display_path.exists() and display_path.is_file():
            size_bytes = display_path.stat().st_size

        changes.append(
            ChangeItem(
                status=status,
                display_path=display_path,
                stage_paths=stage_paths,
                size_bytes=size_bytes,
            )
        )

    return changes


def split_changes(
    changes: Sequence[ChangeItem],
    max_file_bytes: int,
) -> tuple[list[ChangeItem], list[ChangeItem]]:
    eligible: list[ChangeItem] = []
    skipped: list[ChangeItem] = []

    for item in changes:
        if item.size_bytes > max_file_bytes:
            skipped.append(item)
        else:
            eligible.append(item)

    eligible.sort(key=lambda item: (item.size_bytes, str(item.display_path).lower()))
    skipped.sort(key=lambda item: (item.size_bytes, str(item.display_path).lower()))
    return eligible, skipped


def make_batches(changes: Sequence[ChangeItem], batch_bytes: int) -> list[BatchPlan]:
    batches: list[BatchPlan] = []
    current_items: list[ChangeItem] = []
    current_bytes = 0

    for item in changes:
        next_size = current_bytes + item.size_bytes
        if current_items and next_size > batch_bytes:
            batches.append(
                BatchPlan(
                    index=len(batches) + 1,
                    items=tuple(current_items),
                    total_bytes=current_bytes,
                )
            )
            current_items = []
            current_bytes = 0

        current_items.append(item)
        current_bytes += item.size_bytes

    if current_items:
        batches.append(
            BatchPlan(
                index=len(batches) + 1,
                items=tuple(current_items),
                total_bytes=current_bytes,
            )
        )

    return batches


def unique_stage_paths(items: Iterable[ChangeItem]) -> list[str]:
    ordered_paths: list[str] = []
    seen: set[str] = set()
    for item in items:
        for stage_path in item.stage_paths:
            if stage_path not in seen:
                seen.add(stage_path)
                ordered_paths.append(stage_path)
    return ordered_paths


def print_header(config: PushConfig) -> None:
    print(f"Repository : {config.repo_root}")
    print(f"Remote     : {config.remote}")
    print(f"Branch     : {config.branch}")
    print(f"Batch limit: {format_mb(config.batch_bytes)}")
    print(f"Max file   : {format_mb(config.max_file_bytes)}")
    print(f"Dry run    : {config.dry_run}")


def print_skipped(skipped: Sequence[ChangeItem], repo_root: Path) -> None:
    if not skipped:
        return
    print()
    print(f"Skipping {len(skipped)} file(s) above the max file size:")
    for item in skipped:
        rel_path = item.display_path.relative_to(repo_root)
        print(f"  {format_mb(item.size_bytes):>8}  {rel_path}")


def print_batch_plan(batches: Sequence[BatchPlan], repo_root: Path) -> None:
    total_batches = len(batches)
    for batch in batches:
        print()
        print("=" * 72)
        print(
            f"Batch {batch.index}/{total_batches} | "
            f"{len(batch.items)} change(s) | {format_mb(batch.total_bytes)}"
        )
        print("=" * 72)
        for item_index, item in enumerate(batch.items, start=1):
            rel_path = item.display_path.relative_to(repo_root)
            size_display = format_mb(item.size_bytes)
            print(
                f"  {build_progress(item_index, len(batch.items))} "
                f"{size_display:>8}  {item.status}  {rel_path}"
            )


def stage_batch(repo_root: Path, batch: BatchPlan, stage_chunk_size: int) -> None:
    stage_paths = unique_stage_paths(batch.items)
    for start in range(0, len(stage_paths), stage_chunk_size):
        chunk = stage_paths[start : start + stage_chunk_size]
        git(repo_root, ["add", "-A", "--", *chunk])


def commit_batch(repo_root: Path, batch: BatchPlan, total_batches: int, commit_prefix: str) -> None:
    status = git(repo_root, ["status", "--porcelain"])
    if not status.stdout.strip():
        print("No changes were staged for this batch. Skipping commit.")
        return

    message = (
        f"{commit_prefix} {batch.index}/{total_batches}: "
        f"{len(batch.items)} change(s), {format_mb(batch.total_bytes)}"
    )
    git(repo_root, ["commit", "-m", message])


def push_batch(repo_root: Path, remote: str, branch: str) -> None:
    git(repo_root, ["push", remote, branch])


def execute_batches(config: PushConfig, batches: Sequence[BatchPlan]) -> int:
    total_batches = len(batches)
    total_items = sum(len(batch.items) for batch in batches)
    pushed_items = 0

    for batch in batches:
        print()
        print(
            f"Processing batch {batch.index}/{total_batches} "
            f"({len(batch.items)} change(s), {format_mb(batch.total_bytes)})"
        )

        if config.dry_run:
            pushed_items += len(batch.items)
            print("Dry-run mode: skipping git add, commit, and push.")
            print(
                f"Overall progress: {build_progress(pushed_items, total_items)} "
                f"planned changes"
            )
            continue

        stage_batch(config.repo_root, batch, config.stage_chunk_size)
        commit_batch(config.repo_root, batch, total_batches, config.commit_prefix)
        push_batch(config.repo_root, config.remote, config.branch)

        pushed_items += len(batch.items)
        print(
            f"Overall progress: {build_progress(pushed_items, total_items)} "
            f"pushed changes"
        )

    return pushed_items


def build_config(args: argparse.Namespace) -> PushConfig:
    repo_root = args.repo_root.resolve()
    ensure_git_repository(repo_root)
    branch = args.branch or detect_current_branch(repo_root)
    ensure_remote_exists(repo_root, args.remote)
    return PushConfig(
        repo_root=repo_root,
        remote=args.remote,
        branch=branch,
        batch_bytes=int(args.batch_mb * BYTES_PER_MB),
        max_file_bytes=int(args.max_file_mb * BYTES_PER_MB),
        dry_run=args.dry_run,
        commit_prefix=args.commit_prefix.strip() or "Batch upload",
        stage_chunk_size=args.stage_chunk_size,
    )


def main() -> int:
    args = parse_args()
    config = build_config(args)
    print_header(config)

    print()
    print("Scanning git status for eligible changes...")
    changes = parse_status_entries(config.repo_root)
    eligible, skipped = split_changes(changes, config.max_file_bytes)

    if not changes:
        print("No local changes detected. Nothing to push.")
        return 0

    print(f"Found {len(changes)} total change(s).")
    print(f"Eligible changes: {len(eligible)}")
    print(f"Skipped changes : {len(skipped)}")
    print_skipped(skipped, config.repo_root)

    if not eligible:
        print()
        print("No eligible changes remain after size filtering.")
        return 2 if skipped else 0

    batches = make_batches(eligible, config.batch_bytes)
    print()
    print(
        f"Prepared {len(batches)} batch(es) with a total of "
        f"{format_mb(sum(batch.total_bytes for batch in batches))}."
    )
    print_batch_plan(batches, config.repo_root)

    pushed_items = execute_batches(config, batches)

    print()
    print("=" * 72)
    if config.dry_run:
        print(f"Dry run complete. Planned {pushed_items} eligible change(s) across {len(batches)} batch(es).")
        if skipped:
            print("Some files would still be skipped because they exceed the max file size threshold.")
            print("Increase --max-file-mb or handle those files separately if they must be pushed.")
            print("=" * 72)
            return 2
        print("All eligible local changes are covered by the current batch plan.")
        print("=" * 72)
        return 0

    print(f"Push complete. Uploaded {pushed_items} eligible change(s) across {len(batches)} batch(es).")
    if skipped:
        print("Some files were skipped because they exceeded the max file size threshold.")
        print("Increase --max-file-mb or handle those files separately if they must be pushed.")
        print("=" * 72)
        return 2

    print("All eligible local changes were pushed successfully.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GitCommandError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

