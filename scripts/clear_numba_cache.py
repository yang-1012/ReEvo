#!/usr/bin/env python3
"""Safely remove Numba disk-cache artifacts from this repository.

Changing values in ``problems/hypersonic_pso/config.py`` does not invalidate
Numba functions that captured those values as compiled module constants.  Run
this script before starting a new Python process after changing the config.

Examples:
    python scripts/clear_numba_cache.py --dry-run
    python scripts/clear_numba_cache.py
    python scripts/clear_numba_cache.py --all-problems
    python scripts/clear_numba_cache.py problems/hypersonic_pso
"""

from __future__ import annotations

import argparse
import sys

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = REPO_ROOT / "problems" / "hypersonic_pso"
NUMBA_CACHE_SUFFIXES = {".nbc", ".nbi"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Delete Numba .nbc/.nbi cache files. By default only the shared "
            "hypersonic trajectory implementation is scanned."
        )
    )
    parser.add_argument(
        "targets",
        nargs="*",
        metavar="PATH",
        help=(
            "repository-relative file or directory to scan; defaults to "
            "problems/hypersonic_pso"
        ),
    )
    parser.add_argument(
        "--all-problems",
        action="store_true",
        help="scan the entire problems directory instead of the default target",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show matching files without deleting them",
    )
    args = parser.parse_args()
    if args.all_problems and args.targets:
        parser.error("--all-problems cannot be combined with explicit targets")
    return args


def resolve_repo_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()

    try:
        path.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ValueError(f"target is outside the repository: {path}") from exc
    return path


def find_cache_files(target: Path) -> list[Path]:
    if not target.exists():
        return []
    if target.is_file():
        return [target] if target.suffix in NUMBA_CACHE_SUFFIXES else []
    return sorted(
        path
        for path in target.rglob("*")
        if path.is_file() and path.suffix in NUMBA_CACHE_SUFFIXES
    )


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def main() -> int:
    args = parse_args()

    try:
        if args.all_problems:
            targets = [resolve_repo_path("problems")]
        elif args.targets:
            targets = [resolve_repo_path(raw_path) for raw_path in args.targets]
        else:
            targets = [DEFAULT_TARGET.resolve()]
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    missing_targets = [target for target in targets if not target.exists()]
    for target in missing_targets:
        print(f"Warning: target does not exist: {display_path(target)}", file=sys.stderr)

    cache_files = sorted(
        {cache_file for target in targets for cache_file in find_cache_files(target)}
    )
    if not cache_files:
        print("No Numba cache files found.")
        return 0

    action = "Would delete" if args.dry_run else "Deleting"
    for cache_file in cache_files:
        print(f"{action}: {display_path(cache_file)}")
        if not args.dry_run:
            cache_file.unlink()

    verb = "found" if args.dry_run else "deleted"
    print(f"Numba cache files {verb}: {len(cache_files)}")
    if not args.dry_run:
        print("Start a new Python process before rerunning the optimization.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
