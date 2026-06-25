from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


DEFAULT_TARGETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("PPO_7", ("ppo_7",)),
    ("PPO_20", ("ppo_20",)),
    ("TQC", ("tqc", "final")),
    ("SAC", ("sac", "best")),
)


def find_event_dirs(root: Path) -> list[Path]:
    event_dirs: list[Path] = []
    if not root.exists():
        return event_dirs

    for path in root.rglob("events.out.tfevents*"):
        if path.is_file():
            event_dirs.append(path.parent)

    # Stable order helps keep TensorBoard runs predictable.
    seen: set[Path] = set()
    unique_dirs: list[Path] = []
    for path in sorted(event_dirs):
        if path not in seen:
            seen.add(path)
            unique_dirs.append(path)
    return unique_dirs


def pick_logdirs(
    search_roots: list[Path], targets: list[tuple[str, tuple[str, ...]]]
) -> dict[str, Path]:
    label_map: dict[str, Path] = {}

    for root in search_roots:
        for event_dir in find_event_dirs(root):
            event_dir_str = str(event_dir).lower()
            for label, aliases in targets:
                if label in label_map:
                    continue
                if any(alias in event_dir_str for alias in aliases):
                    label_map[label] = event_dir
    return label_map


def build_logdir_spec(label_map: dict[str, Path]) -> str:
    parts = [f"{label}:{path}" for label, path in label_map.items()]
    return ",".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Find PPO/TQC/SAC TensorBoard runs and launch a shared comparison view."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the TensorBoard command instead of launching it.",
    )
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        help="Search root for TensorBoard event files. Can be passed multiple times.",
    )
    parser.add_argument(
        "--label",
        action="append",
        dest="labels",
        help="Run label to search for. Can be passed multiple times.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    env_roots = os.environ.get("TB_SEARCH_ROOTS")
    search_roots = [repo_root]
    if env_roots:
        search_roots.extend(Path(item.strip()) for item in env_roots.split(",") if item.strip())
    if args.roots:
        search_roots.extend(Path(item) for item in args.roots)

    if args.labels:
        targets = tuple((label, (label.lower(),)) for label in args.labels)
    else:
        targets = DEFAULT_TARGETS

    label_map = pick_logdirs(search_roots, list(targets))

    if not label_map:
        print("No matching TensorBoard event directories were found.")
        print("Set TB_SEARCH_ROOTS or pass --root to include the folders that contain PPO/TQC/SAC logs.")
        return 1

    spec = build_logdir_spec(label_map)
    tensorboard_exe = Path(os.environ.get("TENSORBOARD_EXE", r"C:\Can_Programlarim\Akilli_Sera\sera_env\Scripts\tensorboard.exe"))
    command = [str(tensorboard_exe), "--logdir_spec", spec]

    print("Selected runs:")
    for label, path in label_map.items():
        print(f"  {label}: {path}")
    print()
    print("TensorBoard command:")
    print(" ".join(command))

    if args.dry_run:
        return 0

    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())