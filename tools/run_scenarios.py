#!/usr/bin/env python3
"""Headless declarative scenario & `.pl1` save-roundtrip runner for OpenKOR.

Runs `.scn` scenarios from `tests/scenarios/` against `openkor-headless` using a
user-supplied retail game directory (`--game-dir` or `$OPENKOR_GAME_DIR`), backing up
and restoring any existing `TRUCK.INI` and `DRIVER.pl1` afterwards.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_DIR = REPO_ROOT / "tests" / "scenarios"
DEFAULT_META_SCENARIO = "full_gauntlet"


def default_headless_exe() -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    return REPO_ROOT / "target" / "release" / f"openkor-headless{suffix}"


def list_scenarios(scenarios_dir: Path = SCENARIOS_DIR) -> list[Path]:
    """Return deterministic ordered list of `.scn` scenarios (01..10 before full_gauntlet)."""
    if not scenarios_dir.is_dir():
        return []
    return sorted(
        scenarios_dir.glob("*.scn"),
        key=lambda p: (1 if p.stem == DEFAULT_META_SCENARIO else 0, p.stem.lower()),
    )


def backup_user_files(game_dir: Path, backup_dir: Path) -> dict[str, Path | None]:
    saved: dict[str, Path | None] = {}
    for fname in ("TRUCK.INI", "DRIVER.pl1"):
        src = game_dir / fname
        if src.is_file():
            dst = backup_dir / fname
            shutil.copy2(src, dst)
            saved[fname] = dst
        else:
            saved[fname] = None
    return saved


def restore_user_files(game_dir: Path, saved: dict[str, Path | None]) -> None:
    for fname, backup in saved.items():
        dst = game_dir / fname
        if backup is not None and backup.is_file():
            shutil.copy2(backup, dst)
        elif dst.is_file():
            dst.unlink()


def run_single_scenario(
    exe: Path,
    game_dir: Path,
    scn_path: Path,
    repeat: int,
    timeout: int,
    snapshot_out: Path | None = None,
) -> bool:
    env = os.environ.copy()
    env["OPENKOR_SCENARIO"] = str(scn_path.resolve())
    env["OPENKOR_SCENARIO_REPEAT"] = str(repeat)
    env["OPENKOR_SCENARIO_FIXED_DT"] = "1"
    if snapshot_out is not None:
        env["OPENKOR_SCENARIO_SNAPSHOT_OUT"] = str(snapshot_out.resolve())

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [str(exe.resolve()), "--game-dir", str(game_dir.resolve())],
            cwd=str(game_dir.resolve()),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        print(f"  FAIL  {scn_path.stem}: timed out after {timeout}s", file=sys.stderr)
        return False

    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        print(
            f"  FAIL  {scn_path.stem} (exit={proc.returncode}, {elapsed:.1f}s)",
            file=sys.stderr,
        )
        if proc.stderr.strip():
            print(proc.stderr.strip(), file=sys.stderr)
        return False

    print(f"  PASS  {scn_path.stem} (repeat={repeat}, {elapsed:.1f}s)")
    return True


def run_save_roundtrip(exe: Path, game_dir: Path, slot_name: str, timeout: int) -> bool:
    """Save a live game into DRIVER.pl1 and reload it in a second headless process."""
    env_save = os.environ.copy()
    env_save["OPENKOR_SAVE_ROUNDTRIP"] = slot_name
    env_save["OPENKOR_SAVE_ROUNDTRIP_EXIT"] = "1"
    env_save["OPENKOR_SCENARIO"] = str((SCENARIOS_DIR / "10_hot_saveload_roundtrip.scn").resolve())

    t0 = time.monotonic()
    p1 = subprocess.run(
        [str(exe.resolve()), "--game-dir", str(game_dir.resolve())],
        cwd=str(game_dir.resolve()),
        env=env_save,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if p1.returncode != 0:
        print(f"  FAIL  save-roundtrip (save step exit={p1.returncode})", file=sys.stderr)
        if p1.stderr.strip():
            print(p1.stderr.strip(), file=sys.stderr)
        return False

    env_load = os.environ.copy()
    env_load["OPENKOR_LOAD_ROUNDTRIP"] = slot_name
    env_load["OPENKOR_SCENARIO"] = str((SCENARIOS_DIR / "10_hot_saveload_roundtrip.scn").resolve())
    p2 = subprocess.run(
        [str(exe.resolve()), "--game-dir", str(game_dir.resolve())],
        cwd=str(game_dir.resolve()),
        env=env_load,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    elapsed = time.monotonic() - t0
    if p2.returncode != 0:
        print(f"  FAIL  save-roundtrip (load step exit={p2.returncode})", file=sys.stderr)
        if p2.stderr.strip():
            print(p2.stderr.strip(), file=sys.stderr)
        return False

    print(f"  PASS  save-roundtrip ({slot_name}, {elapsed:.1f}s)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--game-dir",
        type=Path,
        default=Path(os.environ["OPENKOR_GAME_DIR"]) if os.environ.get("OPENKOR_GAME_DIR") else None,
        help="Path to retail Hard Truck 2: King of the Road directory (or set OPENKOR_GAME_DIR)",
    )
    parser.add_argument(
        "--exe",
        type=Path,
        default=default_headless_exe(),
        help="Path to openkor-headless binary",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Specific scenario stems or .scn paths to run (default: all tests/scenarios/*.scn)",
    )
    parser.add_argument("--repeat", type=int, default=1, help="Scenario repeat count")
    parser.add_argument("--timeout", type=int, default=180, help="Per-scenario timeout in seconds")
    parser.add_argument(
        "--save-roundtrip",
        default=None,
        help="Also run a two-process .pl1 save/load roundtrip using this save slot name",
    )
    args = parser.parse_args()

    if args.game_dir is None or not args.game_dir.is_dir():
        print(
            "ERROR: --game-dir (or OPENKOR_GAME_DIR) must point to a valid retail game directory.",
            file=sys.stderr,
        )
        return 2
    if not args.exe.is_file():
        print(
            f"ERROR: headless binary not found: {args.exe}\n"
            "Build it first: cargo build --release -p openkor-app --bin openkor-headless",
            file=sys.stderr,
        )
        return 2

    if args.scenarios:
        scn_paths: list[Path] = []
        for item in args.scenarios:
            p = Path(item)
            if p.is_file():
                scn_paths.append(p)
            else:
                cand = SCENARIOS_DIR / (item if item.endswith(".scn") else f"{item}.scn")
                if not cand.is_file():
                    print(f"ERROR: scenario not found: {item}", file=sys.stderr)
                    return 2
                scn_paths.append(cand)
    else:
        scn_paths = list_scenarios()

    if not scn_paths and not args.save_roundtrip:
        print("ERROR: no scenarios found to run.", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="openkor_scenarios_") as tmp:
        backup_dir = Path(tmp) / "backup"
        backup_dir.mkdir()
        saved = backup_user_files(args.game_dir, backup_dir)
        ok = True
        try:
            for scn in scn_paths:
                if not run_single_scenario(args.exe, args.game_dir, scn, args.repeat, args.timeout):
                    ok = False
            if args.save_roundtrip:
                if not run_save_roundtrip(args.exe, args.game_dir, args.save_roundtrip, args.timeout):
                    ok = False
        finally:
            restore_user_files(args.game_dir, saved)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
