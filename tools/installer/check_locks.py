"""Compare the four venvs with their lock files. Standard library only.

Run from the repo root with the system Python or any venv:

    python tools/installer/check_locks.py
    python tools/installer/check_locks.py --write
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PAIRS = (
    (".venv", "requirements.lock"),
    (".venvs/hyworld", "tools/env_locks/hyworld.txt"),
    (".venvs/seedvr2", "tools/env_locks/seedvr2.txt"),
    (".venvs/difix", "tools/env_locks/difix.txt"),
)
SKIP = {"pip", "setuptools", "wheel"}
NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.\-]*)(==| @ )(.*)$")
EGG_RE = re.compile(r"#egg=([A-Za-z0-9_.\-]+)")


def norm(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def parse_line(line: str) -> tuple[str, str | None] | None:
    """Return (normalized name, version or None for a URL install)."""
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    if text.startswith("-e "):
        match = EGG_RE.search(text)
        name = norm(match.group(1)) if match else norm(text[3:].split("/")[-1])
        return None if name in SKIP else (name, None)
    match = NAME_RE.match(text)
    if not match:
        return ("__unparsed__", text)
    name = norm(match.group(1))
    if name in SKIP:
        return None
    version = match.group(3).strip() if match.group(2) == "==" else None
    return name, version


def read_lock(path: Path) -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        item = parse_line(line)
        if item is not None:
            found[item[0]] = item[1]
    return found


def freeze(venv: Path) -> tuple[dict[str, str | None], list[str]]:
    python = venv / "Scripts" / "python.exe"
    if not python.is_file():
        raise SystemExit(f"missing {python}")
    proc = subprocess.run(
        [str(python), "-m", "pip", "freeze", "--all"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"pip freeze failed in {venv}:\n{proc.stderr}")
    found: dict[str, str | None] = {}
    lines: list[str] = []
    for raw in proc.stdout.splitlines():
        item = parse_line(raw)
        if item is None:
            continue
        found[item[0]] = item[1]
        lines.append(raw.strip())
    return found, lines


def compare(lock: dict[str, str | None], live: dict[str, str | None]) -> list[str]:
    lines: list[str] = []
    for name in sorted(set(lock) | set(live)):
        if name not in live:
            lines.append(f"MISSING {name}")
        elif name not in lock:
            lines.append(f"EXTRA {name}")
        elif lock[name] != live[name] and (lock[name] is not None or live[name] is not None):
            # URL installs (version None on both sides) match by name only.
            old = lock[name] if lock[name] is not None else "@ url"
            new = live[name] if live[name] is not None else "@ url"
            if old != new:
                lines.append(f"CHANGED {name} {old} -> {new}")
                lines.append("test on a Smart App Control PC before shipping")
    return lines


def write_lock(path: Path, lines: list[str]) -> None:
    ordered = sorted(lines, key=lambda line: parse_line(line)[0])  # type: ignore[index]
    path.write_text("\n".join(ordered) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare venvs with lock files")
    parser.add_argument("--write", action="store_true", help="rewrite each lock from its venv")
    args = parser.parse_args(argv)
    worst = 0
    for rel_venv, rel_lock in PAIRS:
        venv = REPO / rel_venv
        lock_path = REPO / rel_lock
        live, raw = freeze(venv)
        if args.write:
            write_lock(lock_path, raw)
            print(f"{rel_venv}: wrote {len(raw)} packages to {rel_lock}")
            continue
        if not lock_path.is_file():
            print(f"{rel_venv}: MISSING lock {rel_lock}")
            worst = 1
            continue
        diff = compare(read_lock(lock_path), live)
        if diff:
            worst = 1
            print(f"{rel_venv}:")
            for line in diff:
                print(f"  {line}")
        else:
            print(f"{rel_venv}: OK ({len(live)} packages)")
    return worst


if __name__ == "__main__":
    sys.exit(main())
