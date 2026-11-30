"""List program files that Smart App Control or antivirus will not load.

Standard library only. Windows only. Run it with any Python 3.

  python sac_census.py installed D:\\VotionSplat
      Scan every .dll/.pyd/.exe in an installed copy.

  python sac_census.py wheels scipy==1.15.3 scipy==1.16.3
      Download each wheel (no install), unpack it, and scan it.
      Use this to test a version before we ship it.

The report is printed and also written to sac_census.txt next to this file.
Exit code 0 means nothing was blocked. 1 means at least one file was blocked.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import defaultdict
from ctypes import wintypes
from pathlib import Path

SKIP_DIRS = {"models", "outputs", ".hf_cache"}
NATIVE = {".dll", ".pyd", ".exe"}
BLOCKED = {4551: "APP_CONTROL", 1260: "APP_CONTROL", 225: "ANTIVIRUS", 226: "ANTIVIRUS"}
IGNORED_CODES = {193}  # 32-bit or ARM helper files; they never load in a 64-bit process

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.SetErrorMode.argtypes = [wintypes.UINT]
_k32.SetErrorMode.restype = wintypes.UINT
_k32.LoadLibraryExW.argtypes = [wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD]
_k32.LoadLibraryExW.restype = wintypes.HMODULE
_k32.FreeLibrary.argtypes = [wintypes.HMODULE]
_k32.FreeLibrary.restype = wintypes.BOOL


def try_load(path: Path) -> int:
    text = str(path)
    if len(text) >= 240 and not text.startswith("\\\\?\\"):
        text = "\\\\?\\" + text
    handle = _k32.LoadLibraryExW(text, None, 0x1)
    if handle:
        _k32.FreeLibrary(handle)
        return 0
    return ctypes.get_last_error() or 1


def scan(root: Path) -> tuple[int, list[tuple[str, int]]]:
    _k32.SetErrorMode(0x0001 | 0x8000)
    seen = 0
    bad: list[tuple[str, int]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            if name.lower() == "unins000.exe" or Path(name).suffix.lower() not in NATIVE:
                continue
            seen += 1
            if seen % 500 == 0:
                print(f"  scanned {seen}", flush=True)
            path = Path(dirpath) / name
            code = try_load(path)
            if code and code not in IGNORED_CODES:
                bad.append((path.relative_to(root).as_posix(), code))
    return seen, bad


def package_of(rel: str) -> str:
    parts = rel.split("/")
    if "site-packages" in parts:
        index = parts.index("site-packages")
        venv = "/".join(parts[:index - 1]) if index >= 2 else ""
        pkg = parts[index + 1] if len(parts) > index + 1 else ""
        return f"{venv}: {pkg}".strip(": ")
    return "/".join(parts[:2])


def report_lines(title: str, seen: int, bad: list[tuple[str, int]]) -> list[str]:
    lines = [f"== {title}: {seen} native files, {len(bad)} blocked or unloadable"]
    groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for rel, code in bad:
        groups[package_of(rel)].append((rel, code))
    for pkg in sorted(groups):
        items = groups[pkg]
        kinds = sorted({BLOCKED.get(code, f"ERROR_{code}") for _, code in items})
        lines.append(f"  BLOCKED {pkg}: {len(items)} file(s) [{', '.join(kinds)}]")
        for rel, code in items[:8]:
            lines.append(f"      {rel}  (code {code})")
        if len(items) > 8:
            lines.append(f"      ... and {len(items) - 8} more")
    if not bad:
        lines.append("  OK nothing blocked")
    return lines


def census_installed(app: Path) -> list[str]:
    if not app.is_dir():
        return [f"== {app}: folder not found"]
    print(f"Scanning {app} (this takes a few minutes)", flush=True)
    seen, bad = scan(app)
    return report_lines(str(app), seen, bad)


def census_wheels(specs: list[str]) -> list[str]:
    out: list[str] = []
    tmp = Path(tempfile.mkdtemp(prefix="sac_census_"))
    try:
        for spec in specs:
            dest = tmp / spec.replace("==", "_").replace("/", "_")
            dest.mkdir(parents=True)
            print(f"Downloading {spec}", flush=True)
            cmd = [
                sys.executable, "-m", "pip", "download", spec, "--no-deps",
                "--only-binary=:all:", "--platform", "win_amd64", "--python-version", "3.12",
                "--implementation", "cp", "--abi", "cp312", "--abi", "abi3", "--abi", "none",
                "-d", str(dest), "-q",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            wheels = list(dest.glob("*.whl"))
            if result.returncode != 0 or not wheels:
                out.append(f"== {spec}: DOWNLOAD FAILED {result.stderr.strip()[-200:]}")
                continue
            unpack = dest / "x"
            with zipfile.ZipFile(wheels[0]) as zf:
                zf.extractall(unpack)
            seen, bad = scan(unpack)
            out.extend(report_lines(spec, seen, bad))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] not in ("installed", "wheels"):
        print(__doc__)
        return 2
    if argv[1] == "installed":
        lines = census_installed(Path(argv[2]))
    else:
        lines = census_wheels(argv[2:])
    text = "\n".join(lines)
    print("\n" + text)
    try:
        (Path(__file__).resolve().parent / "sac_census.txt").write_text(text + "\n", encoding="utf-8")
    except OSError:
        pass
    return 1 if any("BLOCKED " in line or "DOWNLOAD FAILED" in line for line in lines) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
