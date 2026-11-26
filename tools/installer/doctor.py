"""Check an installed VotionSplat tree. Standard library only.

    runtime\\python312\\python.exe tools\\installer\\doctor.py --app-dir <app> --mode install
    python tools\\installer\\doctor.py --scan-dir <folder>
    python tools\\installer\\doctor.py --write-baseline --app-dir <stage>
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import traceback
import winreg
from ctypes import wintypes
from pathlib import Path

SKIP_DIRS = {"models", "outputs", ".hf_cache"}
NATIVE_SUFFIXES = {".dll", ".pyd", ".exe"}
DONT_RESOLVE_DLL_REFERENCES = 0x00000001

TEXT_APP_CONTROL = (
    "Windows Smart App Control or an App Control policy blocked the files listed above. "
    "This VotionSplat build is not code-signed yet. Options: install a later signed release; "
    "on a work PC, ask IT to allow this folder; or turn off Smart App Control in "
    "Windows Security > App & browser control (this lowers a Windows protection, so read "
    "Microsoft's notes first). Then run Start > VotionSplat system check again. "
    "Please report it at https://github.com/TitanothereYik/VotionSplat/issues with this log."
)
TEXT_ANTIVIRUS = (
    "Your antivirus blocked or removed the files listed above. Restore them from quarantine "
    "or add an exclusion for this folder, then reinstall VotionSplat. Models and outputs are kept."
)
TEXT_DAMAGED = (
    "Some files are missing or damaged. Reinstall VotionSplat. Models and outputs are kept."
)
TEXT_IMPORT = (
    "A Python environment failed to start. Reinstall VotionSplat. If it fails again, "
    "report it with this log."
)
TEXT_GPU = (
    "VotionSplat needs an NVIDIA RTX 30-series or newer GPU (RTX A5000/A6000 included) "
    "with driver 570 or newer. Update the driver from nvidia.com and run the system check again."
)

IMPORTS = (
    ("venv", ".venv", "import torch, PySide6, diffusers, huggingface_hub, numpy; assert torch.cuda.is_available()"),
    ("hyworld", ".venvs/hyworld", "import torch, gsplat, fused_ssim, recast, pytorch3d, cupy, numpy; assert torch.cuda.is_available()"),
    ("seedvr2", ".venvs/seedvr2", "import torch, diffusers, numpy; assert torch.cuda.is_available()"),
    ("difix", ".venvs/difix", "import torch, diffusers, numpy; assert torch.cuda.is_available()"),
)
CUDA_ASSERT = "import torch; assert torch.ones(8, device='cuda').sum().item() == 8"
BUNDLED_PREFIX = (
    "import os, sys; home = os.environ['VOTIONSPLAT_PY_HOME']; "
    "assert os.path.samefile(sys.base_prefix, home), sys.base_prefix; "
)

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.SetErrorMode.argtypes = [wintypes.UINT]
_kernel32.SetErrorMode.restype = wintypes.UINT
_kernel32.LoadLibraryExW.argtypes = [wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD]
_kernel32.LoadLibraryExW.restype = wintypes.HMODULE
_kernel32.FreeLibrary.argtypes = [wintypes.HMODULE]
_kernel32.FreeLibrary.restype = wintypes.BOOL


def classify(code: int) -> str:
    if code in (4551, 1260):
        return "BLOCKED_APP_CONTROL"
    if code in (225, 226):
        return "BLOCKED_ANTIVIRUS"
    if code in (2, 3):
        return "MISSING"
    if code == 193:
        return "BAD_IMAGE"
    return f"LOAD_ERROR {code}"


def win_path(path: Path) -> str:
    text = str(path)
    if text.startswith("\\\\?\\"):
        return text
    if len(text) >= 240:
        return "\\\\?\\" + text
    return text


def try_load(path: Path) -> int:
    handle = _kernel32.LoadLibraryExW(win_path(path), None, DONT_RESOLVE_DLL_REFERENCES)
    if handle:
        _kernel32.FreeLibrary(handle)
        return 0
    return ctypes.get_last_error() or 1


def rel_posix(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def iter_native(root: Path, exclude_data_dirs: bool):
    for dirpath, dirnames, filenames in os.walk(root):
        if exclude_data_dirs:
            dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
        for name in filenames:
            if name.lower() == "unins000.exe":
                continue
            if Path(name).suffix.lower() in NATIVE_SUFFIXES:
                yield Path(dirpath) / name


def scan_native(root: Path, baseline: dict[str, int], exclude_data_dirs: bool) -> tuple[list[str], dict[str, int], dict]:
    """Return problem lines, every failure (for a baseline), and counts."""
    _kernel32.SetErrorMode(0x0001 | 0x8000)
    problems: list[str] = []
    failures: dict[str, int] = {}
    seen = 0
    ignored = 0
    for path in iter_native(root, exclude_data_dirs):
        seen += 1
        if seen % 200 == 0:
            print(f"native scan {seen}", flush=True)
        rel = rel_posix(root, path)
        try:
            code = try_load(path)
        except OSError as exc:
            code = int(getattr(exc, "winerror", None) or 0) or 1
        if code == 0:
            continue
        failures[rel] = code
        if baseline.get(rel.lower()) == code:
            ignored += 1
            continue
        problems.append(f"{classify(code)} {rel}")
    print(f"native scan {seen}", flush=True)
    return problems, failures, {"seen": seen, "ignored": ignored, "problems": len(problems)}


def load_baseline(app: Path) -> dict[str, int]:
    path = app / "tools" / "installer" / "doctor_baseline.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("failures", data)
    return {str(key).replace("\\", "/").lower(): int(value) for key, value in raw.items()}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_mutable(rel: str, mutable: set[str]) -> bool:
    key = rel.replace("\\", "/").lower()
    name = Path(key).name
    return key in mutable or name == "pyvenv.cfg" or name.endswith(".pth")


def check_files(app: Path, mode: str) -> tuple[list[str], list[str]]:
    """Return (log lines, problem lines)."""
    manifest_path = app / "install_manifest.json"
    if not manifest_path.is_file():
        return ["INFO no manifest"], []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return ["CHANGED install_manifest.json"], ["CHANGED install_manifest.json"]
    mutable = {str(item).replace("\\", "/").lower() for item in data.get("mutable", [])}
    lines: list[str] = []
    problems: list[str] = []
    seen: set[str] = set()
    for entry in data.get("files", []):
        rel = str(entry["path"]).replace("\\", "/")
        seen.add(rel.lower())
        path = app / rel
        if _is_mutable(rel, mutable):
            if not path.is_file():
                problems.append(f"MISSING {rel}")
            continue
        if not path.is_file():
            problems.append(f"MISSING {rel}")
            continue
        if path.stat().st_size != int(entry["size"]):
            problems.append(f"CHANGED {rel}")
            continue
        digest = entry.get("sha256")
        if mode == "full" and digest and sha256_file(path) != digest:
            problems.append(f"CHANGED {rel}")
    for rel in data.get("mutable", []):
        text = str(rel).replace("\\", "/")
        if text.lower() in seen:
            continue
        if not (app / text).is_file():
            problems.append(f"MISSING {text}")
    lines.extend(problems)
    if not problems:
        lines.append(f"OK {len(data.get('files', []))} files")
    return lines, problems


def check_imports(app: Path, mode: str) -> tuple[list[str], bool]:
    runtime = app / "runtime" / "python312"
    bundled = runtime.is_dir()
    lines: list[str] = []
    failed = False
    env = os.environ.copy()
    env["PYTHONPATH"] = str(app)
    env["VOTIONSPLAT_NO_DEV_TOOLS"] = "1"
    if bundled:
        env["VOTIONSPLAT_PY_HOME"] = str(runtime)
    else:
        env.pop("VOTIONSPLAT_PY_HOME", None)
    for name, rel, code in IMPORTS:
        exe = app / rel / "Scripts" / "python.exe"
        if not exe.is_file():
            failed = True
            lines.append(f"FAIL {name}")
            lines.append(f"    missing: {exe}")
            continue
        full_code = code
        if mode == "full":
            full_code = f"{code}; {CUDA_ASSERT}"
        if bundled:
            full_code = BUNDLED_PREFIX + full_code
        try:
            proc = subprocess.run(
                [str(exe), "-c", full_code],
                cwd=str(app),
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            failed = True
            lines.append(f"FAIL {name} (timeout)")
            tail = ((exc.stdout or "") + (exc.stderr or "")).splitlines()[-15:]
            lines.extend(f"    {item}" for item in tail)
            continue
        except OSError as exc:
            failed = True
            lines.append(f"FAIL {name}")
            lines.append(f"    {exc}")
            continue
        if proc.returncode == 0:
            lines.append(f"PASS {name}")
            continue
        failed = True
        lines.append(f"FAIL {name} (exit {proc.returncode})")
        combined = (proc.stdout or "") + (proc.stderr or "")
        lines.extend(f"    {item}" for item in combined.splitlines()[-15:])
    return lines, failed


def check_gpu() -> tuple[list[str], list[str]]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ["NO_NVIDIA"], ["NO_NVIDIA"]
    if proc.returncode != 0 or not proc.stdout.strip():
        return ["NO_NVIDIA"], ["NO_NVIDIA"]
    line = proc.stdout.strip().splitlines()[0]
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 3:
        return [f"NO_NVIDIA ({line})"], ["NO_NVIDIA"]
    compute = parts[-2]
    driver = parts[-1]
    name = ", ".join(parts[:-2])
    problems: list[str] = []
    try:
        major_text, minor_text = compute.split(".", 1)
        capability = int(major_text) * 10 + int(minor_text[:1])
    except (ValueError, IndexError):
        capability = 0
        problems.append("GPU_UNSUPPORTED")
    try:
        driver_major = int(driver.split(".", 1)[0])
    except (ValueError, IndexError):
        driver_major = 0
        problems.append("DRIVER_OLD")
    if driver_major < 570 and "DRIVER_OLD" not in problems:
        problems.append("DRIVER_OLD")
    if capability < 86 and "GPU_UNSUPPORTED" not in problems:
        problems.append("GPU_UNSUPPORTED")
    detail = f"{name}, {compute}, {driver}"
    if problems:
        return [detail, *problems], problems
    return [f"OK {detail}"], []


def sac_state() -> str:
    try:
        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\CI\Policy",
            0,
            winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
        )
    except OSError:
        return "n/a"
    try:
        value, _kind = winreg.QueryValueEx(key, "VerifiedAndReputablePolicyState")
    except OSError:
        return "n/a"
    finally:
        winreg.CloseKey(key)
    return {0: "off", 1: "on", 2: "evaluation"}.get(int(value), f"unknown {value}")


def what_to_do(file_problems: list[str], native_problems: list[str], import_failed: bool, gpu_problems: list[str]) -> list[str]:
    native_text = "\n".join(native_problems)
    damaged = any(item.startswith(("MISSING", "CHANGED", "BAD_IMAGE")) for item in file_problems)
    damaged = damaged or any(
        item.startswith(("MISSING ", "CHANGED ", "BAD_IMAGE ")) for item in native_problems
    )
    paragraphs: list[str] = []
    if "BLOCKED_APP_CONTROL" in native_text:
        paragraphs.append(TEXT_APP_CONTROL)
    if "BLOCKED_ANTIVIRUS" in native_text:
        paragraphs.append(TEXT_ANTIVIRUS)
    if damaged:
        paragraphs.append(TEXT_DAMAGED)
    if import_failed and not native_problems:
        paragraphs.append(TEXT_IMPORT)
    if gpu_problems:
        paragraphs.append(TEXT_GPU)
    return paragraphs


def write_reports(app: Path, sections: dict[str, list[str]], problems: list[str], advice: list[str]) -> Path:
    count = len(problems)
    header = "RESULT: OK" if count == 0 else f"RESULT: PROBLEMS FOUND ({count})"
    log_lines = [header, ""]
    for name in ("files", "native", "imports", "gpu", "smart_app_control"):
        log_lines.append(name)
        body = sections.get(name) or ["(none)"]
        log_lines.extend(f"  {line}" for line in body)
        log_lines.append("")
    log_lines.append("WHAT TO DO")
    if advice:
        for paragraph in advice:
            log_lines.append(paragraph)
            log_lines.append("")
    else:
        log_lines.append("  (none)")
        log_lines.append("")
    log_path = app / "install_check.log"
    log_path.write_text("\n".join(log_lines), encoding="utf-8", newline="\n")
    payload = {
        "result": "OK" if count == 0 else "PROBLEMS FOUND",
        "count": count,
        "sections": sections,
        "problems": problems,
        "what_to_do": advice,
    }
    (app / "install_check.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return log_path


def run(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(description="VotionSplat install doctor")
    parser.add_argument("--app-dir", type=Path)
    parser.add_argument("--mode", choices=("install", "full"), default="install")
    parser.add_argument("--scan-dir", type=Path)
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args(argv)

    if args.scan_dir is not None:
        root = args.scan_dir.resolve()
        problems, _failures, stats = scan_native(root, {}, False)
        for line in problems:
            print(line)
        print(f"native scan seen={stats['seen']} problems={stats['problems']}")
        print("RESULT: OK" if not problems else f"RESULT: PROBLEMS FOUND ({len(problems)})")
        return 0 if not problems else 1

    if args.app_dir is None:
        parser.error("--app-dir is required unless --scan-dir is set")
    app = args.app_dir.resolve()
    if not app.is_dir():
        raise SystemExit(f"app dir does not exist: {app}")

    if args.write_baseline:
        _problems, failures, stats = scan_native(app, {}, True)
        dest = app / "tools" / "installer" / "doctor_baseline.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps({"failures": failures}, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"baseline wrote {len(failures)} failures ({stats['seen']} native files) to {dest}")
        return 0

    file_lines, file_problems = check_files(app, args.mode)
    native_problems, _failures, stats = scan_native(app, load_baseline(app), True)
    native_lines = list(native_problems)
    native_lines.append(
        f"OK {stats['seen']} native files, {stats['ignored']} ignored from baseline, {stats['problems']} problems"
    )
    import_lines, import_failed = check_imports(app, args.mode)
    gpu_lines, gpu_problems = check_gpu()
    sac = sac_state()
    advice = what_to_do(file_problems, native_problems, import_failed, gpu_problems)
    import_problems = [line for line in import_lines if line.startswith("FAIL ")]
    problems = file_problems + native_problems + import_problems + gpu_problems
    sections = {
        "files": file_lines,
        "native": native_lines,
        "imports": import_lines,
        "gpu": gpu_lines,
        "smart_app_control": [sac],
    }
    log_path = write_reports(app, sections, problems, advice)
    print(f"wrote {log_path}")
    if args.open:
        try:
            os.startfile(log_path)  # noqa: S606  Windows-only installer tool
        except OSError as exc:
            print(f"could not open the log: {exc}")
    return 0 if not problems else 1


def main(argv: list[str] | None = None) -> int:
    try:
        return run(argv)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        print(exc, file=sys.stderr)
        return 2
    except Exception:
        text = traceback.format_exc()
        print(text, file=sys.stderr)
        app = None
        if "--app-dir" in sys.argv:
            index = sys.argv.index("--app-dir")
            if index + 1 < len(sys.argv):
                app = Path(sys.argv[index + 1])
        if app is not None:
            try:
                (app / "install_check.log").write_text(
                    "RESULT: PROBLEMS FOUND (1)\n\ndoctor crashed\n" + text,
                    encoding="utf-8",
                    newline="\n",
                )
            except OSError:
                pass
        return 2


if __name__ == "__main__":
    sys.exit(main())
