"""Pick the training crop that fits this GPU. No torch: the Qt process imports this.

The whole frame is the first choice. A smaller random square crop is the next.
Estimates stand in until a run on this card records a peak or a failure in
``models/train_fit.json``. A step that still runs out of memory tries the next
smaller crop.
"""

from __future__ import annotations

import json
import os
import subprocess

from engine.job import REPO_ROOT

FIT_FILE = REPO_ROOT / "models" / "train_fit.json"
RESERVE_GB = 0.75
HEADROOM_GB = 1.0
# Square crop, largest first. 0 is the whole frame.
CROPS = {
    "expand": (0, 480),
    "x2": (0, 960, 640),
    "x4": (0, 1920, 1280, 960, 640),
}
SIZE = {"expand": (832, 480), "x2": (1664, 960), "x4": (3328, 1920)}
# Reserved GB for one step, until this card records a peak. A 1280 crop and a full
# 2x frame are both about 1.6 million pixels, which is the size a 24 GB card trains.
# A full 4x frame is about 6.4 million pixels and does not fit that card.
NEED = {
    ("expand", 0): 12.0,
    ("expand", 480): 9.0,
    ("x2", 0): 18.0,
    ("x2", 960): 14.0,
    ("x2", 640): 11.0,
    ("x4", 0): 26.0,
    ("x4", 1920): 28.0,
    ("x4", 1280): 18.0,
    ("x4", 960): 14.0,
    ("x4", 640): 11.0,
}
# Crop used when the card cannot be read. 1280 is the 24 GB setting for 4x.
FALLBACK = {"x4": 1280}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def step_pixels(width: int, height: int, patch: int) -> int:
    """Pixels of one training view. A crop past the frame edge is the whole frame."""
    if patch <= 0:
        return int(width) * int(height)
    return min(int(patch), int(height)) * min(int(patch), int(width))


def label(frames: str, patch: int) -> str:
    width, height = SIZE.get(frames, (0, 0))
    if width <= 0 or patch <= 0 or (patch >= width and patch >= height):
        return f"the whole {width}x{height} frame" if width else "the whole frame"
    return f"a {patch} crop of the {width}x{height} frame"


def fit_key(gpu: str, total_gb: float, frames: str) -> str:
    return f"{gpu}|{total_gb:.0f}|{frames}"


def read_rows(key: str) -> dict:
    try:
        data = json.loads(FIT_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    rows = data.get(key) if isinstance(data, dict) else None
    return rows if isinstance(rows, dict) else {}


def write_rows(key: str, rows: dict) -> None:
    try:
        data = json.loads(FIT_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data[key] = rows
    FIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    FIT_FILE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def parse_smi(text: str) -> tuple[str, float, float] | None:
    """``name, total MiB, free MiB`` from one nvidia-smi csv line. The name may contain commas."""
    line = next((row.strip() for row in text.splitlines() if row.strip()), "")
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 3:
        return None
    try:
        total = float(parts[-2]) / 1024.0
        free = float(parts[-1]) / 1024.0
    except ValueError:
        return None
    name = ", ".join(parts[:-2]).strip()
    if not name or total <= 0 or free < 0:
        return None
    return name, total, free


def read_gpu() -> tuple[str, float, float] | None:
    """``(name, total GB, free GB)`` for the visible card. None when nvidia-smi cannot be read."""
    index = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip() or "0"
    try:
        done = subprocess.run(
            [
                "nvidia-smi",
                f"--id={index}",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            creationflags=_NO_WINDOW,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    return parse_smi(done.stdout)


def need_gb(frames: str, patch: int, rows: dict) -> float:
    row = rows.get(str(int(patch))) or {}
    if "peak_gb" in row:
        return float(row["peak_gb"]) + HEADROOM_GB
    return float(NEED.get((frames, int(patch)), NEED[("x4", 640)]))


def fits(frames: str, patch: int, budget_gb: float, rows: dict) -> bool:
    row = rows.get(str(int(patch))) or {}
    failed = row.get("fail_gb")
    if failed is not None and budget_gb <= float(failed) + 0.5:
        return False
    return need_gb(frames, patch, rows) <= budget_gb


def pick(frames: str, budget_gb: float, rows: dict) -> int:
    """The largest crop that should fit. The smallest when none does."""
    ladder = CROPS.get(frames) or CROPS["expand"]
    for patch in ladder:
        if fits(frames, patch, budget_gb, rows):
            return int(patch)
    return int(ladder[-1])


def smaller(frames: str, patch: int) -> int | None:
    """The next crop down. A patch that is not on the ladder steps to the largest smaller one."""
    ladder = CROPS.get(frames) or CROPS["expand"]
    patch = int(patch)
    if patch in ladder:
        index = ladder.index(patch)
        if index + 1 >= len(ladder):
            return None
        return int(ladder[index + 1])
    width, height = SIZE.get(frames, (0, 0))
    here = step_pixels(width, height, patch)
    for item in ladder:
        if step_pixels(width, height, item) < here:
            return int(item)
    return None


def choose(frames: str) -> dict:
    """The crop for a new run, and the status line."""
    gpu = read_gpu()
    if gpu is None:
        patch = int(FALLBACK.get(frames, 0))
        return {
            "patch": patch,
            "line": (
                f"STATUS // train fit gpu=unread frames={frames} patch={label(frames, patch)} "
                "(the card could not be read)"
            ),
        }
    name, total, free = gpu
    budget = max(0.0, free - RESERVE_GB)
    key = fit_key(name, total, frames)
    rows = read_rows(key)
    patch = pick(frames, budget, rows)
    return {
        "patch": patch,
        "budget_gb": round(budget, 2),
        "key": key,
        "line": (
            f"STATUS // train fit gpu={name} vram_gb={total:.1f} free_gb={free:.1f} "
            f"budget_gb={budget:.2f} frames={frames} patch={label(frames, patch)}"
        ),
    }


def note(frames: str) -> str:
    """One sentence for the Splat page. It does not write the fit file."""
    gpu = read_gpu()
    if gpu is None:
        if frames == "x4":
            return (
                "Train picks the crop from this card's free memory. Until the card can be read, "
                "4x uses a 1280 crop, which fits 24 GB. A step that runs out of memory retries on a smaller crop."
            )
        return "Train uses the whole frame, and retries on a crop if a step runs out of memory."
    name, total, free = gpu
    budget = max(0.0, free - RESERVE_GB)
    patch = pick(frames, budget, read_rows(fit_key(name, total, frames)))
    return (
        f"{name} has {free:.0f} GB free. Train uses {label(frames, patch)}. "
        "A step that runs out of memory retries on a smaller crop."
    )


def record_fail(frames: str, patch: int, budget_gb: float) -> None:
    gpu = read_gpu()
    if gpu is None:
        return
    name, total, _free = gpu
    key = fit_key(name, total, frames)
    rows = read_rows(key)
    row = dict(rows.get(str(int(patch))) or {})
    row["fail_gb"] = round(max(float(row.get("fail_gb") or 0.0), float(budget_gb)), 2)
    rows[str(int(patch))] = row
    write_rows(key, rows)


def record_peak(frames: str, patch: int, peak_gb: float) -> None:
    if peak_gb <= 0:
        return
    gpu = read_gpu()
    if gpu is None:
        return
    name, total, _free = gpu
    key = fit_key(name, total, frames)
    rows = read_rows(key)
    row = dict(rows.get(str(int(patch))) or {})
    row["peak_gb"] = round(max(float(row.get("peak_gb") or 0.0), float(peak_gb)), 2)
    failed = row.get("fail_gb")
    if failed is not None and float(row["peak_gb"]) + HEADROOM_GB < float(failed):
        del row["fail_gb"]
    rows[str(int(patch))] = row
    write_rows(key, rows)
