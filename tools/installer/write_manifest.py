"""Write install_manifest.json for the staged tree. Standard library only."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

STAGE = Path(r"D:\VotionSplat_build\stage")
NATIVE = {".dll", ".pyd", ".exe"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if not STAGE.is_dir():
        raise SystemExit(f"stage is missing: {STAGE}")
    files: list[dict] = []
    mutable: list[str] = []
    for dirpath, _dirnames, filenames in os.walk(STAGE):
        for name in filenames:
            path = Path(dirpath) / name
            rel = path.relative_to(STAGE).as_posix()
            if rel == "install_manifest.json":
                continue
            if name == "pyvenv.cfg" or name.lower().endswith(".pth"):
                mutable.append(rel)
                continue
            entry: dict = {"path": rel, "size": path.stat().st_size}
            if path.suffix.lower() in NATIVE:
                entry["sha256"] = sha256_file(path)
            files.append(entry)
    files.sort(key=lambda item: item["path"])
    mutable.sort()
    dest = STAGE / "install_manifest.json"
    dest.write_text(
        json.dumps({"files": files, "mutable": mutable}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"manifest {len(files)} files, {len(mutable)} mutable, at {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
