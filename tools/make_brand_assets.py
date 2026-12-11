"""Copy the finished art into app/assets and rebuild the icon and installer images.

Sources, when present:
  Logo_and_Banners/V_SplatrLogo_Emboss (00000).png   app icon
  Logo_and_Banners/VS_Banner_Thin.png                top of the app window
  Logo_and_Banners/Ani_Banner.mp4                    GitHub page (gif) and installer still
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "app" / "assets"
SOURCES = ROOT / "Logo_and_Banners"
ICON = ASSETS / "icon.png"
BANNER = ASSETS / "banner.png"
REPO_BANNER = ASSETS / "repo_banner.png"
REPO_GIF = ROOT / "docs" / "media" / "repo_banner.gif"
ICO = ASSETS / "icon.ico"
WIZARD = ASSETS / "installer_wizard.png"
ICON_SRC = "V_SplatrLogo_Emboss (00000).png"
BANNER_SRC = "VS_Banner_Thin.png"
ANIM_SRC = "Ani_Banner.mp4"
# Inno's welcome panel keeps a 164:314 frame. 534x1022 is the 250% size.
WIZARD_SIZE = (534, 1022)


def _take(source: Path, dest: Path) -> None:
    if source.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source.read_bytes())
    elif not dest.is_file():
        raise SystemExit(f"missing {source}")


def _write_ico() -> None:
    image = Image.open(ICON).convert("RGBA")
    image.save(
        ICO,
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )


def _write_wizard() -> None:
    """Fit the wide banner inside the welcome panel. The square icon is not used here."""
    banner = Image.open(REPO_BANNER).convert("RGB")
    canvas = Image.new("RGB", WIZARD_SIZE, (0, 0, 0))
    margin = 28
    width = WIZARD_SIZE[0] - margin * 2
    height = max(1, round(width * banner.height / banner.width))
    if height > WIZARD_SIZE[1] - margin * 2:
        height = WIZARD_SIZE[1] - margin * 2
        width = max(1, round(height * banner.width / banner.height))
    fitted = banner.resize((width, height), Image.Resampling.LANCZOS)
    canvas.paste(fitted, ((WIZARD_SIZE[0] - width) // 2, (WIZARD_SIZE[1] - height) // 2))
    canvas.save(WIZARD)


def _ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if not found:
        raise SystemExit("ffmpeg was not found; it builds the GitHub banner from Ani_Banner.mp4")
    return found


def _banner_from_animation() -> None:
    """A still for the installer welcome panel, and a looping gif for the GitHub page."""
    video = SOURCES / ANIM_SRC
    if not video.is_file():
        if REPO_BANNER.is_file() and REPO_GIF.is_file():
            print(f"keep existing banners; {video.name} is absent")
            return
        raise SystemExit(f"missing {video}")
    ffmpeg = _ffmpeg()
    REPO_BANNER.parent.mkdir(parents=True, exist_ok=True)
    REPO_GIF.parent.mkdir(parents=True, exist_ok=True)
    still = subprocess.run(
        [ffmpeg, "-y", "-ss", "5", "-i", str(video), "-frames:v", "1", str(REPO_BANNER)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if still.returncode != 0 or not REPO_BANNER.is_file():
        raise SystemExit(still.stderr[-500:] or "could not read a frame from the banner animation")
    # Half width at 12 fps. The full 1960x680, 25 fps loop is too large for the README.
    scale = "fps=12,scale=980:-1:flags=lanczos"
    palette = REPO_GIF.with_suffix(".palette.png")
    gen = subprocess.run(
        [ffmpeg, "-y", "-i", str(video), "-vf", f"{scale},palettegen=stats_mode=diff", str(palette)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if gen.returncode != 0:
        raise SystemExit(gen.stderr[-500:] or "palettegen failed")
    use = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(video), "-i", str(palette),
            "-lavfi", f"{scale}[x];[x][1:v]paletteuse=dither=sierra2_4a",
            "-loop", "0", str(REPO_GIF),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    palette.unlink(missing_ok=True)
    if use.returncode != 0 or not REPO_GIF.is_file():
        raise SystemExit(use.stderr[-500:] or "gif encode failed")


def _copy_mockup() -> None:
    media = ROOT / "site_mockup" / "media"
    if not media.is_dir():
        return
    for source in (ICON, BANNER, REPO_BANNER):
        (media / source.name).write_bytes(source.read_bytes())


def main() -> int:
    _take(SOURCES / ICON_SRC, ICON)
    _take(SOURCES / BANNER_SRC, BANNER)
    _banner_from_animation()
    _write_ico()
    _write_wizard()
    _copy_mockup()
    for path in (ICON, BANNER, REPO_BANNER, REPO_GIF, ICO, WIZARD):
        print(f"{path.name} {path.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
