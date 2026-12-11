# Build the installer

Run this from the repo root on the build machine. The staged tree and the setup files go to `D:\VotionSplat_build`, outside the repo. Expect about an hour for the native rebuild and one to three hours for compression.

## 1. Native extensions

`tools\hyworld\build_native.py` sets `TORCH_CUDA_ARCH_LIST` to `8.6;8.9;12.0+PTX` (RTX 30 / A5000 / A6000, RTX 40, RTX 50).

```
.venvs\hyworld\Scripts\python.exe tools\hyworld\build_native.py
```

Check both compiled files with CUDA 12.8 `cuobjdump --list-elf`. Each must list `sm_86`, `sm_89`, and `sm_120`:

- `.venvs\hyworld\Lib\site-packages\gsplat\csrc.pyd`
- `.venvs\hyworld\Lib\site-packages\fused_ssim_cuda.cp312-win_amd64.pyd`

## 2. No-toolkit check

Set `VOTIONSPLAT_NO_DEV_TOOLS=1`, clear `CUDA_PATH` and `CUDA_HOME`, drop CUDA Toolkit and Visual Studio from `PATH`, and set `TORCH_EXTENSIONS_DIR` to an empty folder. Run one small scene through Panorama, Trajectories, one Expand path, Dataset, 500 splat steps with Difix, and Export. A request for `nvcc`, `cl.exe`, or `ninja` means something still compiles at runtime.

## 3. Locks

Do not ship a native package release younger than 30 days. `tools\installer\check_locks.py` compares each environment with its lock file. Every `CHANGED` line needs a test on a PC that has Smart App Control turned on before that build ships. `build_installer.ps1` runs this check and stops on a mismatch.

## 4. Stage and compile

```
powershell -NoProfile -ExecutionPolicy Bypass -File tools\installer\build_installer.ps1
```

The script, in order: lock check, brand assets, `stage.ps1`, `sign_stage.ps1`, the doctor baseline, `write_manifest.py`, then Inno Setup. The setup is `D:\VotionSplat_build\Output\VotionSplat-<version>-Setup.exe` plus the spanned `.bin` parts and `VotionSplat-<version>-Setup-SHA256SUMS.txt`.

`-Quick` skips compression and writes `D:\VotionSplat_build\OutputQuick`. Use it for the install tests. Ship the normal build.

Signing is off unless `VOTIONSPLAT_SIGN_MODE` is set.

- `off` (the default) writes `D:\VotionSplat_build\unsigned_report.txt` and does not sign.
- `pfx` needs `VOTIONSPLAT_PFX` and `VOTIONSPLAT_PFX_PASSWORD`.
- `artifact` needs `VOTIONSPLAT_SIGN_DLIB` and `VOTIONSPLAT_SIGN_METADATA`.

When signing is on, the staged native files and the setup executable are signed. The build throws if any native file is still unsigned.

## 5. Test on the build machine

1. `build_installer.ps1 -Quick`
2. Silent-install to `D:\VotionSplat_test`. The first line of `install_check.log` must be `RESULT: OK`.
3. Rename one `.pyd`, append one byte to one `.dll`, and copy a 4 KB fake `.dll` into the folder. `doctor.py --mode full` must report MISSING, CHANGED, and BAD_IMAGE. Reinstall after each one.
4. Silent-install must fail for a path with a space, a Program Files path, and a drive root. The reason is in the setup log.
5. Install 3.0.3, add `models\keep.txt`, `outputs\keep.txt`, and a stale file inside `.venvs\seedvr2`, then install 3.0.5 over it. The keep files stay, the stale file is gone, and the result is OK.
6. A silent install must refuse to run while VotionSplat is open from that folder.
7. Run `build_installer.ps1` without `-Quick`. `SHA256SUMS.txt` must exist. `Setup-1.bin` plus `Setup.exe` rounded up to 512 bytes is 2000000000 bytes, because disk 1 holds both. Every later slice except the last is exactly 2000000000 bytes.

## Icon and banners

`tools\make_brand_assets.py` copies the finished art when `Logo_and_Banners` is present. It needs `ffmpeg`.

- `V_SplatrLogo_Emboss (00000).png` is only the icon: `app\assets\icon.png`, `icon.ico`, the window, and the shortcuts.
- `VS_Banner_Thin.png` becomes `app\assets\banner.png`, full width at the top of the window. It is 1920×250.
- `Ani_Banner.mp4` becomes `docs\media\repo_banner.gif` for the GitHub page, and one frame becomes `app\assets\repo_banner.png`. The installer welcome panel uses that still, scaled down so the whole image fits.

Run `.venv\Scripts\python.exe tools\make_brand_assets.py`, commit `app\assets`, and rebuild the installer.
