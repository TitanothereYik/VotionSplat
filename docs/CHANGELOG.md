# Changelog

## 3.0.5

- The window icon, the top banner, and the GitHub banner are the new art. The GitHub page plays `docs/media/repo_banner.gif`. The installer welcome panel uses one frame of that same loop.

## 3.0.3

- HiRes 4x training no longer crashes with "tensor a (832) must match tensor b (3328)". Depth and normal maps stay at the Expand size, and they are scaled up to the frame before sky depth is merged.
- Train picks the crop from the free memory on this card. A 24 GB card still trains a 4x frame as a 1280 crop. A larger card uses more of the frame, and a step that runs out of memory retries on a smaller crop. Sky depth batches shrink the same way. The choice is saved in `models/train_fit.json`.

## 3.0.2

- Home's model cards keep their full height and scroll on short windows.
- README shows all six pages at the same size and links VotionSplat-UnrealPlugin as the way to get the best result in Unreal.
- HY-World 2.0 carries its required NOTICE, and THIRD_PARTY_NOTICES names its license.
- SeedVR2 uses NumPy 2.5.2. NumPy 2.5.4 was blocked by Windows Smart App Control.
- Setup checks that every slice is present, warns about the GPU and Smart App Control, rejects an unsafe install path, and refuses to upgrade while VotionSplat is running. The licence page is required.
- An upgrade removes the old app and Python environments and keeps `models`, `outputs`, and `.hf_cache`.
- The install doctor checks files, native programs, the four environments, and the GPU. Start > VotionSplat system check runs it again. `install_check.log` names a blocked or damaged file and says what to do.
- Code signing is ready and stays off until `VOTIONSPLAT_SIGN_MODE` is set.
- A failed model download is retried. A gated Hugging Face model says to accept the model licence and set `HF_TOKEN`.
- A job that hits a blocked program file tells you to run the system check.
- The public installer ships the GPL-3.0 parts with `docs\SOURCE.txt` and the licence texts in `docs\licenses`.
- Expand loads the text encoder once and drops it from system RAM before the DiT loads. This fixes "RAM // ... GB of system RAM is free" on 64 GB machines. The error now says how much RAM the worker holds.

## 3.0.1

- Align and Expand stay offline: DINOv2 loads from `models/dinov2-base`, and the Wan VAE config is a core Home download.
- The install check fails if a venv still points at the build machine's Python.
- The desktop shortcut is a choice in the installer. Uninstall removes the app, the environments, and the Python caches, and keeps `models`, `outputs`, and `.hf_cache`.
- The installer ships `docs/unreal/VS_OCIO.ocio` and the SAM License.
- THIRD_PARTY_NOTICES lists SAM 3 and the downloaded model weights, plus the GPL note for the installer.
- Panorama, Home, and log labels no longer show internal graph and phase names.
- The top banner keeps a fixed 150 px height. On wide windows the space past the art is black.
- README and the user guide show real app screenshots.

## 3.0.0

- The app is VotionSplat 3.0.0. The repository is TitanothereYik/VotionSplat.
- Export keeps Unreal / VotionSplat, sRGB, and linear. The older Unreal presets are gone.
- The old trainer, geometry, reconstruct, and depth bake-off paths are removed.
- Home downloads the models the current pipeline uses. SAM 3 ships in the installer. Other models download on first run.
- Company installs use the Inno Setup package: Python 3.12, four environments, and the prebuilt CUDA extensions.
- The window icon, the top-of-window banner, and the GitHub and installer banner are the finished art.
