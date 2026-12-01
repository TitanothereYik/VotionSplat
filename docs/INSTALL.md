# Install VotionSplat

## Requirements

- Windows 10 (2004 or newer) or Windows 11, 64-bit
- NVIDIA RTX 30, 40, or 50 series, or RTX A5000 or A6000
- 24 GB of GPU memory recommended
- NVIDIA driver 570 or newer
- 150 GB free on the install drive (the app, the environments, and the models)

## Install

1. Download every file of the release into one folder. That is `VotionSplat-3.0.3-Setup.exe` plus every `VotionSplat-3.0.3-Setup-*.bin` part. Setup stops if a part is missing or the wrong size.
2. Install to `C:\VotionSplat`, or another folder on a local drive. The folder must use plain English letters and numbers, must not contain spaces, and must not be Program Files or the root of a drive. The app stores models and outputs inside its own folder.
3. Accept the licence. Setup installs the VC++ runtime, points the Python environments at the bundled Python, and checks every component. The result is `install_check.log` in the install folder.
4. Open VotionSplat from the Start Menu.

An upgrade keeps `models`, `outputs`, and `.hf_cache`. It replaces the app and the Python environments.

## First run

Home shows the model cards. Choose **Core** and press **Download models**. Cards turn green as files arrive. SAM 3 is already installed. Optional Difix and Florence-2 are the second choice.

A full scene then follows the [user guide](USER_GUIDE.md): Panorama, Trajectories, Expand, Dataset, Splat, then export.

## Troubleshooting

Open **Start > VotionSplat system check**. It rewrites `install_check.log` and opens it.

- `RESULT: OK` means the install is complete.
- `RESULT: PROBLEMS FOUND` is followed by a WHAT TO DO section. Do what it says, then run the system check again.
- Smart App Control can block an unsigned program file. The log names the file. A later signed release is the real fix. Turning Smart App Control off is a last resort and lowers a Windows protection.
- If antivirus removed a file, restore it from quarantine or exclude the install folder, then reinstall. Models and outputs are kept.
- If the GPU check fails, install an NVIDIA driver 570 or newer from nvidia.com and run the system check again.

## Uninstall

Uninstall removes the app and the Start Menu entries. It leaves `models`, `outputs`, and `.hf_cache` in the install folder. Those are your downloads and scenes. Delete that folder yourself if you want them gone.
