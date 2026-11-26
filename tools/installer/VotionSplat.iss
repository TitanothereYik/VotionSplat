; VotionSplat installer. AppId stays the same for upgrades.
#ifndef AppVersion
#define AppVersion "dev"
#endif

[Setup]
AppId={{8F3C2A1E-7B64-4D19-9C5A-2E6F0B8D4A17}}
AppName=VotionSplat
AppVersion={#AppVersion}
AppPublisher=Yik
DefaultDirName=C:\VotionSplat
DefaultGroupName=VotionSplat
DisableDirPage=no
DisableProgramGroupPage=yes
#ifndef QUICK
Compression=lzma2/fast
OutputDir=D:\VotionSplat_build\Output
#else
Compression=none
OutputDir=D:\VotionSplat_build\OutputQuick
#endif
OutputBaseFilename=VotionSplat-{#AppVersion}-Setup
SetupIconFile=..\..\app\assets\icon.ico
WizardImageFile=..\..\app\assets\installer_wizard.png
WizardImageStretch=yes
WizardImageBackColor=$000000
SolidCompression=no
DiskSpanning=yes
DiskSliceSize=2000000000
LicenseFile=LICENSE_PAGE.txt
MinVersion=10.0.19041
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
UninstallDisplayIcon={app}\app\assets\icon.ico
#ifdef SIGN
SignTool=votion
SignedUninstaller=yes
#endif

[Dirs]
Name: "{app}"; Permissions: users-modify

[Files]
Source: "D:\VotionSplat_build\stage\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "D:\VotionSplat_build\redist\vc_redist.x64.exe"; DestDir: "{tmp}"; Flags: dontcopy

; models, outputs and .hf_cache are user data and stay.
[InstallDelete]
Type: files; Name: "{app}\install_check.log"
Type: files; Name: "{app}\install_check.json"
Type: files; Name: "{app}\install_manifest.json"
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\.venvs"
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\engine"
Type: filesandordirs; Name: "{app}\tools"
Type: filesandordirs; Name: "{app}\vendor"
Type: filesandordirs; Name: "{app}\unreal_plugin"
Type: filesandordirs; Name: "{app}\docs"
Type: filesandordirs; Name: "{app}\bin"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Icons]
Name: "{group}\VotionSplat"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: "-m app.main"; WorkingDir: "{app}"; IconFilename: "{app}\app\assets\icon.ico"; AppUserModelID: "Yik.VotionSplat.3"
Name: "{autodesktop}\VotionSplat"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: "-m app.main"; WorkingDir: "{app}"; IconFilename: "{app}\app\assets\icon.ico"; AppUserModelID: "Yik.VotionSplat.3"; Tasks: desktopicon
Name: "{group}\VotionSplat system check"; Filename: "{app}\runtime\python312\python.exe"; Parameters: """{app}\tools\installer\doctor.py"" --app-dir ""{app}"" --mode full --open"; WorkingDir: "{app}"

[Registry]
Root: HKLM; Subkey: "SYSTEM\CurrentControlSet\Control\FileSystem"; ValueType: dword; ValueName: "LongPathsEnabled"; ValueData: "1"

[Run]
Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: "-m app.main"; WorkingDir: "{app}"; Description: "Launch VotionSplat"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Python writes __pycache__ and run_stage writes .venvs\hyworld\cuda_wheel after install.
; models, outputs and .hf_cache are user data and stay.
Type: files; Name: "{app}\install_check.log"
Type: files; Name: "{app}\install_check.json"
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\.venvs"
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\engine"
Type: filesandordirs; Name: "{app}\tools"
Type: filesandordirs; Name: "{app}\vendor"
Type: filesandordirs; Name: "{app}\unreal_plugin"
Type: filesandordirs; Name: "{app}\docs"
Type: filesandordirs; Name: "{app}\bin"

[Code]
function RoundUpCluster(Value: Integer): Integer;
begin
  { Inno's default DiskClusterSize. Disk 1 holds Setup.exe and Setup-1.bin. }
  if (Value mod 512) = 0 then
    Result := Value
  else
    Result := Value + (512 - (Value mod 512));
end;

function SliceProblem: String;
var
  Base, Name: String;
  I, Count, Size, ExeSize, Expected: Integer;
begin
  Result := '';
  Base := ChangeFileExt(ExpandConstant('{srcexe}'), '');
  Count := 0;
  I := 1;
  while FileExists(Base + '-' + IntToStr(I) + '.bin') do
  begin
    Count := I;
    I := I + 1;
  end;
  if Count = 0 then
  begin
    Result := ExtractFileName(Base) + '-1.bin is missing. Download all files into one folder.';
    exit;
  end;
  for I := 1 to Count - 1 do
  begin
    Name := Base + '-' + IntToStr(I) + '.bin';
    if not FileSize(Name, Size) then
    begin
      Result := ExtractFileName(Name) + ' is incomplete. Download it again.';
      exit;
    end;
    Expected := 2000000000;
    if I = 1 then
    begin
      if not FileSize(ExpandConstant('{srcexe}'), ExeSize) then
      begin
        Result := 'Setup.exe could not be read.';
        exit;
      end;
      Expected := 2000000000 - RoundUpCluster(ExeSize);
    end;
    if Size <> Expected then
    begin
      Result := ExtractFileName(Name) + ' is incomplete. Download it again.';
      exit;
    end;
  end;
  for I := Count + 2 to Count + 5 do
  begin
    if FileExists(Base + '-' + IntToStr(I) + '.bin') then
    begin
      Result := ExtractFileName(Base + '-' + IntToStr(Count + 1) + '.bin') + ' is missing.';
      exit;
    end;
  end;
end;

function GpuProblem: String;
var
  Code, CC, DriverMajor, Q: Integer;
  Path, Compute, Driver, Rest: String;
  Lines: TArrayOfString;
begin
  Result := '';
  Path := ExpandConstant('{tmp}\gpu.txt');
  if not Exec(ExpandConstant('{cmd}'), '/C nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader > "' + Path + '"', '', SW_HIDE, ewWaitUntilTerminated, Code) then
  begin
    Result := 'nvidia-smi was not found. VotionSplat needs an NVIDIA RTX 30-series or newer GPU (RTX A5000/A6000 included) with driver 570 or newer.';
    exit;
  end;
  if (Code <> 0) or (not LoadStringsFromFile(Path, Lines)) or (GetArrayLength(Lines) = 0) then
  begin
    Result := 'No NVIDIA GPU was found. VotionSplat needs an NVIDIA RTX 30-series or newer GPU (RTX A5000/A6000 included) with driver 570 or newer.';
    exit;
  end;
  Rest := Trim(Lines[0]);
  Q := Length(Rest);
  while (Q > 0) and (Rest[Q] <> ',') do
    Q := Q - 1;
  Driver := Trim(Copy(Rest, Q + 1, MaxInt));
  if Q > 1 then
    Rest := Trim(Copy(Rest, 1, Q - 1))
  else
    Rest := '';
  Q := Length(Rest);
  while (Q > 0) and (Rest[Q] <> ',') do
    Q := Q - 1;
  Compute := Trim(Copy(Rest, Q + 1, MaxInt));
  Q := Pos('.', Compute);
  if Q > 0 then
    CC := StrToIntDef(Copy(Compute, 1, Q - 1), 0) * 10 + StrToIntDef(Copy(Compute, Q + 1, 1), 0)
  else
    CC := 0;
  Q := Pos('.', Driver);
  if Q > 0 then
    DriverMajor := StrToIntDef(Copy(Driver, 1, Q - 1), 0)
  else
    DriverMajor := StrToIntDef(Driver, 0);
  if (DriverMajor < 570) and (CC < 86) then
    Result := 'This GPU is older than RTX 30-series and the NVIDIA driver is older than 570. VotionSplat needs an RTX 30-series or newer GPU (RTX A5000/A6000 included) with driver 570 or newer.'
  else if DriverMajor < 570 then
    Result := 'The NVIDIA driver is older than 570. Update it from nvidia.com. VotionSplat needs driver 570 or newer.'
  else if CC < 86 then
    Result := 'This GPU is older than RTX 30-series. VotionSplat needs an RTX 30-series or newer GPU (RTX A5000/A6000 included).';
end;

function SacOn: Boolean;
var
  V: Cardinal;
begin
  Result := False;
  if RegQueryDWordValue(HKLM64, 'SYSTEM\CurrentControlSet\Control\CI\Policy', 'VerifiedAndReputablePolicyState', V) then
    Result := V = 1;
end;

function PathProblem(const Dir: String): String;
var
  I: Integer;
  Lower, Pf64, Pf32: String;
begin
  Result := '';
  if Pos(' ', Dir) > 0 then
  begin
    Result := 'The install folder cannot contain spaces. Example: C:\VotionSplat';
    exit;
  end;
  for I := 1 to Length(Dir) do
    if Ord(Dir[I]) > 127 then
    begin
      Result := 'The install folder must use plain English letters and numbers. Example: C:\VotionSplat';
      exit;
    end;
  if Copy(Dir, 1, 2) = '\\' then
  begin
    Result := 'Install on a local drive, not a network path. Example: C:\VotionSplat';
    exit;
  end;
  if (Length(Dir) <= 3) or (Length(Dir) > 80) then
  begin
    Result := 'Choose a shorter folder, and not the root of a drive. Example: C:\VotionSplat';
    exit;
  end;
  Lower := LowerCase(Dir);
  if Pos('progra~', Lower) > 0 then
  begin
    Result := 'Do not install in Program Files. Example: C:\VotionSplat';
    exit;
  end;
  Pf64 := LowerCase(AddBackslash(ExpandConstant('{commonpf64}')));
  Pf32 := LowerCase(AddBackslash(ExpandConstant('{commonpf32}')));
  if ((Pf64 <> '') and (Copy(Lower, 1, Length(Pf64)) = Pf64)) or ((Pf32 <> '') and (Copy(Lower, 1, Length(Pf32)) = Pf32)) then
    Result := 'Do not install in Program Files. Example: C:\VotionSplat';
end;

function InitializeSetup: Boolean;
var
  Problem: String;
begin
  Result := True;
  Problem := SliceProblem;
  if Problem <> '' then
  begin
    MsgBox(Problem, mbCriticalError, MB_OK);
    Result := False;
    exit;
  end;
  Problem := GpuProblem;
  if Problem <> '' then
    if MsgBox(Problem + #13#10#13#10 + 'Continue anyway?', mbError, MB_YESNO) = IDNO then
      Result := False;
#ifndef SIGN
  if Result and SacOn then
    MsgBox('Smart App Control is on. Windows may block some VotionSplat files because this build is not code-signed yet. Setup checks every file at the end and tells you exactly what happened.', mbInformation, MB_OK);
#endif
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  FreeBytes, TotalBytes: Int64;
  Problem: String;
begin
  Result := True;
  if CurPageID = wpSelectDir then
  begin
    Problem := PathProblem(WizardDirValue);
    if Problem <> '' then
    begin
      MsgBox(Problem, mbError, MB_OK);
      Result := False;
      exit;
    end;
    if GetSpaceOnDisk64(ExtractFileDrive(WizardDirValue), FreeBytes, TotalBytes) then
      if FreeBytes < Int64(150) * 1024 * 1024 * 1024 then
        if MsgBox('This drive has less than 150 GB free. Models and scene outputs need that space.' + #13#10#13#10 + 'Continue anyway?', mbConfirmation, MB_YESNO) = IDNO then
          Result := False;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Code: Integer;
  App, Params: String;
begin
  Result := PathProblem(ExpandConstant('{app}'));
  if Result <> '' then
    exit;
  App := ExpandConstant('{app}');
  if DirExists(App + '\.venv') then
  begin
    Params := '-NoProfile -Command "if (Get-Process | Where-Object { $_.Path -like ''' + App + '\*'' }) { exit 1 } else { exit 0 }"';
    if Exec('powershell.exe', Params, '', SW_HIDE, ewWaitUntilTerminated, Code) then
      if Code = 1 then
        Result := 'VotionSplat is running from this folder. Close it and run Setup again.';
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
  Python, Params: String;
begin
  if CurStep <> ssPostInstall then
    exit;

  WizardForm.StatusLabel.Caption := 'Installing the Visual C++ runtime...';
  ExtractTemporaryFile('vc_redist.x64.exe');
  if Exec(ExpandConstant('{tmp}\vc_redist.x64.exe'), '/install /quiet /norestart', '', SW_HIDE, ewWaitUntilTerminated, Code) then
  begin
    if (Code <> 0) and (Code <> 1638) and (Code <> 3010) then
      MsgBox('The Visual C++ runtime installer returned ' + IntToStr(Code) + '. Setup will continue.', mbError, MB_OK);
  end
  else
    MsgBox('The Visual C++ runtime installer could not start. Setup will continue.', mbError, MB_OK);

  WizardForm.StatusLabel.Caption := 'Pointing Python at this folder...';
  Params := '-NoProfile -ExecutionPolicy Bypass -File "' + ExpandConstant('{app}\tools\installer\relocate_venvs.ps1') + '" -AppDir "' + ExpandConstant('{app}') + '"';
  if (not Exec('powershell.exe', Params, '', SW_HIDE, ewWaitUntilTerminated, Code)) or (Code <> 0) then
  begin
    SaveStringToFile(ExpandConstant('{app}\install_check.log'),
      'RESULT: PROBLEMS FOUND (1)' + #13#10 + #13#10 +
      'relocate' + #13#10 +
      '  relocate_venvs.ps1 failed with exit ' + IntToStr(Code) + #13#10 + #13#10 +
      'WHAT TO DO' + #13#10 +
      'A Python environment failed to start. Reinstall VotionSplat. If it fails again, report it with this log.' + #13#10,
      False);
    MsgBox('Could not point the Python environments at this folder. See ' + ExpandConstant('{app}\install_check.log'), mbCriticalError, MB_OK);
    exit;
  end;

  WizardForm.StatusLabel.Caption := 'Checking every component. This takes a few minutes...';
  Python := ExpandConstant('{app}\runtime\python312\python.exe');
  Params := '"' + ExpandConstant('{app}\tools\installer\doctor.py') + '" --app-dir "' + ExpandConstant('{app}') + '" --mode install';
  if not Exec(Python, Params, ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Code) then
  begin
    MsgBox('The install check could not start.', mbError, MB_OK);
    exit;
  end;
  if Code <> 0 then
  begin
    SuppressibleMsgBox('Setup finished, but found problems. The report opens now.', mbError, MB_OK, IDOK);
    ShellExec('open', ExpandConstant('{app}\install_check.log'), '', '', SW_SHOWNORMAL, ewNoWait, Code);
  end;
end;
