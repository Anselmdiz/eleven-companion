; Inno Setup 6.3+ (x64compatible) script for Eleven Companion HorizonXI. Compiled by packaging\build.bat (iscc).
; Per-user install, no administrator rights needed.
; Data (wiki, pins, voices) lives in {app}\data and logs in {app}\logs: config.toml says
; data_dir = "data", relative to the config file. Neither is ever removed by the uninstaller.

#define AppName "Eleven Companion"
#define AppVersion "1.4.1"
#ifndef SourceDir
#define SourceDir "..\build\pyi-dist\Eleven Companion"
#endif

[Setup]
AppId={{28294279-E6C4-440B-8B02-4243220189FA}
AppName={#AppName}
AppVersion={#AppVersion}
VersionInfoVersion={#AppVersion}
AppPublisher=Anselmdiz
AppPublisherURL=https://github.com/Anselmdiz/eleven-companion
AppSupportURL=https://github.com/Anselmdiz/eleven-companion/issues
DisableWelcomePage=yes
DefaultDirName={localappdata}\Eleven Companion
DefaultGroupName=Eleven Companion
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=ElevenCompanionSetup
#ifdef FastBuild
Compression=zip/1
#else
Compression=lzma2/ultra64
#endif
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\Eleven Companion.exe
SetupIconFile=..\app\jarvis\ui\static\brand\jarvis.ico
WizardStyle=modern
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Dirs]
Name: "{app}\data"
Name: "{app}\logs"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
; settings template: never overwrite the user's own config.toml on update
Source: "..\app\config.toml"; DestDir: "{app}"; Flags: onlyifdoesntexist uninsneveruninstall

[InstallDelete]
; The 1.4 runtime shipped these extensions. Leave other files and user data alone.
Type: files; Name: "{app}\_internal\PIL\_avif.cp312-win_amd64.pyd"
Type: files; Name: "{app}\_internal\PIL\_imaging.cp312-win_amd64.pyd"
Type: files; Name: "{app}\_internal\PIL\_imagingcms.cp312-win_amd64.pyd"
Type: files; Name: "{app}\_internal\PIL\_imagingft.cp312-win_amd64.pyd"
Type: files; Name: "{app}\_internal\PIL\_imagingtk.cp312-win_amd64.pyd"
Type: files; Name: "{app}\_internal\PIL\_webp.cp312-win_amd64.pyd"
Type: files; Name: "{autoprograms}\Eleven Companion.lnk"; Check: IsPreviousShortcut('{autoprograms}\Eleven Companion.lnk')
Type: files; Name: "{autoprograms}\Eleven Companion (admin).lnk"; Check: IsPreviousShortcut('{autoprograms}\Eleven Companion (admin).lnk')
Type: files; Name: "{autodesktop}\Eleven Companion.lnk"; Check: IsPreviousShortcut('{autodesktop}\Eleven Companion.lnk')
Type: files; Name: "{autodesktop}\Eleven Companion (admin).lnk"; Check: IsPreviousShortcut('{autodesktop}\Eleven Companion (admin).lnk')

[Icons]
Name: "{autoprograms}\11 Companion"; Filename: "{app}\Eleven Companion.exe"; WorkingDir: "{app}"; IconFilename: "{app}\Eleven Companion.exe"; AppUserModelID: "ElevenCompanion.Desktop"
Name: "{autoprograms}\11 Companion (admin)"; Filename: "{app}\Eleven Companion.exe"; WorkingDir: "{app}"; IconFilename: "{app}\Eleven Companion.exe"; AppUserModelID: "ElevenCompanion.Desktop"
Name: "{autodesktop}\11 Companion"; Filename: "{app}\Eleven Companion.exe"; WorkingDir: "{app}"; IconFilename: "{app}\Eleven Companion.exe"; AppUserModelID: "ElevenCompanion.Desktop"
Name: "{autodesktop}\11 Companion (admin)"; Filename: "{app}\Eleven Companion.exe"; WorkingDir: "{app}"; IconFilename: "{app}\Eleven Companion.exe"; AppUserModelID: "ElevenCompanion.Desktop"

[Run]
Filename: "{app}\Eleven Companion.exe"; Description: "Launch Eleven Companion"; Flags: nowait postinstall skipifsilent
Filename: "{app}\Eleven Companion.exe"; Check: IsCompanionUpdate; Flags: nowait skipifnotsilent

[Code]
function OpenProcess(Access: Cardinal; Inherit: Boolean; Pid: Cardinal): THandle;
  external 'OpenProcess@kernel32.dll stdcall';
function WaitForSingleObject(Handle: THandle; Timeout: Cardinal): Cardinal;
  external 'WaitForSingleObject@kernel32.dll stdcall';
function CloseHandle(Handle: THandle): Boolean;
  external 'CloseHandle@kernel32.dll stdcall';

function IsCompanionUpdate: Boolean;
begin
  Result := StrToIntDef(ExpandConstant('{param:ECWAIT|0}'), 0) > 0;
end;

function InitializeSetup: Boolean;
var
  AppHandle: THandle;
begin
  Result := True;
  if not IsCompanionUpdate then Exit;
  AppHandle := OpenProcess($00100000, False, StrToIntDef(ExpandConstant('{param:ECWAIT|0}'), 0));
  if AppHandle = 0 then Exit;
  Result := WaitForSingleObject(AppHandle, 60000) = 0;
  CloseHandle(AppHandle);
  if not Result then
    MsgBox('Eleven Companion is still running. Quit it and try updating again.', mbError, MB_OK);
end;

// Only retire shortcuts that still point to this installation.
function IsPreviousShortcut(const Name: String): Boolean;
var
  Shell, Link: Variant;
begin
  Result := False;
  if not FileExists(ExpandConstant(Name)) then Exit;
  try
    Shell := CreateOleObject('WScript.Shell');
    Link := Shell.CreateShortcut(ExpandConstant(Name));
    Result := CompareText(Link.TargetPath, ExpandConstant('{app}\Eleven Companion.exe')) = 0;
  except
    Log('Could not inspect previous shortcut. Keeping it.');
  end;
end;

// Set the "Run as administrator" flag (SLDF_RUNAS_USER, bit 0x20 of byte 0x15) on a .lnk.
// The admin shortcut is needed when FFXI runs as administrator: otherwise the hotkey is not seen.
procedure MarkShortcutRunAsAdmin(const Path: String);
var
  Buf: AnsiString;
begin
  if FileExists(Path) and LoadStringFromFile(Path, Buf) and (Length(Buf) > 22) then
  begin
    Buf[22] := Chr(Ord(Buf[22]) or $20);
    SaveStringToFile(Path, Buf, False);
  end;
end;

function OllamaInstalled: Boolean;
var
  Code: Integer;
begin
  Result :=
    FileExists(ExpandConstant('{localappdata}\Programs\Ollama\ollama.exe')) or
    FileExists(ExpandConstant('{commonpf}\Ollama\ollama.exe')) or
    (Exec(ExpandConstant('{cmd}'), '/C where ollama', '', SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0));
end;

function OnDownloadProgress(const Url, FileName: String; const Progress, ProgressMax: Int64): Boolean;
begin
  Result := True;
end;

procedure InstallOllama;
var
  Code: Integer;
  Setup: String;
begin
  if OllamaInstalled then Exit;
  WizardForm.StatusLabel.Caption := 'Downloading Ollama (about 1 GB)...';
  try
    DownloadTemporaryFile('https://ollama.com/download/OllamaSetup.exe', 'OllamaSetup.exe', '', @OnDownloadProgress);
    Setup := ExpandConstant('{tmp}\OllamaSetup.exe');
    WizardForm.StatusLabel.Caption := 'Installing Ollama...';
    if not Exec(Setup, '/VERYSILENT /SUPPRESSMSGBOXES', '', SW_SHOW, ewWaitUntilTerminated, Code) or (Code <> 0) then
      MsgBox('Ollama setup failed. Install it from https://ollama.com and restart Eleven Companion.', mbInformation, MB_OK);
  except
    MsgBox('Unable to download Ollama. Install it from https://ollama.com and restart Eleven Companion.', mbInformation, MB_OK);
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    MarkShortcutRunAsAdmin(ExpandConstant('{autoprograms}\11 Companion (admin).lnk'));
    MarkShortcutRunAsAdmin(ExpandConstant('{autodesktop}\11 Companion (admin).lnk'));
    if not IsCompanionUpdate then InstallOllama;
  end;
end;
