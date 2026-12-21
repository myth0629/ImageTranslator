#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\ImageTranslator"
#endif

[Setup]
AppId={{B7E4A6D1-9C2F-4F1A-8E5D-3A7B1C9D2E4F}}
AppName=ImageTranslator
AppVersion={#AppVersion}
AppPublisher=myth0629
AppPublisherURL=https://github.com/myth0629/ImageTranslator
AppSupportURL=https://github.com/myth0629/ImageTranslator/issues
AppUpdatesURL=https://github.com/myth0629/ImageTranslator/releases
DefaultDirName={autopf}\ImageTranslator
DefaultGroupName=ImageTranslator
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist\release
OutputBaseFilename=ImageTranslator-Setup-v{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=force
RestartApplications=yes
ChangesAssociations=yes

[Languages]
#if FileExists(CompilerPath + "Languages\Korean.isl")
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"
#endif
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\ImageTranslator"; Filename: "{app}\ImageTranslator.exe"
Name: "{group}\ImageTranslator 제거"; Filename: "{uninstallexe}"
Name: "{autodesktop}\ImageTranslator"; Filename: "{app}\ImageTranslator.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.mtproj"; ValueType: string; ValueName: ""; ValueData: "ImageTranslator.Project"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\ImageTranslator.Project"; ValueType: string; ValueName: ""; ValueData: "ImageTranslator 프로젝트"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\ImageTranslator.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\ImageTranslator.exe,0"
Root: HKA; Subkey: "Software\Classes\ImageTranslator.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\ImageTranslator.exe"" ""%1"""

[Run]
Filename: "{app}\ImageTranslator.exe"; Description: "ImageTranslator 실행"; Flags: nowait postinstall skipifsilent
Filename: "{app}\ImageTranslator.exe"; Flags: nowait skipifnotsilent
