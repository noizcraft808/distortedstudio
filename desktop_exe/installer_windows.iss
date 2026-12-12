; Distorted Studio - Inno Setup Kurulum Sihirbazi Betigi
[Setup]
AppName=Distorted Studio
AppVersion=4.0.1
AppPublisher=Distorted Studio
DefaultDirName={autopf}\Distorted Studio
DefaultGroupName=Distorted Studio
OutputDir=..\dist_installer
OutputBaseFilename=DistortedStudio_Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
SetupIconFile=distorted_studio.ico

[Languages]
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\DistortedStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Distorted Studio"; Filename: "{app}\DistortedStudio.exe"
Name: "{autodesktop}\Distorted Studio"; Filename: "{app}\DistortedStudio.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\DistortedStudio.exe"; Description: "Distorted Studio'yu Simdi Baslat"; Flags: nowait postinstall skipifsilent
