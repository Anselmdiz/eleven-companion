# Install Eleven Companion on Windows

## Requirements

Use Windows 10 or 11, a current NVIDIA driver for GPU acceleration and a network connection for the first downloads. Allow at least 8 GB of free space for the basic models, plus room for the app, wiki and any additional models. Building from source requires Python 3.12 and Inno Setup 6.3 or later.

## Install Ollama

Install [Ollama for Windows](https://ollama.com) and start it. The Eleven Companion installer also checks for Ollama and can download it if missing. You can let Eleven Companion fetch the default models or download them first.

```powershell
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

The first model answers questions. The second helps search the wiki. Keep your preferred local model selected in Settings when upgrading.

## Install or update

1. If building from source, keep the full project together and run `packaging\build.bat`. It checks prerequisites, prepares the Python environment, bundles Eleven Companion with PyInstaller and builds `dist\ElevenCompanionSetup.exe` with Inno Setup. The first build can take several minutes.
2. Quit Eleven Companion from the system tray. Run the installer and keep the original install directory when updating. The default is `%LOCALAPPDATA%\Eleven Companion`.
3. Start Eleven Companion from the desktop shortcut. Let the language model, English voice, speech recognition and wiki finish loading. Indexing the full wiki takes longer than subsequent launches.
4. Open **Settings** to select a microphone, audio output, hotkey and public character name. Use the same key for Discord Push to Mute. For Auction House prices, enter the optional PSXI token in Settings. Never enter your game password.
5. Hold Scroll Lock and ask “Where can I fish Moat Carp?” Release the key to hear the answer.

Older language settings are ignored. Updates keep existing data and do not require a fresh wiki download. To try code changes, launch [Eleven Companion DEV](../../README.md#run-on-windows) after fully quitting the installed version.

## Troubleshooting

Open **Diagnostics** and run the checks. The command-line alternative is `app\diag.bat`. Review the report and the logs under `%LOCALAPPDATA%\Eleven Companion\logs` before sharing. Leave out personal data, tokens and configuration files.

## Uninstall

Use **Installed apps** in Windows Settings. The uninstaller keeps local data and logs. Back up your pins, notes and configuration before removing any remaining files. Ollama and its models are managed separately.
