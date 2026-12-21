# Install Eleven Companion on Windows

## Requirements

Use 64-bit Windows 10 22H2 or Windows 11, current graphics drivers and a network connection for setup. Allow about 20 GB free for the app, model downloads, temporary files and wiki. Additional models need more space. Building from source requires Python 3.12 and Inno Setup 6.3 or later.

## Install Ollama

Install [Ollama for Windows](https://ollama.com) and start it. The Eleven Companion installer also checks for Ollama and can download it if missing. Eleven Companion automatically downloads its recommended Qwen 3.5 model and nomic-embed-text. Manual downloads are optional. For a PC with at least 16 GB of RAM and a 12 GB class GPU, the corresponding commands are

```powershell
ollama pull qwen3.5:9b
ollama pull nomic-embed-text
```

The first model answers questions. The automatic preset uses qwen3.5:4b on 6–10 GB class graphics cards with 16 GB or more of RAM, and qwen3.5:2b on smaller or unrecognized configurations. The second helps search the wiki. Keep your preferred local model selected in Settings when upgrading.

## Install or update

1. If building from source, keep the full project together and run `packaging\build.bat`. It checks prerequisites, prepares the Python environment, bundles Eleven Companion with PyInstaller and builds `dist\ElevenCompanionSetup.exe` with Inno Setup. The first build can take several minutes.
2. Quit Eleven Companion from the system tray. Run the installer and keep the original install directory when updating. The default is `%LOCALAPPDATA%\Eleven Companion`.
3. Open **11 Companion** from the desktop or Start menu. Look for the blue crystal. Let the language model, English voice, speech recognition and wiki finish loading. Indexing the full wiki takes longer than subsequent launches.
4. Open **Settings** to select a microphone, audio output, hotkey and public character name. Use the same key for Discord Push to Mute. For Auction House prices, enter the optional PSXI token in Settings. Never enter your game password.
5. Hold Scroll Lock and ask “Where can I fish Moat Carp?” Release the key to hear the answer.

Older language settings are ignored. Updates keep existing data and do not require a fresh wiki download. To try code changes, launch [Eleven Companion DEV](../../README.md#run-on-windows) after fully quitting the installed version.

## Hardware and updates

Open **Settings → AI model (Ollama)** to check the recommendation and the active speech engine. Users upgrading from 1.0 keep their existing model and can select **Recommended** to switch. If game performance drops, try **Gaming mode** and restart the app. A manually selected speech model takes priority over automatic tuning.

The default `ollama_keep_alive = "auto"` in new installations lets Ollama release idle models after 2 minutes on the 2B hardware profile or 5 minutes on the 4B profile. The 9B profile keeps them warm. Existing configuration files remain unchanged. You can set this value in config.toml and restart to opt in after upgrading.

The installer includes the Vulkan speech runtime. On NVIDIA cards the app checks for compatible cuBLAS files installed with Ollama and verifies both SHA-256 digests before reuse. When needed it retrieves missing libraries from the official Windows wheels on PyPI and verifies their SHA-256 digests. The cuDNN package is a fallback for engines that request it. If setup fails, speech recognition falls back to CPU. Check your connection, update your graphics driver and restart to retry.

## Troubleshooting

Open **Diagnostics** and run the checks. The command-line alternative is `app\diag.bat`. Review the report and the logs under `%LOCALAPPDATA%\Eleven Companion\logs` before sharing. Leave out personal data, tokens and configuration files.

## Uninstall

Use **Installed apps** in Windows Settings. The uninstaller keeps local data and logs. Back up your pins, notes and configuration before removing any remaining files. Ollama and its models are managed separately.
