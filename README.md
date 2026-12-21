# Eleven Companion

A voice and text assistant for HorizonXI on Windows. Ask about gear, routes, fishing spots and missions while you play.

**[Download Eleven Companion for Windows x64](https://github.com/Anselmdiz/eleven-companion/releases/latest/download/ElevenCompanionSetup.exe)**

[Release notes and checksum](https://github.com/Anselmdiz/eleven-companion/releases/latest) · [Player guide](app/docs/help.md) · [Report an issue](https://github.com/Anselmdiz/eleven-companion/issues)

![Eleven Companion showing a sample character and a conversation about jobs and gil](app/docs/companion.png)

## First launch

1. Run **ElevenCompanionSetup.exe** on Windows 10 or 11 (64-bit). The installer checks for Ollama and downloads it if needed. No Python or Git setup is required.
2. Launch **Eleven Companion**. Keep the app open and connected while it downloads models, the voice and any needed NVIDIA libraries, then builds the wiki index. Allow about 20 GB of free space for setup, downloads and the wiki. The first launch takes longer than later ones.
3. In **Settings**, choose your microphone and add your public HorizonXI character name if you want personalized answers.
4. Hold **Scroll Lock**, ask “Where can I fish Moat Carp?” and release. You can also type a question in **Companion**.

Look for the blue crystal **11 Companion** shortcut on your desktop or in the Start menu. To talk with a controller, open **Settings → Hotkey & microphone → Add shortcut**. Hold a button or combination on one controller and release it. You can add several shortcuts and keep using the keyboard. Choose buttons that won't interfere with your game.

The Windows installer is unsigned. Check the SHA-256 file on the release page before running it. For installation details, updates or troubleshooting, see [Install on Windows](app/docs/INSTALL.md).

## Performance settings

On first launch the app checks system RAM and dedicated GPU memory locally. It downloads **one** Qwen 3.5 chat model if missing. The smaller nomic-embed-text model powers wiki search. Speech uses a separate recognition model and the selected voice. No other Qwen sizes or voice packs are preloaded.

| Detected hardware | Recommended model |
| --- | --- |
| At least 16 GB RAM and a 12 GB class GPU | Qwen 3.5 9B |
| At least 16 GB RAM and a 6–10 GB class GPU | Qwen 3.5 4B |
| Smaller or unknown configuration | Qwen 3.5 2B |

On new installs the 2B and 4B hardware profiles release idle Ollama models after two and five minutes respectively. The next answer can take longer while the model reloads. The 9B profile keeps models warm. Updates keep your existing choices and leave downloaded models and caches in place. Open **Settings → AI model (Ollama)** to see the detected hardware and use **Recommended** to opt into automatic model selection. Choose **Qwen 3.5 (9B)** to request it directly. The app downloads a missing model before switching.

**Gaming mode** caps CPU threads and uses lighter automatic speech recognition. With default settings it lets Ollama unload idle models after two minutes. Restart Eleven Companion after changing this setting.

Speech recognition uses CUDA on supported NVIDIA systems, the included Vulkan engine on supported AMD and Intel systems, or the CPU. NVIDIA setup can reuse verified cuBLAS libraries from Ollama. Otherwise it downloads cuBLAS from PyPI (about 553 MB). The additional cuDNN package is only requested if the speech engine reports a cuDNN error. A bundled sample measures speech recognition speed locally. Automatic live transcription stays off on CPU or when the sample takes over 500 ms. The [Ollama hardware guide](https://docs.ollama.com/gpu) covers GPU support for the chat model separately.

## What you can ask

- **Character** — “What rings am I wearing?” or “What level is my Black Mage?”
- **Atlas** — “How do I get from Northern San d’Oria to Selbina?” Open the destination in the interactive map.
- **Quests & missions** — Search by name, nation or mission number.
- **Knowledge base** — Look up items, zones and monsters. Check the linked sources behind an answer.

## Privacy

Speech recognition, voice synthesis and the language model run locally. The app uses the internet for downloads, wiki updates, searches, public character data and optional prices. The app never asks for your game password or reads the game client. Keep your optional PSXI token private. Review diagnostics before sharing them.

The Windows speech runtime includes [whisper.cpp v1.9.6](https://github.com/ggml-org/whisper.cpp/tree/v1.9.6), built for x64 with Vulkan support. Its license is included in the runtime archive.

This is an unofficial fan project. The [White Mage equipment guide](https://classicffxi.fandom.com/wiki/White_Mage:_Guide_to_Weapons_and_Armor) informs the bundled gear shortlist. Game data comes primarily from the [HorizonXI wiki](https://horizonffxi.wiki/).

## Suggest a change

Fork this repository, create a branch in your fork and try your changes there. Open a pull request against `Anselmdiz/eleven-companion:main` to propose an update. Only the repository owner can merge it. Include a short description of what changed and how you tested it. Use a fictional character in screenshots and remove any tokens, chat history and personal details.

## Run on Windows

For development, use Python 3.12 and Inno Setup 6.3 or later. Run `packaging\build.bat` from the repository root to create `dist\ElevenCompanionSetup.exe`. After installation, `packaging\dev.bat` runs the source with the installed configuration. Quit the app in the system tray before switching.

To run the tests from the repository root, use PowerShell.

```powershell
py -3.12 -m venv app\.venv
app\.venv\Scripts\python.exe -m pip install -r app\requirements-dev.txt -c app\constraints.txt
Set-Location app
.\.venv\Scripts\python.exe -m pytest -q
```
