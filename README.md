# Eleven Companion

Eleven Companion is a free voice and text assistant for HorizonXI on Windows. It will always be free. Ask about a piece of gear, find a fishing spot or follow a mission while you play. The game can stay in the foreground.

**[Download Eleven Companion for Windows x64](https://github.com/Anselmdiz/eleven-companion/releases/latest/download/ElevenCompanionSetup.exe)**

[First launch](#first-launch) · [Player guide](app/docs/help.md) · [Updating](#updating) · [Release notes and checksum](https://github.com/Anselmdiz/eleven-companion/releases/latest) · [Report an issue](https://github.com/Anselmdiz/eleven-companion/issues)

**Already using 1.0–1.3?** Quit from the tray and run the latest installer once in the same folder. Starting with 1.4.0, you can update from inside Eleven Companion.

![Eleven Companion showing a sample character and a conversation about jobs and gil](app/docs/companion.png)

## First launch

1. Run **ElevenCompanionSetup.exe** on Windows 10 or 11 (64-bit). The installer checks for Ollama and downloads it if needed. No Python or Git setup is required.
2. Launch **Eleven Companion**. Keep the app open and connected while it downloads models, the voice and any needed NVIDIA libraries, then builds the wiki index. Allow about 20 GB of free space for setup, downloads and the wiki. The first launch takes longer than later ones.
3. Check **Companion → System status**. Once the local wiki is ready, try typing “Where can I fish Moat Carp near San d’Oria?” and press Enter. Click **Open in Atlas** when an answer includes a location. You can start with text alone.
4. For personalized advice, enter your public character name in **Settings → Character & prices** and click **Check**. Open **Character** to review your jobs, equipment, rank and nation. Enter your craft levels and gil manually. You never need to sign in to a game account.
5. In **Settings → Hotkey & microphone**, choose your microphone and output. Hold **Scroll Lock**, ask “What’s in my main hand?” and release. Follow up with “Can I upgrade it?” Press the hotkey again to interrupt.

Look for the blue crystal **11 Companion** shortcut on your desktop or in the Start menu. To talk with a controller, open **Settings → Hotkey & microphone → Add shortcut**. Hold a button or combination on one controller and release it. You can add several shortcuts and keep using the keyboard. Choose buttons that won't interfere with your game.

The Windows installer is unsigned. Check the SHA-256 file on the release page before running it. For installation details, updates or troubleshooting, see [Install on Windows](app/docs/INSTALL.md).

## Updating

Click the version in the top bar to open **App updates**. The Windows installation checks GitHub when it starts and every 12 hours. Click **Check for updates** to check immediately. Choose **Update now** to download, verify, install and reopen the app, or **Later** to keep playing. The app verifies an Ed25519 signature on the release metadata and checks the installer against its SHA-256 digest. Use the regular shortcut for updates. The app will not run the updater from an elevated session.

The wiki and the application update separately. Updating Eleven Companion keeps your local profile, models, pins and wiki. Only published releases appear here. A commit to `main` alone does not trigger an update.

## Your first session

| What you want to do | Where to start |
| --- | --- |
| Talk without leaving the game | [Keyboard, controller, Discord, voice previews and live transcription](app/docs/help.md#discord-and-sound) |
| Ask a follow-up or interrupt the voice | [Asking questions](app/docs/help.md#asking-questions). Type `stop talking` or send the next question. |
| Check gear, trained levels and personal notes | [Character](app/docs/help.md#character). Ask “What level is my Black Mage?” then “And as a subjob?” |
| Find enemies, routes and fishing spots | [Atlas and personal pins](app/docs/help.md#maps-and-pins). Switch layers or select a route step to inspect a grid square. |
| Look up a quest or plan nation missions | [Search](app/docs/help.md#search). Try “Smash the Orcish Scouts” in **Quests & missions**. Rank alone cannot tell which mission you completed last. |
| Compare gear options | Ask “What is my cheapest upgrade?” to compare single-item medians for verified improvements. Narrow the search by slot, job or stat. [White Mage advice](app/docs/help.md#search) also uses a community guide. |
| Check auction prices | [Optional PSXI setup](app/docs/help.md#prices). Prices are historical medians. |
| Fix a problem | [Troubleshooting](app/docs/help.md#troubleshooting). Run **Diagnostics → Quick check** and review the report before sharing. |

Open **Help** in the app to search this guide offline. Questions and replies are in English.

## Achievements in the development version

Open **Achievements** to preview animated Windows banners, chimes and voice alerts without an account. While the app runs, it checks for recent unlocks every 30 seconds and can flag level and rank milestones that still appear locked. [Setup and controls](app/docs/help.md#achievements) cover linking HorizonXI to RetroAchievements, syncing the base game and three expansions, and following local guides and Atlas links. The optional sync sends your RetroAchievements username and Web API key to RetroAchievements. Keep the key private. Check [HorizonXI's third-party tool rules](https://horizonxi.com/rules) before use during play.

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

## How it works

Eleven Companion transcribes speech locally and checks your question against the character sheet and a searchable copy of the HorizonXI Wiki. Direct questions such as “What’s my Fishing level?” use saved values. For more complex questions the local model can combine several lookups. The window shows supporting details and sources. Open **Knowledge base** to inspect an entry directly.

Ask “What is Trick Staff II?” and then “How do I unlock it?” to try a follow-up. Name the subject again after three minutes of inactivity. Say “New question” to clear the conversation context. The app asks before conducting a web search.

## Privacy

Speech recognition, voice synthesis and the language model run locally. The app uses the internet for downloads, wiki updates, searches, public character data and optional prices. The app never asks for your game password or reads the game client. Keep your optional PSXI token private. Review diagnostics before sharing them.

The Windows speech runtime includes [whisper.cpp v1.9.6](https://github.com/ggml-org/whisper.cpp/tree/v1.9.6), built for x64 with Vulkan support. Its license is included in the runtime archive.

## Credits

Created by [Anselmdiz](https://github.com/Anselmdiz) and [Paygnou](https://github.com/Paygnou).

This project would not be possible without the HorizonXI community. Special thanks to the [HorizonXI Wiki](https://horizonffxi.wiki/) editors, researchers and map contributors who document the game, verify details and keep the guides current. Thank you to everyone who tests Eleven Companion and shares feedback.

The [Classic FFXI White Mage equipment guide](https://classicffxi.fandom.com/wiki/White_Mage:_Guide_to_Weapons_and_Armor) informs the gear shortlist. Eleven Companion is an unofficial fan project.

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
