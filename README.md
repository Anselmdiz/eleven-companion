# Eleven Companion

A voice and text assistant for HorizonXI on Windows. Ask about gear, routes, fishing spots and missions while you play.

**[Download Eleven Companion for Windows x64](https://github.com/Anselmdiz/eleven-companion/releases/latest/download/ElevenCompanionSetup.exe)**

[Release notes and checksum](https://github.com/Anselmdiz/eleven-companion/releases/latest) · [Player guide](app/docs/help.md) · [Report an issue](https://github.com/Anselmdiz/eleven-companion/issues)

![Eleven Companion showing a sample character and a conversation about jobs and gil](app/docs/companion.png)

## First launch

1. Run **ElevenCompanionSetup.exe** on Windows 10 or 11 (64-bit). The installer checks for Ollama and downloads it if needed. No Python or Git setup is required.
2. Launch **Eleven Companion**. Keep the app open and connected while it downloads the default models and voice and builds the wiki index. Allow at least 8 GB for the models, plus space for the application, Ollama and wiki. The first launch takes longer than later ones.
3. In **Settings**, choose your microphone and add your public HorizonXI character name if you want personalized answers.
4. Hold **Scroll Lock**, ask “Where can I fish Moat Carp?” and release. You can also type a question in **Companion**.

The Windows installer is unsigned. Check the SHA-256 file on the release page before running it. For installation details, updates or troubleshooting, see [Install on Windows](app/docs/INSTALL.md).

## What you can ask

- **Character** — “What rings am I wearing?” or “What level is my Black Mage?”
- **Atlas** — “How do I get from Northern San d’Oria to Selbina?” Open the destination in the interactive map.
- **Quests & missions** — Search by name, nation or mission number.
- **Knowledge base** — Look up items, zones and monsters. Check the linked sources behind an answer.

## Privacy

Speech recognition, voice synthesis and the language model run locally. The app uses the internet for downloads, wiki updates, searches, public character data and optional prices. The app never asks for your game password or reads the game client. Keep your optional PSXI token private. Review diagnostics before sharing them.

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
