# Publishing a Windows update

The app reads the signed manifest attached to the latest public GitHub release. The updater ignores commits, drafts and files on other branches. Keep earlier release assets available for users who already accepted an update.

1. Update `VERSION` in `app/jarvis/updates.py` and `AppVersion` in `packaging/setup.iss` to the same three-part version. Never reuse a published version.
2. Run the tests, build with `packaging\build.bat` and verify the resulting Windows app. Use a clean staging directory containing the final `ElevenCompanionSetup.exe`.
3. On the publisher's Windows account, run `app\.venv\Scripts\python.exe packaging\sign_update.py dist` from the repository root, replacing `dist` with the staging directory if needed. Do not rebuild or modify the installer after signing.
4. Create a draft release tagged `vX.Y.Z` at the tested commit. Upload `ElevenCompanionSetup.exe`, `ElevenCompanionSetup.exe.sha256` and `ElevenCompanionUpdate.json`. Check the uploaded asset sizes and SHA-256 digests before marking the release as latest.
5. Confirm that the public [update manifest](https://github.com/Anselmdiz/eleven-companion/releases/latest/download/ElevenCompanionUpdate.json) matches the staged file. Use **Check for updates** from a previous installation on a test PC and verify the version after restart.

## Signing identity

The signing script uses [PyNaCl](https://pynacl.readthedocs.io/en/latest/signing/) to sign the version, size and SHA-256 digest. The public verification key ships in the app. Only the publisher needs the private key. The installer does not carry an Authenticode certificate.

The publisher's seed is protected by Windows DPAPI in `%LOCALAPPDATA%\ElevenCompanionPublisher\update.dpapi`. Keep it out of the repository and release assets. Back up the publisher's Windows profile securely before moving machines. Copying that file alone to another Windows account is insufficient.

The `--init` option is for provisioning a new signing identity. It reuses an existing key and prints only its public key. If the private key is lost, existing installations cannot verify a new signing identity. A manual upgrade would be required. To rotate proactively, use the old key to sign a transition release that trusts the new key.
