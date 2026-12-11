# Contributing

[English](CONTRIBUTING.md) | [中文](docs/zh/贡献指南.md)

Thank you for contributing. Please discuss substantial changes in an issue first, and keep pull requests focused. Do not publish credentials, private network details, personal paths, or unlicensed models, motion data or hardware assets.

Original contributions are distributed under [GNU GPL v3](LICENSE). Submit them only if you have the necessary rights; third-party material retains its own licenses and notices. See [licenses and provenance](THIRD_PARTY_NOTICES.md).

## Development

Use Python 3.10 or newer. On a POSIX development machine, activate the Conda environment `mozi_train` and run from the repository root (if `mozi_train` is not installed, create a standalone Conda environment and run `pip install -e '.[test]'` first):

```sh
conda activate mozi_train
python -m pytest -q
node --check assets/app.js
```

Native tests require a C++17 compiler; browser tests require Chrome or Chromium. Tests can skip when prerequisites are missing. The official-library compatibility tests additionally require `MOZI_ARDUINO_ARCHIVES`; see the architecture guide. Host tests do not substitute for a clean UNO Q build or hardware validation.

## Changes

- Preserve joint order, units, protocol compatibility and safety invariants; document intentional changes and add regression tests.
- Update both `docs/zh/` and `docs/en/` when user-facing behavior changes. Put shared images and videos in `docs/media/` with clear provenance and redistribution permission.
- Include test commands, results, skipped checks and, for hardware work, the board, firmware, model hash and test setup in the PR.
- Follow the [versioning policy](docs/en/versioning.md).
- Do not perform live robot tests without a supported or suspended robot, an independent hardware emergency stop and an appropriate operator.

