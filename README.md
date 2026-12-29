# MOZI · UNO Q runtime

[English](README.md) | [中文](docs/zh/项目介绍.md)

[MOZI official website](https://www.zhibanpanda.com/mozi)

MOZI is a desktop humanoid robot runtime for Arduino UNO Q: Linux runs the web UI, policy inference and control loop; the STM32 firmware handles IMU and servo communication. The default web port is `1024`.

> **Safety:** Support or suspend the robot and provide an independent hardware emergency stop before applying motor power. The web UI/API has no authentication; use only on a trusted, isolated network. Software disarm is not a hardware emergency stop.

## Robot demos

| Walking | Stand-up |
| :---: | :---: |
| ![Walking](docs/media/mozi_walk.gif) | ![Stand-up](docs/media/mozi_standup.gif) |
| MOZI demonstrating its walking gait | MOZI getting up from the ground |

| Running | Standing long jump |
| :---: | :---: |
| <img src="docs/media/mozi_run.gif" alt="Running" width="270"> | <img src="docs/media/mozi_long_jump.gif" alt="Standing long jump" width="270"> |
| MOZI running at speed | MOZI jumping forward from a standstill |

| Side flip | Backflip |
| :---: | :---: |
| <img src="docs/media/mozi_side_flip.gif" alt="Side flip" width="270"> | <img src="docs/media/mozi_backflip.gif" alt="Backflip" width="270"> |
| MOZI performing a side flip | MOZI performing a backflip |

| Horizontal bar hang | Kick |
| :---: | :---: |
| <img src="docs/media/mozi_bar_hang.gif" alt="Horizontal bar hang" width="270"> | <img src="docs/media/mozi_leg_kick.gif" alt="Kick" width="270"> |
| MOZI hanging from a horizontal bar | MOZI demonstrating a kick |

These GIFs are demonstrations, not a guarantee that their exact policies or configurations are included or validated in this repository.

> **External dance models & demo GIF notice:** The dance policy bundles under `python/mozi/models/` (including embedded reference trajectories) and demonstration GIFs under `docs/media/` are derived from public datasets or online reference videos solely for **learning, research, and technical demonstration**. If any material infringes your copyright or other rights, please open a [GitHub Issue](.github/ISSUE_TEMPLATE/takedown_request.md) and we will remove it promptly upon verification.

## This repository

This repository contains the Arduino App Lab application, firmware, deployment tools, tests and documentation for the MOZI runtime. The web UI and HTTP API use port `1024` by default. The runtime includes a configured walking model and supports compatible velocity and motion-playback policy bundles, subject to the policy and hardware checks described in the documentation.

| Goal | Guide |
| --- | --- |
| Flash the Arduino UNO Q image | [Image flashing guide](docs/en/moziImageFlash.md) · [中文](docs/zh/镜像烧录.md) · [Video tutorial: Image flashing and software setup (Bilibili)](https://www.bilibili.com/video/BV1Uk2MzzEoX/) |
| Install, calibrate and deploy policies to the robot | [Deployment](docs/en/deployment.md) |
| Understand the control loop, communication and diagnostics | [Runtime architecture](docs/en/architecture.md) |
| Understand policy bundles and compatibility | [Policy format](docs/en/policy-format.md) |
| Develop and run checks | [Contributing](CONTRIBUTING.md) |

The repository does **not** include a complete mechanical design, BOM, manufacturing instructions or the training project. Optional motion-policy packaging and validation may require a separately obtained training checkout; motion bundles are not included by default. See the [deployment guide](docs/en/deployment.md).

The Python wheel is a **runtime library for development and integration**, not a complete deployable robot application. It includes the `mozi` package and the configured walking model and descriptor, but not the App Lab entry point, web assets, MCU sketch, deployment tools or motion bundles. Installing the wheel alone does not run the robot. Model and reference-motion redistribution rights still need confirmation before any public release; see the [notices](THIRD_PARTY_NOTICES.md).

## Documentation

**Required reading before use:** Please read the entire [MOZI Runtime Wiki](https://github.com/ZhibanpandaRobot/mozi_runtime/wiki) carefully.

- [English documentation](docs/en/index.md) · [中文文档](docs/zh/索引.md)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Versioning](docs/en/versioning.md)
- [Licenses and provenance](THIRD_PARTY_NOTICES.md)

## Repository layout

```text
mozi_runtime/
├── .github/          Issue and pull request templates, CI
├── assets/           Web control interface
├── docs/
│   ├── en/           English documentation
│   ├── zh/           Chinese documentation
│   ├── licenses/     Third-party license texts
│   └── media/        Documentation images and videos
├── python/
│   ├── main.py       App Lab entry point: control process
│   ├── webui.py      Web UI / HTTP API process (RPC to main.py)
│   └── mozi/         Runtime, policies, diagnostics and walking model
├── sketch/           STM32 firmware and bridge preparation tools
├── tests/            Python, native protocol and browser checks
├── tools/            Policy deployment tool
├── app.yaml          Arduino App Lab application configuration
└── pyproject.toml    Python package metadata and dependencies
```

Generated reports, logs and locally supplied motion bundles are not part of the default tracked repository.

## License and commercial use

Original MOZI runtime code and documentation are licensed under [GNU GPL v3](LICENSE). Commercial use and sale are permitted under its terms. Distribution of covered software, including modified versions, binaries or software bundled with a robot, requires compliance with GNU GPL v3, including providing corresponding source code as required by the license. Private use alone does not require publication of source code.

Third-party code retains its own license terms and notices. Model, motion and media rights require separate confirmation; see [licenses and provenance](THIRD_PARTY_NOTICES.md).
