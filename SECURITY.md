# Security Policy

[English](SECURITY.md) | [中文](docs/zh/安全策略.md)

## Reporting a vulnerability

Please **do not** disclose security vulnerabilities, board credentials, private network addresses, or exploitable motor-control flaws in public GitHub issues.

- **Preferred channel (private):** Use GitHub's **Private Vulnerability Reporting** on this repository's **Security** tab (`Security → Advisories → Report a vulnerability`).
- **General non-sensitive bugs or content takedown requests:** Open a GitHub Issue using the templates in `.github/ISSUE_TEMPLATE/`.

## Operational security notes

1. **Unauthenticated Web UI / HTTP API:** The board control interface (`port 1024`) has no authentication. Use it **only on a trusted, isolated network**.
2. **Physical emergency stop:** Software disarm (`Esc`) is **not** a hardware emergency stop. Always support the robot and keep an independent hardware power cutoff within reach while servos are powered.
3. **Policy verification:** Only deploy ONNX policies and `policy.json` bundles from trusted sources; `tools/deploy_policy.py` verifies SHA-256 digests before publishing.
