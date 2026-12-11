# Versioning and compatibility policy

[中文](../zh/版本策略.md) · [Documentation index](index.md)

- The Python package version is defined in `pyproject.toml`. The current `0.1.0` is package metadata, not evidence of a public release.
- During `0.x`, interfaces, configuration and policy formats may change. Describe breaking changes and migration steps in release notes. Before `1.0.0`, define the stable public interfaces; thereafter distinguish incompatible changes, compatible features and compatible fixes by major, minor and patch versions.
- The package version is not the Linux/MCU protocol version, policy schema or model version. Document compatibility, upgrade order and rollback for each contract; do not silently introduce an incompatible format under the same protocol identifier.
- For each release record the source revision, firmware/runtime combination, dependencies and toolchain, model hashes, test results and known limitations. Review code, model and data licenses separately before public distribution.
