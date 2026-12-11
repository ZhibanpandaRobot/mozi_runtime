# SPDX-License-Identifier: GPL-3.0-only
"""Stage a validated policy and check replay equivalence before publication."""

import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from mozi.policy.bundle import load_bundle
from mozi.policy.spec import CONTRACT_FILE, PUBLIC_SCHEMA, SPEC_FILE, load_document, parse_spec, sha256_file

GOLDEN_FILE = "golden.npz"
MOTION_FILE = "motion.npz"
GOLDEN_SEED = 20261105
GOLDEN_SAMPLES = 32
GOLDEN_STD = 0.5
GOLDEN_TOLERANCE = 1e-4  # Same-backend replay; a larger error means a different actor/runtime.
MAX_COPY_BYTES = 64 * 1024 * 1024  # Bundles are small; refuse to copy unexpected large files.


_TIMESTAMP_DIR_RE = re.compile(r"^\d{8}_\d{6}(?:_\d+)?$")
_GENERIC_PARENT_NAMES = {"runs", "policies", "models", "tmp", "export", "exports", "output", "outputs"}


def bundle_name(source: Path) -> str:
    """ASCII directory name: robust for URLs, shells and the App Lab sync.

    When importing a timestamped run folder such as ``rl/runs/popping_c01/20261121_161500``,
    automatically derive the semantic motion name (``popping_c01``) from its parent directory.
    """
    if source.is_file() and source.name in ("policy.onnx", SPEC_FILE, CONTRACT_FILE):
        source = source.parent
    raw = source.stem if source.is_file() else source.name
    if _TIMESTAMP_DIR_RE.fullmatch(raw) and source.parent.name.lower() not in _GENERIC_PARENT_NAMES:
        raw = source.parent.name
    name = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)).strip("_.")
    if not name:
        raise SystemExit("Cannot derive an ASCII bundle name; pass --name")
    return name


def golden_vectors(bundle):
    rng = np.random.default_rng(GOLDEN_SEED)
    inputs = rng.normal(0.0, GOLDEN_STD, (GOLDEN_SAMPLES, bundle.observation_dim)).astype(np.float32)
    inputs[0] = 0.0
    return inputs, bundle.infer(inputs)


def _copy_checked(source_file: Path, dest_file: Path):
    if source_file.stat().st_size > MAX_COPY_BYTES:
        raise SystemExit(f"Refusing to copy unexpectedly large file {source_file.name}")
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_file, dest_file)  # Plain file mode, not the Windows-mount 0777.


def _stage_playback(selected, staging, original, name, loop, compact):
    source = original.spec.root
    selected_doc = json.loads(selected.read_bytes()) if selected.suffix == ".json" and selected.is_file() else None
    document = load_document(source, selected_doc)
    document.pop("golden", None)
    document["name"] = name
    model = document["onnx"]["file"]
    _copy_checked(source / model, staging / "policy.onnx")
    document["onnx"].update(file="policy.onnx", sha256=sha256_file(staging / "policy.onnx"))
    ref = document.get("reference") or {}
    if "file" in ref:
        _copy_checked(source / ref["file"], staging / ref["file"])
    # Persist resolved firmware gain and delay metadata inside policy.json so deployed bundles never need motor.json.
    document["actuator"] = original.spec.actuator
    if compact:
        document.pop("golden", None)
    else:
        if (source / CONTRACT_FILE).is_file():
            _copy_checked(source / CONTRACT_FILE, staging / CONTRACT_FILE)
            if model != "policy.onnx":
                contract = json.loads((staging / CONTRACT_FILE).read_bytes())
                if contract.get("file") == model:
                    contract["file"] = "policy.onnx"
                    (staging / CONTRACT_FILE).write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
        if original.spec.reference_source == "onnx_buffers":
            motion_path = staging / MOTION_FILE
            np.savez(motion_path, **original.reference.export_arrays())
            ref = {"file": MOTION_FILE, "sha256": sha256_file(motion_path)}
            if original.spec.reference_anchor_body is not None:
                ref["anchor_body"] = original.spec.reference_anchor_body
            document["reference"] = ref
    if loop:
        if document.get("onnx", {}).get("metadata", {}).get("cyclic_motion") != "true":
            raise SystemExit("--loop requires a policy trained with cyclic_motion='true'")
        document["lifecycle"].update(end="run_until_stopped", end_policy_s=0.0, cyclic=True)
    if not compact:
        inputs, outputs = golden_vectors(original)
        np.savez(staging / GOLDEN_FILE, input=inputs, output=outputs)
        document["golden"] = {"file": GOLDEN_FILE, "tolerance": GOLDEN_TOLERANCE}
    parse_spec(staging, document)
    document.update(schema=PUBLIC_SCHEMA, role="playback")
    (staging / SPEC_FILE).write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


_PRELOADED_BUNDLE_CACHE: dict[tuple[str, tuple], object] = {}


def _file_stat_sig(source: Path) -> tuple:
    root = source.parent if source.is_file() else source
    entries = []
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_file():
                st = child.stat()
                entries.append((child.name, st.st_size, st.st_mtime_ns))
    return tuple(entries)


def load_bundle_cached(source: Path):
    """Load and memoize a source bundle by directory stat signature across verify + pack."""
    resolved = source.resolve()
    key = (str(resolved), _file_stat_sig(resolved))
    cached = _PRELOADED_BUNDLE_CACHE.get(key)
    if cached is not None:
        return cached
    bundle = load_bundle(source)
    _PRELOADED_BUNDLE_CACHE[key] = bundle
    return bundle


def import_policy(source: Path, destination_root: Path, name: str | None = None, force=False, loop=False,
                  compact=False) -> Path:
    source = source.resolve()
    original = load_bundle_cached(source)
    name = name or bundle_name(source)
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name):
        raise SystemExit("Invalid --name for a policy directory")
    target = destination_root.resolve() / name
    if target == source or target in source.parents:
        raise SystemExit("Choose a deployment directory separate from the source export")
    if target.exists() and not force:
        raise SystemExit(f"{target} already exists; pass --force to replace it")
    destination_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination_root, prefix=f".{name}.") as temporary:
        staging = Path(temporary) / name
        staging.mkdir()
        if original.role == "velocity":
            if loop:
                raise SystemExit("--loop is only for cyclic motion playback")
            _copy_checked(original.path, staging / "policy.onnx")
            from mozi.policy.velocity import velocity_document
            description = velocity_document(original, staging / "policy.onnx", name)
            (staging / SPEC_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
        else:
            _stage_playback(source, staging, original, name, loop, compact)
        imported = load_bundle(staging)
        if original.role == "velocity" or compact:
            inputs, expected = golden_vectors(original)
            np.testing.assert_allclose(imported.infer(inputs), expected, rtol=0, atol=GOLDEN_TOLERANCE)
        lock = os.open(destination_root, os.O_RDONLY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            backup = Path(temporary) / ".previous"
            if target.exists():
                if not force:
                    raise SystemExit(f"{target} already exists")
                target.rename(backup)
            try:
                staging.rename(target)
            except OSError:
                if backup.exists():
                    backup.rename(target)
                raise
        finally:
            os.close(lock)
    summary = imported.summary()
    print(f"Imported {summary['role']} policy {name} -> {target}")
    print(f"  {summary['observation_dim']} inputs -> {len(summary['joints'])} joints")
    return target
