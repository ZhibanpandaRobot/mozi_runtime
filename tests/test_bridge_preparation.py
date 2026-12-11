"""Test library-edit safety without modifying a user's Arduino installation."""

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def prepare_bridge(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "sketch/support"))
    spec = importlib.util.spec_from_file_location("prepare_bridge", ROOT / "sketch/support/prepare-bridge.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_patch_anchor_is_unique_and_idempotent(prepare_bridge):
    replace_once = prepare_bridge.replace_once
    assert replace_once("old", "old", "new") == "new"
    assert replace_once("new", "old", "new") == "new"
    with pytest.raises(ValueError):
        replace_once("unknown", "old", "new")
    with pytest.raises(ValueError):
        replace_once("old old", "old", "new")


def test_backup_preserves_first_version(prepare_bridge, tmp_path):
    header = tmp_path / "bridge.h"
    header.write_text("original")
    prepare_bridge.write_with_backup(header, "first patch")
    prepare_bridge.write_with_backup(header, "second patch")
    assert header.read_text() == "second patch"
    assert header.with_suffix(".h.original").read_text() == "original"


def make_library(directory, name, version):
    directory.mkdir(parents=True)
    (directory / 'library.properties').write_text(f'name={name}\nversion={version}\n')
    (directory / 'src').mkdir()
    return directory


def test_library_lookup_refuses_missing_or_ambiguous_paths(prepare_bridge, tmp_path):
    name, version = prepare_bridge.BRIDGE_NAME, prepare_bridge.BRIDGE_VERSION
    with pytest.raises(ValueError):
        prepare_bridge.resolve_library(tmp_path, name, version)
    first = make_library(tmp_path / f'{name}_{version}_first' / name, name, version)
    assert prepare_bridge.resolve_library(tmp_path, name, version) == first / 'src'
    make_library(tmp_path / f'{name}_{version}_second' / name, name, version)
    with pytest.raises(ValueError):
        prepare_bridge.resolve_library(tmp_path, name, version)


def test_user_libraries_and_wrong_versions(prepare_bridge, tmp_path):
    name, version = prepare_bridge.RPC_NAME, prepare_bridge.RPC_VERSION
    library = make_library(tmp_path / name, name, version)
    assert prepare_bridge.resolve_library(tmp_path, name, version) == library / 'src'
    (library / 'library.properties').write_text(f'name={name}\nversion=0.4.0\n')
    with pytest.raises(ValueError, match='expected Arduino_RPClite'):
        prepare_bridge.resolve_library(tmp_path, name, version)


@pytest.mark.parametrize('version', ['0.3.0', '0.3.1'])
def test_supported_rpc_versions(prepare_bridge, tmp_path, version):
    name = prepare_bridge.RPC_NAME
    library = make_library(tmp_path / name, name, version)
    assert prepare_bridge.library_source(
        library, name, prepare_bridge.RPC_SUPPORTED_VERSIONS) == library / 'src'


def test_multiple_rpc_versions_require_explicit_selection(prepare_bridge, tmp_path):
    name = prepare_bridge.RPC_NAME
    for version in prepare_bridge.RPC_SUPPORTED_VERSIONS:
        make_library(tmp_path / f'{name}_{version}_cache' / name, name, version)
    with pytest.raises(ValueError, match='found 2'):
        prepare_bridge.resolve_library(tmp_path, name, prepare_bridge.RPC_SUPPORTED_VERSIONS)


def test_check_mode_is_read_only(prepare_bridge, monkeypatch, tmp_path):
    bridge = make_library(tmp_path / prepare_bridge.BRIDGE_NAME,
                          prepare_bridge.BRIDGE_NAME, prepare_bridge.BRIDGE_VERSION)
    rpc = make_library(tmp_path / prepare_bridge.RPC_NAME,
                       prepare_bridge.RPC_NAME, prepare_bridge.RPC_VERSION)
    header = bridge / 'src/bridge.h'
    header.write_text('original')
    generated = rpc / 'src/mozi_msgpack_frame.h'
    monkeypatch.setattr(prepare_bridge, 'planned_updates',
                        lambda *_: {header: 'prepared', generated: 'framing'})
    with pytest.raises(ValueError, match='missing or outdated'):
        prepare_bridge.prepare(tmp_path, check=True)
    assert header.read_text() == 'original'
    assert not generated.exists()
    assert not header.with_suffix('.h.original').exists()
    prepare_bridge.prepare(tmp_path)
    prepare_bridge.prepare(tmp_path, check=True)
    prepare_bridge.prepare(tmp_path)
    assert header.with_suffix('.h.original').read_text() == 'original'


def test_explicit_selection_requires_both_paths(prepare_bridge, tmp_path):
    with pytest.raises(ValueError, match='together'):
        prepare_bridge.prepare(bridge_dir=tmp_path)


def test_profile_matches_installed_device_versions(prepare_bridge):
    profile = (ROOT / 'sketch/sketch.yaml').read_text()
    for name, version in ((prepare_bridge.BRIDGE_NAME, prepare_bridge.BRIDGE_VERSION),
                          (prepare_bridge.RPC_NAME, prepare_bridge.RPC_VERSION)):
        assert f'{name} ({version})' in profile


@pytest.mark.parametrize('table', [False, True])
def test_library_selection_from_verbose_log(prepare_bridge, tmp_path, table):
    log = tmp_path / 'build.log'
    paths = [tmp_path / 'cache with spaces/Arduino_RouterBridge', tmp_path / 'other/Arduino_RPClite']
    names = [prepare_bridge.BRIDGE_NAME, prepare_bridge.RPC_NAME]
    versions = [prepare_bridge.BRIDGE_VERSION, prepare_bridge.RPC_VERSION]
    lines = []
    for name, version, path in zip(names, versions, paths):
        lines.append(f'{name}  {version}  {path}' if table else
                     f'Using library {name} at version {version} in folder: {path}')
    log.write_text('\n'.join(lines) + '\n')
    assert prepare_bridge.libraries_from_build_log(log) == tuple(paths)
    # Duplicate reports of the same selection are harmless.
    log.write_text(log.read_text() * 2)
    assert prepare_bridge.libraries_from_build_log(log) == tuple(paths)
    log.write_text(log.read_text() + f'{names[1]} {versions[1]} /another/cache\n')
    with pytest.raises(ValueError, match='found 2'):
        prepare_bridge.libraries_from_build_log(log)


def test_include_stack_is_not_a_library_selection(prepare_bridge, tmp_path):
    log = tmp_path / 'build.log'
    log.write_text('from /cache/Arduino_RouterBridge/src/bridge.h:21:\n')
    with pytest.raises(ValueError, match='found 0'):
        prepare_bridge.libraries_from_build_log(log)
