"""Opt-in offline checks against downloaded official library archives, not mocks.

Set MOZI_ARDUINO_ARCHIVES to a directory containing the versioned ZIPs listed
below. Nothing is downloaded and no installed Arduino library is modified.
"""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = (
    ('Arduino_RouterBridge', '0.4.3'), ('Arduino_RPClite', '0.3.0'),
    ('MsgPack', '0.4.2'), ('ArxContainer', '0.7.0'),
    ('ArxTypeTraits', '0.3.2'), ('DebugLog', '0.8.4'),
)


@pytest.fixture(params=['0.3.0', '0.3.1'], ids=['rpc030', 'rpc031'])
def upstream(tmp_path, monkeypatch, request):
    archives = os.environ.get('MOZI_ARDUINO_ARCHIVES')
    if not archives:
        pytest.skip('Set MOZI_ARDUINO_ARCHIVES to run real upstream library tests')
    libraries = {}
    for name, version in LIBRARIES:
        if name == 'Arduino_RPClite':
            version = request.param
        with zipfile.ZipFile(Path(archives) / f'{name}-{version}.zip') as archive:
            archive.extractall(tmp_path)
        libraries[name] = tmp_path / f'{name}-{version}'
    monkeypatch.syspath_prepend(str(ROOT / 'sketch/support'))
    spec = importlib.util.spec_from_file_location('prepare_bridge', ROOT / 'sketch/support/prepare-bridge.py')
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    return prepare, libraries


def test_real_library_prepare_and_check(upstream):
    prepare, libraries = upstream
    selected = dict(bridge_dir=libraries['Arduino_RouterBridge'], rpc_dir=libraries['Arduino_RPClite'])
    with pytest.raises(ValueError, match='missing or outdated'):
        prepare.prepare(**selected, check=True)
    assert not list(libraries['Arduino_RouterBridge'].rglob('*.original'))
    prepare.prepare(**selected)
    before = {path: path.read_bytes() for library in selected.values() for path in library.rglob('*') if path.is_file()}
    prepare.prepare(**selected)
    prepare.prepare(**selected, check=True)
    assert all(path.read_bytes() == content for path, content in before.items())


def test_unknown_source_does_not_partially_patch(upstream):
    prepare, libraries = upstream
    selected = dict(bridge_dir=libraries['Arduino_RouterBridge'], rpc_dir=libraries['Arduino_RPClite'])
    (selected['rpc_dir'] / 'src/client.h').write_text('unsupported source')
    before = {path: path.read_bytes() for library in selected.values() for path in library.rglob('*') if path.is_file()}
    with pytest.raises(ValueError):
        prepare.prepare(**selected)
    assert all(path.read_bytes() == content for path, content in before.items())
    assert not list(selected['bridge_dir'].rglob('*.original'))


@pytest.mark.skipif(not shutil.which('g++'), reason='g++ not installed')
def test_real_bridge_api_compile_and_timeouts(upstream, tmp_path):
    prepare, libraries = upstream
    command = compile_command(libraries)
    syntax = command + ['-x', 'c++', '-fsyntax-only', 'sketch/sketch.ino']
    stock = subprocess.run(syntax, cwd=ROOT, text=True, capture_output=True)
    assert stock.returncode != 0
    assert 'tryNotify' in stock.stderr
    assert 'invalidate' in stock.stderr
    prepare.prepare(bridge_dir=libraries['Arduino_RouterBridge'], rpc_dir=libraries['Arduino_RPClite'])
    compile_and_run(libraries, tmp_path)


def compile_command(libraries):
    """Use real dependency headers while substituting only Arduino/Zephyr I/O."""
    command = ['g++', '-std=c++17', '-DMOZI_REAL_BRIDGE_TEST', '-Itests/native', '-Isketch']
    for library in libraries.values():
        command.extend(['-isystem', str(library / 'src' if (library / 'src').is_dir() else library)])
    return command


def compile_and_run(libraries, tmp_path):
    command = compile_command(libraries)
    subprocess.run(command + ['-x', 'c++', '-fsyntax-only', 'sketch/sketch.ino'], cwd=ROOT, check=True)
    binary = tmp_path / 'bridge_api'
    subprocess.run(command + ['tests/native/bridge_api_test.cpp', '-o', str(binary)], cwd=ROOT, check=True)
    subprocess.run([str(binary)], check=True, timeout=10)


@pytest.mark.skipif(not shutil.which('g++'), reason='g++ not installed')
def test_mixed_patch_installation_is_repaired(upstream, tmp_path):
    """Reproduce the device error: prepared Bridge + stock RPCClient/RPCServer."""
    prepare, libraries = upstream
    bridge = libraries['Arduino_RouterBridge'] / 'src/bridge.h'
    bridge.write_text(prepare.patch_bridge_source(bridge.read_text()).replace(
        '#define UPDATE_THREAD_STACK_SIZE    500', '#define UPDATE_THREAD_STACK_SIZE    4096'))
    command = compile_command(libraries) + ['-x', 'c++', '-fsyntax-only', 'sketch/sketch.ino']
    mixed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert mixed.returncode != 0
    assert 'isBound' in mixed.stderr and 'notify_checked' in mixed.stderr
    with pytest.raises(ValueError, match='missing or outdated'):
        prepare.prepare(bridge_dir=bridge.parent.parent,
                        rpc_dir=libraries['Arduino_RPClite'], check=True)
    prepare.prepare(bridge_dir=bridge.parent.parent, rpc_dir=libraries['Arduino_RPClite'])
    prepare.prepare(bridge_dir=bridge.parent.parent, rpc_dir=libraries['Arduino_RPClite'], check=True)
    compile_and_run(libraries, tmp_path)


@pytest.mark.skipif(not shutil.which('g++'), reason='g++ not installed')
def test_earlier_extension_markers_do_not_block_compilation(upstream, tmp_path):
    """An equivalent prepared API must not require a product-specific macro."""
    prepare, libraries = upstream
    selected = dict(bridge_dir=libraries['Arduino_RouterBridge'], rpc_dir=libraries['Arduino_RPClite'])
    prepare.prepare(**selected)
    path = selected['bridge_dir'] / 'src/bridge.h'
    source = path.read_text().replace('MOZI_', 'LEGACY_')
    assert 'MOZI_BRIDGE_API_VERSION' not in source
    path.write_text(source)
    compile_and_run(libraries, tmp_path)
    # Simulate the original bounded-wait patch before named lock/poll constants.
    path = selected['bridge_dir'] / 'src/bridge.h'
    source = path.read_text()
    source = source.replace('#define LEGACY_BRIDGE_LOCK_TIMEOUT_MS 5\n', '')
    source = source.replace('#define LEGACY_BRIDGE_POLL_MS 1\n', '')
    path.write_text(source.replace('LEGACY_BRIDGE_LOCK_TIMEOUT_MS', '5').replace('LEGACY_BRIDGE_POLL_MS', '1'))
    decoder = selected['rpc_dir'] / 'src/decoder.h'
    decoder.write_text(decoder.read_text().replace('MOZI_', 'LEGACY_').replace(
        '"mozi_msgpack_frame.h"', '"legacy_msgpack_frame.h"'))
    prepare.prepare(**selected)
    prepare.prepare(**selected, check=True)
    compile_and_run(libraries, tmp_path)
