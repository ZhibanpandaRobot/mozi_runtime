"""Prepare pinned UNO Q libraries for bounded binary Bridge traffic.

Select the exact libraries printed by arduino-cli compile --verbose. The first
version of every modified header is saved next to it with an .original suffix.
"""

import argparse
import re
from pathlib import Path

from bridge_patch import (
    patch_bridge_source, patch_client_source, patch_decoder_source,
    patch_server_source, replace_once,
)


# These versions must match sketch/sketch.yaml; unknown layouts fail closed.
RPC_NAME, RPC_VERSION = 'Arduino_RPClite', '0.3.1'
RPC_SUPPORTED_VERSIONS = ('0.3.0', RPC_VERSION)
BRIDGE_NAME, BRIDGE_VERSION = 'Arduino_RouterBridge', '0.4.3'
DECODER_BUFFER_BYTES = 4096
RPC_BUFFER_DIVISOR = 4  # RPClite derives the per-RPC budget from its decoder.
BRIDGE_STACK_BYTES = 4096
PATCHES = Path(__file__).resolve().parent / 'patches'


def write_with_backup(path, updated):
    """Retain the first pre-patch version; rerunning must not overwrite it."""
    original = path.read_text()
    if original == updated:
        return
    backup = path.with_suffix(path.suffix + '.original')
    if not backup.exists():
        backup.write_text(original)
    path.write_text(updated)


def library_source(directory, name, version):
    """Validate library.properties instead of inferring versions from folder names."""
    directory = directory.expanduser().resolve()
    properties = {}
    for line in (directory / 'library.properties').read_text().splitlines():
        key, separator, value = line.partition('=')
        if separator:
            properties[key.strip()] = value.strip()
    versions = (version,) if isinstance(version, str) else version
    if properties.get('name') != name or properties.get('version') not in versions:
        raise ValueError(f'{directory}: expected {name} {version}, got '
                         f'{properties.get("name")} {properties.get("version")}')
    return directory / 'src'


def resolve_library(root, name, version):
    """Support CLI profile caches and user libraries; refuse ambiguous selection."""
    candidates = set()
    versions = (version,) if isinstance(version, str) else version
    patterns = [f'{name}/library.properties']
    patterns.extend(f'{name}_{item}_*/{name}/library.properties' for item in versions)
    for pattern in patterns:
        candidates.update(path.parent.resolve() for path in root.glob(pattern))
    if len(candidates) != 1:
        raise ValueError(f'{root}: expected one {name} {version}, found {len(candidates)}. '
                         'Use --bridge-dir and --rpc-dir from the verbose compiler output.')
    return library_source(candidates.pop(), name, version)


def libraries_from_build_log(path):
    """Select the paired libraries actually reported by verbose Arduino CLI.

    Accept verbose selection lines and the final Used library table, never
    include-stack error paths: those do not prove which RPClite was selected.
    Reject missing or conflicting paths instead of guessing a cache directory.
    """
    text = path.read_text()
    selected = []
    for name in (BRIDGE_NAME, RPC_NAME):
        verbose = rf'^Using library {name} at version \S+ in folder:\s*(.+?)\s*$'
        table = rf'^{name}\s+\S+\s+(.+?)\s*$'
        matches = re.findall(verbose, text, flags=re.MULTILINE)
        matches += re.findall(table, text, flags=re.MULTILINE)
        directories = {Path(item).expanduser().resolve() for item in matches}
        if len(directories) != 1:
            raise ValueError(f'{path}: expected one selected {name} path, found '
                             f'{len(directories)}. Use --bridge-dir and --rpc-dir.')
        selected.append(directories.pop())
    return tuple(selected)


def planned_updates(bridge_dir, rpc_dir):
    """Validate every edit in memory before modifying either installed library."""
    rpc = rpc_dir / 'Arduino_RPClite.h'
    bridge = bridge_dir / 'bridge.h'
    decoder = rpc_dir / 'decoder.h'
    updates = {}
    # Literal old definitions are exact upstream match anchors, not tuning values.
    updates[rpc] = replace_once(
        rpc.read_text(), '#define DECODER_BUFFER_SIZE     1024',
        f'#define DECODER_BUFFER_SIZE     {DECODER_BUFFER_BYTES}',
    )
    updates[bridge] = patch_bridge_source(replace_once(
        bridge.read_text(), '#define UPDATE_THREAD_STACK_SIZE    500',
        f'#define UPDATE_THREAD_STACK_SIZE    {BRIDGE_STACK_BYTES}',
    ))

    # Frame complete objects before Unpacker sees them; partial prefixes are unsafe.
    source = decoder.read_text()
    # Earlier bounded-framing patches use the same implementation with a
    # different helper filename. Replace the include, not a second decoder.
    source = re.sub(r'^#include "[a-zA-Z0-9_]+_msgpack_frame\.h"\n', '', source,
                    flags=re.MULTILINE)
    start = source.index('    void parse_packet(){')
    end = source.index('    bool packet_incoming()', start)
    source = source[:start] + (PATCHES / 'parse_packet.txt').read_text() + source[end:]
    source = replace_once(source, '#include "transport.h"',
                          '#include "transport.h"\n#include "mozi_msgpack_frame.h"')
    updates[decoder] = patch_decoder_source(source)
    updates[decoder.parent / 'mozi_msgpack_frame.h'] = (PATCHES / 'mozi_msgpack_frame.h').read_text()
    updates[rpc_dir / 'client.h'] = patch_client_source((rpc_dir / 'client.h').read_text())
    updates[rpc_dir / 'server.h'] = patch_server_source((rpc_dir / 'server.h').read_text())
    return updates


def prepare(root=None, *, bridge_dir=None, rpc_dir=None, check=False):
    """Prepare or read-only verify exact selected libraries; never flash hardware."""
    if (bridge_dir is None) != (rpc_dir is None):
        raise ValueError('--bridge-dir and --rpc-dir must be supplied together')
    if bridge_dir is None:
        root = root or Path.home() / '.arduino15/internal'
        bridge = resolve_library(root, BRIDGE_NAME, BRIDGE_VERSION)
        rpc = resolve_library(root, RPC_NAME, RPC_SUPPORTED_VERSIONS)
    else:
        bridge = library_source(bridge_dir, BRIDGE_NAME, BRIDGE_VERSION)
        rpc = library_source(rpc_dir, RPC_NAME, RPC_SUPPORTED_VERSIONS)
    updates = planned_updates(bridge, rpc)
    pending = [path for path, source in updates.items()
               if not path.exists() or path.read_text() != source]
    print(f'RouterBridge {BRIDGE_VERSION}: {bridge.parent}')
    print(f'RPClite (supported: {", ".join(RPC_SUPPORTED_VERSIONS)}): {rpc.parent}')
    if check and pending:
        raise ValueError('Bridge preparation missing or outdated: ' + ', '.join(map(str, pending)))
    for path in pending:
        if path.exists():
            write_with_backup(path, updates[path])
        else:
            path.write_text(updates[path])
    print(f'Decoder {DECODER_BUFFER_BYTES} bytes; RPC {DECODER_BUFFER_BYTES // RPC_BUFFER_DIVISOR} bytes; '
          f'Bridge stack {BRIDGE_STACK_BYTES} bytes')
    print('Verified mozi Bridge extensions' if check else 'Installed bounded framing, RPC waits and reconnect recovery')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--libraries-root', type=Path, help='CLI profile cache or user libraries directory')
    parser.add_argument('--bridge-dir', type=Path, help='Selected RouterBridge directory containing library.properties')
    parser.add_argument('--rpc-dir', type=Path, help='Selected RPClite directory containing library.properties')
    parser.add_argument('--build-log', type=Path, help='Select both libraries from Arduino CLI verbose output')
    parser.add_argument('--check', action='store_true', help='Verify without changing any files')
    args = parser.parse_args()
    if sum((bool(args.libraries_root), bool(args.bridge_dir or args.rpc_dir), bool(args.build_log))) > 1:
        parser.error('Choose --build-log, --libraries-root OR the two explicit library directories')
    try:
        if args.build_log:
            args.bridge_dir, args.rpc_dir = libraries_from_build_log(args.build_log)
        prepare(args.libraries_root, bridge_dir=args.bridge_dir, rpc_dir=args.rpc_dir, check=args.check)
    except (OSError, ValueError) as error:
        parser.exit(1, f'Bridge preparation failed: {error}\n')
