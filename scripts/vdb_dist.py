"""Release asset contract for the native OpenVDB and take I/O helpers."""
import hashlib
import json
import os
from pathlib import PurePosixPath
import re
import shutil
import subprocess
import tarfile

PERMITTED_LICENCES = {
    'Apache-2.0', 'Apache-2.0 WITH LLVM-exception', 'BSD-2-Clause', 'BSD-3-Clause',
    'BSL-1.0', 'MIT', 'Zlib', 'LGPL-2.1-or-later', 'LicenseRef-vork-Preview', 'MIT OR Apache-2.0',
    'Apple system terms', 'Microsoft terms',
}


def check_dependency_notices(components, discovered, prefix):
    declared = set()
    for component in components:
        if not isinstance(component, dict):
            raise ValueError('expected a dependency component object')
        notices = component.get('notices')
        if not isinstance(notices, list) or any(not isinstance(notice, str) for notice in notices):
            raise ValueError(f"{component.get('name', '<unnamed>')}: notices must be an array of strings")
        for notice in notices:
            if (notice in ('', '.', '..') or PurePosixPath(notice).name != notice
                    or '\\' in notice or ':' in notice):
                raise ValueError(f"{component['name']}: invalid notice filename {notice!r}")
            declared.add(prefix + notice)
    if not declared:
        raise ValueError('no attribution notices declared')
    differences = [f'missing {path}' for path in sorted(declared - discovered)]
    differences.extend(f'unexpected {path}' for path in sorted(discovered - declared))
    if differences:
        raise ValueError('packaged notices differ from the manifest: ' + ', '.join(differences))


def native_asset(kind, version, platform):
    return f'vork-{kind}-{version}-{platform}.tar.gz'


def vdb_asset(version, platform):
    return native_asset('vdb', version, platform)


def check_take_io_asset(path, version, platform):
    return check_native_asset(path, version, platform, 'take-io', {'alembic'})


def check_vdb_asset(path, version, platform):
    return check_native_asset(path, version, platform, 'vdb', set())


def check_native_asset(path, version, platform, kind, additional_components):
    """Require the platform's executable, audited dependency manifest and every declared notice."""
    suffix = '.exe' if platform == 'windows-x64' else ''
    filename = f'vork-{kind}{suffix}'
    try:
        with tarfile.open(path, 'r:gz') as archive:
            members = archive.getmembers()
            names = {member.name for member in members}
            if len(names) != len(members) or any(not member.isfile() for member in members):
                raise ValueError('expected distinct regular files')
            with archive.extractfile('dependencies.json') as manifest_file:
                manifest = json.load(manifest_file)
            if (manifest['platform'], manifest['version'], manifest['executable']) != (platform, version, filename):
                raise ValueError('manifest platform, release version or executable mismatch')
            with archive.extractfile(filename) as binary:
                if hashlib.file_digest(binary, 'sha256').hexdigest() != manifest['executable_sha256']:
                    raise ValueError('executable checksum mismatch')
            components = manifest['components']
            check_dependency_notices(components, names - {filename, 'dependencies.json'}, 'licenses/')
            if 'licenses/OpenVDB-NOTICE.txt' not in names:
                raise ValueError('missing OpenVDB attribution notice')
            required = {'openvdb', 'boost', 'tbb', 'imath', 'blosc', 'zlib', 'LZ4', 'Zstandard'}
            required.update(additional_components)
            if not required <= {
                component['name'] for component in components if component['notices']
            }:
                raise ValueError('incomplete dependency inventory')
            unexpected = {component['license'] for component in components} - PERMITTED_LICENCES
            if unexpected:
                raise ValueError(f'unreviewed converter licences: {", ".join(sorted(unexpected))}')
            if not manifest['native_imports']:
                raise ValueError('missing native import inventory')
    except (KeyError, TypeError, ValueError, OSError, tarfile.TarError) as error:
        raise ValueError(f'{path.name}: {error}') from error


def stage_take_io(asset, version, platform, runtime):
    """Place the executable next to vork and its attribution in take-io/."""
    from package_native import native_executables

    check_take_io_asset(asset, version, platform)
    name = 'vork-take-io.exe' if platform == 'windows-x64' else 'vork-take-io'
    notices = runtime / native_executables(platform)[name]
    with tarfile.open(asset, 'r:gz') as archive:
        for member in archive:
            destination = runtime / member.name if member.name == name else notices / member.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, destination.open('xb') as output:
                shutil.copyfileobj(source, output)
            destination.chmod(0o755 if member.name == name else 0o644)


def check_installed_converter(binary, version, *, cwd, env, allow_legacy_layout=False):
    executable = 'vork-vdb.exe' if os.name == 'nt' else 'vork-vdb'
    vdb = binary.resolve().with_name('vdb')
    receipt = vdb / f'{version}.setup-state'
    try:
        selection = json.loads(receipt.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        if not (allow_legacy_layout and isinstance(error, FileNotFoundError) and not receipt.is_symlink()):
            raise ValueError(f'OpenVDB converter setup receipt: {receipt}: {error}') from error
        legacy_error = vdb / f'{version}.setup-error'
        try:
            cause = legacy_error.read_text(encoding='utf-8')
        except FileNotFoundError:
            pass
        except (OSError, UnicodeError) as error:
            raise ValueError(f'OpenVDB converter setup receipt: {legacy_error}: {error}') from error
        else:
            # Older binaries could store secrets anywhere in a remote URL.
            # Leave the colon in diagnostics such as "download URL: HTTP 403".
            cause = re.sub(r'\bhttps?://\S+?(?=:\s|\s|$)', '[redacted URL]', cause, flags=re.IGNORECASE)
            raise ValueError(f'OpenVDB converter setup failed: {cause}')
        helper = vdb / version / executable
    else:
        if not isinstance(selection, dict) or len(selection) != 1:
            raise ValueError(f'invalid OpenVDB setup receipt: {receipt}')
        if isinstance(cause := selection.get('failed'), str):
            raise ValueError(f'OpenVDB converter setup failed: {cause}')
        key = selection.get('ready')
        if not isinstance(key, str) or len(key) != 64 or any(char not in '0123456789abcdefABCDEF' for char in key):
            raise ValueError(f'invalid OpenVDB source key in {receipt}')
        helper = vdb / version / key / executable
    if not helper.is_file():
        raise ValueError(f'setup did not install the OpenVDB converter beside vork: {helper}')
    try:
        result = subprocess.run([str(helper), '--version'], cwd=cwd, env=env, capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f'OpenVDB converter: {helper}: {error}') from error
    if result.returncode or result.stdout not in (b'vork-vdb 1\n', b'vork-vdb 1\r\n'):
        raise ValueError(f'OpenVDB converter: {helper} failed the version handshake (exit {result.returncode}, '
                         f'stdout {result.stdout!r}, stderr {result.stderr!r})')
