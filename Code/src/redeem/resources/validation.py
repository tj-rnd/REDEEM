"""Closed v1 profile records and offline cross-record/storage-policy checks."""

from collections.abc import Iterable
from copy import deepcopy
import math
import os
from pathlib import Path, PurePosixPath
import re
from urllib.parse import urlsplit, urlunsplit


OPERATIONS = {
    'local_python': frozenset({'fft', 'pocs', 'bm4d'}),
    'local_bart': frozenset({'bart_cs', 'bart_poisson'}),
    'ssh_bart': frozenset({'bart_cs'}),
    'ssh_snraware': frozenset({'snraware_public'}),
    'tyger': frozenset({'snraware'}),
    'ssh': frozenset({'bart_cs', 'snraware_public'}),
}
RUNTIME_KINDS = tuple(kind for kind in OPERATIONS if kind != 'ssh')


def compatible_runtimes(backend: str) -> tuple[str, ...]:
    return ('ssh_bart', 'ssh_snraware') if backend == 'ssh' else (backend,)


_AUTH = {
    'local_python': {'none'}, 'local_bart': {'none'},
    'ssh_bart': {'ssh_agent', 'ssh_key_reference'},
    'ssh_snraware': {'ssh_agent', 'ssh_key_reference'}, 'tyger': {'tyger_cli_session'},
}
_COMMON = {'schema_version', 'record_type', 'id', 'revision'}
_ID = re.compile(r'[a-z][a-z0-9_.-]{0,63}')
_HOST = re.compile(r'[A-Za-z0-9][A-Za-z0-9.-]*')
_USERNAME = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]*')


class ProfileValidationError(ValueError):
    """Safe diagnostic with a stable code and field, never the rejected value."""

    def __init__(self, code: str, field: str):
        self.code = code
        self.field = field
        super().__init__(f'{code}: {field}')


def _fail(field: str, code: str = 'CONFIG_INVALID') -> None:
    raise ProfileValidationError(code, field)


def _fields(value: object, expected: set[str], field: str) -> None:
    if type(value) is not dict or set(value) != expected:
        _fail(field)


def _text(value: object, field: str) -> str:
    if type(value) is not str or not value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value):
        _fail(field)
    return value


def _match(value: object, pattern: re.Pattern, field: str) -> str:
    text = _text(value, field)
    if pattern.fullmatch(text) is None:
        _fail(field)
    return text


def _integer(value: object, field: str, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        _fail(field)


def _positive(value: object, field: str) -> None:
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and value > 0
    except OverflowError:
        valid = False
    if not valid:
        _fail(field)


def _boolean(value: object, field: str) -> None:
    if type(value) is not bool:
        _fail(field)


def _excluded_roots(extra: Iterable[Path]) -> tuple[Path, ...]:
    roots = [Path(__file__).resolve().parents[4]]
    roots.extend(Path(os.environ[name]) for name in
                 ('OneDrive', 'OneDriveCommercial', 'OneDriveConsumer') if os.environ.get(name))
    roots.extend(Path(root) for root in extra)
    return tuple(root.expanduser().resolve() for root in roots)


def _outside_shared(path: Path, excluded: Iterable[Path], field: str) -> Path:
    if not path.is_absolute():
        _fail(field)
    if path.drive.startswith('\\\\'):
        _fail(field, 'STORAGE_POLICY')
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):
        _fail(field)
    if any(resolved == root or root in resolved.parents for root in excluded):
        _fail(field, 'STORAGE_POLICY')
    return resolved


def _local_path(value: object, excluded: Iterable[Path], field: str) -> None:
    # Paths are explicit for this machine; no expansion of variables or '~'.
    _outside_shared(Path(_text(value, field)), excluded, field)


def _posix_path(value: object, field: str, *, allow_root: bool = False) -> None:
    text = _text(value, field)
    path = PurePosixPath(text)
    if not path.is_absolute() or '..' in path.parts or '\\' in text or (str(path) == '/' and not allow_root):
        _fail(field)


def _hostname(value: object, field: str) -> str:
    host = _match(value, _HOST, field)
    labels = host.rstrip('.').split('.')
    if len(host) > 253 or any(not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', label) for label in labels):
        _fail(field)
    return host


def _service_url(value: object, field: str) -> str:
    text = _text(value, field)
    try:
        parsed = urlsplit(text)
        port = parsed.port
        if (not text.startswith('https://') or not parsed.hostname or
                parsed.username is not None or parsed.password is not None or
                parsed.query or parsed.fragment or '?' in text or '#' in text or
                any(c.isspace() for c in text) or '\\' in text or '@' in text or
                not _HOST.fullmatch(parsed.hostname) or (port is not None and not 1 <= port <= 65535)):
            _fail(field)
        host = _hostname(parsed.hostname, field).lower()
        if port is not None and port != 443:
            host += f':{port}'
        return urlunsplit(('https', host, parsed.path.rstrip('/'), '', ''))
    except ValueError:
        _fail(field)


def _runtime(runtime: dict, excluded: Iterable[Path]) -> None:
    if type(runtime) is not dict or type(runtime.get('kind')) is not str:
        _fail('runtime')
    kind = runtime['kind']
    common = {'temporary_root', 'timeout_seconds', 'threads'}
    fields = {
        'local_python': {'kind'},
        'local_bart': {'kind', 'executable', 'wsl_distribution'} | common,
        'ssh_bart': {'kind', 'executable', 'remote_root', 'gpu_device'} | common,
        'ssh_snraware': {'kind','executable','source','source_commit','model','model_sha256','model_name',
                          'remote_root','gpu_device','timeout_seconds'},
        'tyger': {'kind', 'executable', 'image', 'model_sha256', 'model_path',
                  'runtime_python', 'node_pool', 'cpu', 'timeout_seconds', 'poll_seconds', 'run_root'},
    }
    if kind not in fields:
        _fail('runtime.kind')
    _fields(runtime, fields[kind], 'runtime.fields')
    if kind == 'local_python':
        return
    _text(runtime['executable'], 'runtime.executable')
    _positive(runtime['timeout_seconds'], 'runtime.timeout_seconds')
    if kind in ('local_bart', 'ssh_bart'):
        _integer(runtime['threads'], 'runtime.threads')
        _local_path(runtime['temporary_root'], excluded, 'runtime.temporary_root')
    if kind == 'local_bart' and runtime['wsl_distribution'] is not None:
        _text(runtime['wsl_distribution'], 'runtime.wsl_distribution')
    if kind == 'ssh_bart':
        _posix_path(runtime['remote_root'], 'runtime.remote_root')
        if runtime['gpu_device'] is not None:
            _integer(runtime['gpu_device'], 'runtime.gpu_device', 0)
    if kind == 'ssh_snraware':
        for name in ('executable','source','model','remote_root'):
            _posix_path(runtime[name], 'runtime.'+name)
        _match(runtime['source_commit'],re.compile(r'[a-f0-9]{40}'),'runtime.source_commit')
        _match(runtime['model_sha256'],re.compile(r'[a-f0-9]{64}'),'runtime.model_sha256')
        if runtime['model_name'] not in ('small','medium','large'):
            _fail('runtime.model_name')
        _integer(runtime['gpu_device'],'runtime.gpu_device',0)
    if kind == 'tyger':
        image = _text(runtime['image'], 'runtime.image')
        if '://' in image or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:/-]*(?:@sha256:[a-f0-9]{64})?', image):
            _fail('runtime.image')
        _match(runtime['model_sha256'], re.compile(r'[a-f0-9]{64}'), 'runtime.model_sha256')
        _posix_path(runtime['model_path'], 'runtime.model_path')
        _posix_path(runtime['runtime_python'], 'runtime.runtime_python')
        if runtime['node_pool'] is not None:
            _text(runtime['node_pool'], 'runtime.node_pool')
        _integer(runtime['cpu'], 'runtime.cpu')
        _integer(runtime['timeout_seconds'], 'runtime.timeout_seconds')
        _positive(runtime['poll_seconds'], 'runtime.poll_seconds')
        if runtime['poll_seconds'] > 60:
            _fail('runtime.poll_seconds')
        _local_path(runtime['run_root'], excluded, 'runtime.run_root')


def validate_profile(record: dict, *, forbidden_roots: Iterable[Path] = ()) -> dict:
    """Return a validated independent copy of a v1 resource, binding or auth.

    Checks structure and offline semantics only. Local paths must be absolute,
    outside REDEEM/OneDrive and additional forbidden_roots. Does not inspect key
    contents, import adapters, construct runtimes, connect or establish readiness.
    Validation-report records are outside this profile-storage increment.
    """
    excluded = _excluded_roots(forbidden_roots)
    if type(record) is not dict:
        _fail('record')
    if type(record.get('schema_version')) is not int or record['schema_version'] != 1:
        _fail('schema_version', 'UNSUPPORTED_VERSION')
    _match(record.get('id'), _ID, 'id')
    _integer(record.get('revision'), 'revision')
    kind = record.get('record_type')
    if kind == 'resource':
        _fields(record, _COMMON | {'name', 'enabled', 'backend', 'endpoint', 'declared_operations'}, 'resource.fields')
        _text(record['name'], 'name')
        _boolean(record['enabled'], 'enabled')
        backend = record['backend']
        if type(backend) is not str or backend not in OPERATIONS:
            _fail('backend')
        if backend.startswith('local_') and record['endpoint'] is not None:
            _fail('endpoint')
        if backend in ('ssh','ssh_bart','ssh_snraware'):
            _hostname(record['endpoint'], 'endpoint')
        if backend == 'tyger':
            _service_url(record['endpoint'], 'endpoint')
        operations = record['declared_operations']
        if (type(operations) is not list or any(type(op) is not str for op in operations) or
                len(set(operations)) != len(operations)):
            _fail('declared_operations')
        if not set(operations) <= OPERATIONS[backend]:
            _fail('declared_operations', 'UNSUPPORTED_OPERATION')
    elif kind == 'binding':
        _fields(record, _COMMON | {'resource_id', 'enabled', 'auth_id', 'runtime'}, 'binding.fields')
        _match(record['resource_id'], _ID, 'resource_id')
        _match(record['auth_id'], _ID, 'auth_id')
        _boolean(record['enabled'], 'enabled')
        _runtime(record['runtime'], excluded)
    elif kind == 'auth':
        provider = record.get('provider')
        fields = {'none': set(), 'ssh_agent': {'username'},
                  'ssh_key_reference': {'username', 'identity_file'},
                  'tyger_cli_session': {'server_url'}}
        if type(provider) is not str or provider not in fields:
            _fail('provider')
        optional = {'enabled'} if 'enabled' in record else set()
        _fields(record, _COMMON | {'provider'} | fields[provider] | optional, 'auth.fields')
        if 'enabled' in record:
            _boolean(record['enabled'], 'enabled')
        if provider.startswith('ssh_'):
            _match(record['username'], _USERNAME, 'username')
        if provider == 'ssh_key_reference':
            _local_path(record['identity_file'], excluded, 'identity_file')
        if provider == 'tyger_cli_session':
            _service_url(record['server_url'], 'server_url')
    else:
        _fail('record_type', 'UNSUPPORTED_RECORD')
    return deepcopy(record)


def validate_profiles(records: Iterable[dict], *, forbidden_roots: Iterable[Path] = ()) -> tuple[dict, ...]:
    """Copy and validate a complete selected catalogue, including local bindings.

    Duplicate (record_type, id), dangling references, backend/auth mismatch and
    Tyger service mismatch are errors even for disabled entries. Resources and
    authentication profiles may exist before any binding is configured.
    """
    if isinstance(records, (str, bytes, dict)):
        _fail('records')
    roots = tuple(forbidden_roots)
    result = tuple(validate_profile(record, forbidden_roots=roots) for record in records)
    indexed = {}
    for record in result:
        key = (record['record_type'], record['id'])
        if key in indexed:
            _fail('id', 'CONFIG_CONFLICT')
        indexed[key] = record
    for record in result:
        if record['record_type'] != 'binding':
            continue
        resource = indexed.get(('resource', record['resource_id']))
        auth = indexed.get(('auth', record['auth_id']))
        if resource is None or auth is None:
            _fail('binding.references', 'REFERENCE_MISSING')
        backend = resource['backend']
        runtime_kind = record['runtime']['kind']
        if runtime_kind not in compatible_runtimes(backend) or auth['provider'] not in _AUTH[runtime_kind]:
            _fail('binding.compatibility')
        if backend == 'tyger' and _service_url(resource['endpoint'], 'endpoint') != _service_url(auth['server_url'], 'server_url'):
            _fail('binding.service', 'SERVICE_MISMATCH')
    return result
