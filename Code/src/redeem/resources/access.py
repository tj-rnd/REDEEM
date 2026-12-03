"""Explicit, GUI-free read-only access checks; never submit processing or mark Ready."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from threading import Event
import time
import uuid

from .resolution import ConfiguredResource, configured_resources
from .storage import default_profile_path
from .validation import _excluded_roots, _outside_shared, _service_url, OPERATIONS


_STATUSES = {'passed', 'failed', 'unknown', 'unsupported', 'skipped', 'canceled', 'timeout'}
_LABELS = {
    'config': 'Saved enabled configuration and adapter construction',
    'endpoint': 'Target responded to an authenticated read-only request',
    'authentication': 'Configured account/session access',
    'host_trust': 'SSH strict host-key checking',
    'session_service': 'Tyger session matches the configured service',
    'runtime_identity': 'Configured executable responds',
    'python_imports': 'Required Python imports',
    'bart_commands': 'BART operation command help responds',
    'source_identity': 'Pinned Git HEAD and clean working tree',
    'model_identity': 'Model file SHA-256 matches',
    'device': 'Configured CPU or GPU index visible (no allocation tested)',
    'workspace_permissions': 'Workspace ancestor permission inspection (no write tested)',
    'transfer_tool': 'Local SCP client installed (no transfer tested)',
    'worker_model': 'Tyger worker image/model requires separate execution evidence',
    'execution_smoke': 'Synthetic execution has not been run',
}
_REASONS = {'OBSERVED', 'NOT_OBSERVED', 'NOT_RUN', 'COMMAND_FAILED', 'CLIENT_MISSING',
            'TIMEOUT', 'CANCELED', 'SERVICE_MISMATCH', 'SESSION_CHANGED', 'INVALID_RESPONSE',
            'CONFIG_INVALID', 'PROBE_ERROR', 'WORKER_REQUIRED'}


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _utc():
    return datetime.now(timezone.utc)


def _stamp(value):
    return value.isoformat(timespec='microseconds').replace('+00:00', 'Z')


def _time(value):
    if not isinstance(value, str):
        raise ValueError('UTC timestamp required')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError('UTC timestamp required')
    return parsed


def _context():
    return _hash([platform.node(), getpass.getuser(), sys.executable, sys.version])


def _probe_identity():
    return _hash([Path(__file__).read_text(encoding='utf-8'),
                  Path(__file__).with_name('access_worker.py').read_text(encoding='utf-8')])


_LOADED_PROBE_IDENTITY = _probe_identity()
_WORKER_SOURCE = Path(__file__).with_name('access_worker.py').read_text(encoding='utf-8')


def connection_fingerprint(choice: ConfiguredResource) -> str:
    """Target/account identity shared across tools; excludes models/GPU settings.

    Agent/key changes outside the profiles cannot be detected until a new probe.
    Different Tyger executable paths may have different sessions and stay separate.
    """
    kind = choice.binding['runtime']['kind']
    transport = 'ssh' if kind.startswith('ssh_') else 'tyger' if kind == 'tyger' else 'local'
    endpoint = choice.resource.get('endpoint') if transport != 'local' else None
    if transport == 'tyger':
        endpoint = _service_url(endpoint, 'endpoint')
    elif transport == 'ssh':
        endpoint = endpoint.lower()
    auth = {name: choice.auth.get(name) for name in
            ('provider', 'username', 'identity_file', 'server_url')}
    if transport == 'tyger':
        auth['server_url'] = _service_url(auth['server_url'], 'auth.server_url')
    return _hash([transport, endpoint, auth,
                  choice.binding['runtime']['executable'] if transport == 'tyger' else None])


def connection_choices(records) -> tuple[ConfiguredResource, ...]:
    """One enabled saved representative per target/account; no commands or writes."""
    records = tuple(records)
    unique = {}
    for operation in sorted({op for ops in OPERATIONS.values() for op in ops}):
        for choice in configured_resources(records, operation):
            unique.setdefault(connection_fingerprint(choice), choice)
    return tuple(unique.values())


@dataclass(frozen=True)
class AccessCheck:
    id: str
    status: str
    reason: str

    @property
    def summary(self):
        return _LABELS[self.id]


@dataclass(frozen=True)
class AccessReport:
    """Safe evidence only: no commands, paths, raw output, hosts or credentials."""
    schema_version: int
    report_id: str
    resource_id: str
    binding_id: str
    auth_id: str
    operation: str
    revisions: tuple[int, int, int]
    configuration_sha256: str
    context_sha256: str
    probe_sha256: str
    started_at: str
    completed_at: str
    expires_at: str
    checks: tuple[AccessCheck, ...]
    level: str = 'capability'
    connection_sha256: str = ''

    @property
    def accessible(self):
        evidence = {check.id: check.status for check in self.checks}
        return all(evidence.get(key) == 'passed' for key in ('endpoint', 'authentication'))

    def state(self, choice: ConfiguredResource, *, now=None):
        """Access is distinct from prerequisite success and processing readiness."""
        same = (self.connection_sha256 == connection_fingerprint(choice) if self.level == 'connection' else
                self.configuration_sha256 == choice.provenance()['configuration_sha256'] and self.operation == choice.operation)
        if (not same or self.context_sha256 != _context()
                or self.probe_sha256 != _probe_identity()
                or not _time(self.started_at) <= (now or _utc()) < _time(self.expires_at)):
            return 'Stale'
        states = {check.status for check in self.checks}
        if 'canceled' in states:
            return 'Canceled'
        if 'timeout' in states:
            return 'Timed out'
        if 'failed' in states:
            return 'Accessible; checks failed' if self.accessible else 'Access failed'
        if self.accessible:
            if self.level == 'connection':
                return 'Connected; runtime unverified'
            if 'unknown' in states or 'unsupported' in states:
                return 'Accessible; checks incomplete'
            return 'Accessible; execution untested'
        return 'Unverified'

    def connection_current(self, choice: ConfiguredResource, *, now=None) -> bool:
        """Matching five-minute connection evidence; canceled checks never suppress retry."""
        return (self.connection_sha256 == connection_fingerprint(choice)
                and self.context_sha256 == _context() and self.probe_sha256 == _probe_identity()
                and _time(self.started_at) <= (now or _utc()) < _time(self.expires_at)
                and not any(check.status == 'canceled' for check in self.checks))

    def connection_state(self, choice: ConfiguredResource, *, now=None) -> str:
        """Only connection observations; model/device failures cannot change this state."""
        if (self.connection_sha256 != connection_fingerprint(choice) or self.context_sha256 != _context()
                or self.probe_sha256 != _probe_identity()
                or not _time(self.started_at) <= (now or _utc()) < _time(self.expires_at)):
            return 'Stale'
        ids = {'config', 'endpoint', 'authentication', 'host_trust', 'session_service'}
        if choice.binding['runtime']['kind'] == 'tyger':
            ids.add('runtime_identity')
        states = {check.status for check in self.checks if check.id in ids}
        if 'canceled' in states:
            return 'Canceled'
        if 'timeout' in states:
            return 'Timed out'
        if 'failed' in states:
            return 'Access failed'
        return 'Connected; runtime unverified' if self.accessible else 'Unverified'


@dataclass(frozen=True)
class ProbeOutput:
    status: str
    output: str = ''


def run_probe(command, *, timeout, cancel):
    """Bounded hidden process, no shell or stdin; discard stderr and raw diagnostics.

    Output is spooled outside OneDrive and returned only under 64 KiB. Cancellation
    terminates the local client; a remote read-only inspection may finish later.
    """
    if cancel.is_set():
        return ProbeOutput('canceled')
    deadline = time.monotonic() + timeout
    try:
        with tempfile.TemporaryFile() as output:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            try:
                while process.poll() is None:
                    if os.fstat(output.fileno()).st_size > 65536:
                        process.kill()
                        process.wait(timeout=5)
                        return ProbeOutput('failed')
                    if cancel.is_set() or time.monotonic() >= deadline:
                        process.kill()
                        process.wait(timeout=5)
                        return ProbeOutput('canceled' if cancel.is_set() else 'timeout')
                    cancel.wait(.05)
                if cancel.is_set():
                    return ProbeOutput('canceled')
                if process.returncode:
                    return ProbeOutput('failed')
                output.seek(0)
                raw = output.read(65537)
                if len(raw) > 65536:
                    return ProbeOutput('failed')
                return ProbeOutput('passed', raw.decode('utf-8', 'replace'))
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
    except OSError:
        return ProbeOutput('failed')


def _ssh_options(choice):
    args = ['-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-o', 'UpdateHostKeys=no', '-o', 'ConnectTimeout=10',
            '-o', 'ClearAllForwardings=yes', '-o', 'PermitLocalCommand=no',
            '-o', 'ControlMaster=no', '-o', 'ControlPath=none', '-T']
    if choice.auth['provider'] == 'ssh_key_reference':
        args += ['-o', 'IdentitiesOnly=yes', '-i', choice.auth['identity_file']]
    return args


def check_access(choice: ConfiguredResource, *, cancel=None, timeout_seconds=30,
                 runner=run_probe, level='capability') -> AccessReport:
    """Explicit access/capability inspection of one detached saved selection.

    Never login, upload, create workspaces, invoke inference, allocate GPUs or run
    solvers. A five-minute report cannot make a processing operation available.
    Inject runner(command, timeout=..., cancel=...) for isolated offline tests.
    """
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 60):
        raise ValueError('Check timeout must be finite and in (0,60] seconds')
    if level not in ('connection', 'capability'):
        raise ValueError('Supported check levels are connection and capability')
    choice = deepcopy(choice)
    cancel = cancel or Event()
    started = _utc()
    checks = []
    def add(identity, status, reason=None):
        checks.append(AccessCheck(identity, status, reason or ('OBSERVED' if status == 'passed' else
                      'CANCELED' if status == 'canceled' else 'TIMEOUT' if status == 'timeout' else 'NOT_OBSERVED')))
    def run(command, budget=timeout_seconds):
        if cancel.is_set():
            return ProbeOutput('canceled')
        try:
            result = runner(command, timeout=budget, cancel=cancel)
            if (not isinstance(result, ProbeOutput) or not isinstance(result.output, str)
                    or result.status not in {'passed', 'failed', 'canceled', 'timeout'}):
                return ProbeOutput('failed')
            return result
        except subprocess.TimeoutExpired:
            return ProbeOutput('timeout')
        except Exception:
            return ProbeOutput('failed')
    try:
        matches = configured_resources([choice.resource, choice.auth, choice.binding], choice.operation)
        if len(matches) != 1:
            raise ValueError()
        choice.runtime()  # construct only; no processing
        add('config', 'passed')
    except Exception:
        add('config', 'failed', 'CONFIG_INVALID')
    else:
        rt = choice.binding['runtime']
        kind = rt['kind']
        if kind.startswith('ssh_'):
            target = choice.auth['username'] + '@' + choice.resource['endpoint']
            base = ['ssh', *_ssh_options(choice), target]
            access = run([*base, 'id -un'])
            if access.status == 'passed' and access.output.strip() != choice.auth['username']:
                access = ProbeOutput('failed')
            for name in ('host_trust', 'endpoint', 'authentication'):
                if access.status == 'failed' and name != 'endpoint':
                    add(name, 'unknown', 'COMMAND_FAILED')
                else:
                    add(name, access.status)
            if level == 'capability':
                add('transfer_tool', 'passed' if shutil.which('scp') else 'failed',
                    'OBSERVED' if shutil.which('scp') else 'CLIENT_MISSING')
            if access.status == 'passed' and level == 'capability':
                spec = {k: v for k, v in rt.items() if k in {
                    'kind', 'executable', 'remote_root', 'gpu_device', 'source', 'source_commit',
                    'model', 'model_sha256'}}
                result = run([*base, shlex.join(['python3', '-B', '-c', _WORKER_SOURCE, json.dumps(spec)])], 60)
                names = ['runtime_identity', 'python_imports', 'device', 'workspace_permissions']
                names += ['bart_commands'] if kind == 'ssh_bart' else ['source_identity', 'model_identity']
                try:
                    observed = json.loads(result.output) if result.status == 'passed' else {}
                    valid = type(observed) is dict and set(observed) == set(names) and all(type(v) is bool for v in observed.values())
                except (ValueError, TypeError):
                    valid = False
                    observed = {}
                for name in names:
                    add(name, ('passed' if observed[name] else 'failed') if valid else
                        result.status if result.status in ('timeout', 'canceled') else 'unknown',
                        None if valid or result.status in ('timeout', 'canceled') else
                        'INVALID_RESPONSE' if result.status == 'passed' else 'PROBE_ERROR')
        elif kind == 'tyger':
            executable = rt['executable']
            version = run([executable, '--version'])
            add('runtime_identity', version.status)
            if version.status == 'passed':
                def session():
                    value = run([executable, 'login', 'status'])
                    match = re.search(r'logged in to (\S+)', value.output)
                    try:
                        same = match is not None and _service_url(match.group(1), 'session') == _service_url(choice.resource['endpoint'], 'endpoint')
                    except ValueError:
                        same = False
                    return value, same
                before, matched = session()
                add('session_service', before.status if before.status != 'passed' else 'passed' if matched else 'failed',
                    'OBSERVED' if matched else 'SERVICE_MISMATCH' if before.status == 'passed' else None)
                if matched:
                    # Verified in installed v0.14.6 help and Microsoft's CLI guide.
                    # The tiny filtered list is discarded; no run/buffer is created.
                    live = run([executable, 'run', 'list', '--limit', '1', '--tag',
                                'purpose=redeem-access-check'])
                    after, still_matched = session()
                    status = live.status if still_matched else after.status if after.status != 'passed' else 'failed'
                    for name in ('endpoint', 'authentication'):
                        add(name, status, None if still_matched else 'SESSION_CHANGED')
            if level == 'capability':
                add('worker_model', 'unknown', 'WORKER_REQUIRED')
                add('device', 'unknown', 'WORKER_REQUIRED')
        elif level == 'connection':
            # Local process exists; no CLI/import/WSL/runtime capability claim.
            add('endpoint', 'passed')
            add('authentication', 'passed')
        elif kind == 'local_bart':
            base = [rt['executable'], 'version']
            if rt['wsl_distribution']:
                base = ['wsl.exe', '--distribution', rt['wsl_distribution'], '--cd', '/', '--exec', *base]
            result = run(base)
            for name in ('endpoint', 'authentication', 'runtime_identity'):
                add(name, result.status)
            command = 'poisson' if choice.operation == 'bart_poisson' else 'pics'
            help_result = run([*base[:-1], command, '-h']) if result.status == 'passed' else result
            add('bart_commands', help_result.status)
        else:
            modules = ['numpy', 'redeem'] + (['scipy'] if choice.operation == 'pocs' else ['bm4d'] if choice.operation == 'bm4d' else [])
            script = '; '.join('import ' + name for name in modules) + '; print("REDEEM_IMPORTS_OK")'
            result = run([sys.executable, '-B', '-c', script])
            status = result.status if result.status != 'passed' else 'passed' if result.output.strip() == 'REDEEM_IMPORTS_OK' else 'unknown'
            for name in ('endpoint', 'authentication', 'python_imports', 'runtime_identity'):
                add(name, status)
    add('execution_smoke', 'skipped', 'NOT_RUN')
    completed = max(_utc(), started)
    return AccessReport(2, uuid.uuid4().hex, choice.resource['id'], choice.binding['id'],
        choice.auth['id'], choice.operation, tuple(r['revision'] for r in (choice.resource, choice.binding, choice.auth)),
        choice.provenance()['configuration_sha256'], _context(), _LOADED_PROBE_IDENTITY, _stamp(started),
        _stamp(completed), _stamp(completed + timedelta(minutes=5)), tuple(checks),
        level, connection_fingerprint(choice))


def check_connectivity(choice: ConfiguredResource, **kwargs) -> AccessReport:
    """Only account/endpoint connectivity; no remote Python, hash, GPU or tool probes."""
    return check_access(choice, level='connection', **kwargs)


def _decode_report(raw):
    """Closed format: reject arbitrary summaries/diagnostics even on local read."""
    value = json.loads(raw)
    if type(value) is dict and value.get('schema_version') == 1:
        # Original closed v1 reports stay readable, but cannot supply connection reuse.
        if set(value) != set(AccessReport.__dataclass_fields__) - {'level', 'connection_sha256'}:
            raise ValueError('Invalid legacy access report fields')
        value.update(level='capability', connection_sha256='')
    if type(value) is not dict or set(value) != set(AccessReport.__dataclass_fields__):
        raise ValueError('Invalid access report fields')
    if type(value['schema_version']) is not int or value['schema_version'] not in (1, 2):
        raise ValueError('Unsupported access report version')
    if value['level'] not in ('connection', 'capability'):
        raise ValueError('Invalid access report level')
    if value['schema_version'] == 2 and (not isinstance(value['connection_sha256'], str)
            or not re.fullmatch('[a-f0-9]{64}', value['connection_sha256'])):
        raise ValueError('Invalid connection fingerprint')
    for name in ('resource_id', 'binding_id', 'auth_id'):
        if not isinstance(value[name], str) or not re.fullmatch(r'[a-z][a-z0-9_.-]{0,63}', value[name]):
            raise ValueError('Invalid report identity')
    for name in ('configuration_sha256', 'context_sha256', 'probe_sha256', 'report_id'):
        length = 32 if name == 'report_id' else 64
        if not isinstance(value[name], str) or not re.fullmatch('[a-f0-9]{' + str(length) + '}', value[name]):
            raise ValueError('Invalid report fingerprint')
    if value['operation'] not in set.union(*(set(ops) for ops in OPERATIONS.values())):
        raise ValueError('Invalid report operation')
    if not isinstance(value['revisions'], list) or len(value['revisions']) != 3 or any(type(v) is not int or v < 1 for v in value['revisions']):
        raise ValueError('Invalid revisions')
    start, end, expires = (_time(value[name]) for name in ('started_at', 'completed_at', 'expires_at'))
    if not start <= end < expires or expires - end > timedelta(minutes=5):
        raise ValueError('Invalid report timestamps')
    if not isinstance(value['checks'], list) or not 1 <= len(value['checks']) <= len(_LABELS):
        raise ValueError('Invalid report checks')
    seen = set()
    for check in value['checks']:
        if type(check) is not dict or set(check) != {'id', 'status', 'reason'}:
            raise ValueError('Invalid check fields')
        if check['id'] not in _LABELS or check['id'] in seen or check['status'] not in _STATUSES or check['reason'] not in _REASONS:
            raise ValueError('Invalid check value')
        seen.add(check['id'])
    value['revisions'] = tuple(value['revisions'])
    value['checks'] = tuple(AccessCheck(**check) for check in value['checks'])
    return AccessReport(**value)


class AccessReportStore:
    """Separate append-only local evidence; creating/reading store runs no probes.

    Reports are diagnostic records, not a trusted security or readiness authority.
    Concurrent completions use unique names; latest completion wins on inspection.
    """
    def __init__(self, path=None, *, forbidden_roots=()):
        self.path = _outside_shared(Path(path) if path else default_profile_path().parent / 'access-reports',
                                    _excluded_roots(forbidden_roots), 'access_reports.path')

    def save(self, report: AccessReport):
        raw = json.dumps(asdict(report), indent=2, allow_nan=False)
        checked = _decode_report(raw)
        self.path.mkdir(parents=True, exist_ok=True)
        target = self.path / (checked.report_id + '.json')
        temporary = self.path / (checked.report_id + '.tmp')
        try:
            with temporary.open('x', encoding='utf-8') as stream:
                stream.write(raw + '\n')
            os.link(temporary, target)  # atomic publication; never replace history
        finally:
            temporary.unlink(missing_ok=True)

    def _reports(self):
        reports = []
        for path in self.path.glob('*.json'):
            try:
                if not re.fullmatch(r'[a-f0-9]{32}\.json', path.name) or path.is_symlink():
                    continue
                with path.open('rb') as stream:
                    raw = stream.read(65537)
                if len(raw) > 65536:
                    continue
                report = _decode_report(raw)
                if path.stem != report.report_id:
                    continue
                if report.context_sha256 == _context():
                    reports.append(report)
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return reports

    def latest(self, binding_id, operation):
        """Manual capability history is never overwritten by connection-only checks."""
        return max((r for r in self._reports() if r.level == 'capability'
                    and r.binding_id == binding_id and r.operation == operation),
                   key=lambda r: r.completed_at, default=None)

    def latest_connection(self, choice):
        """Latest same-target connection observation, including a manual check's login."""
        fingerprint = connection_fingerprint(choice)
        return max((r for r in self._reports() if r.connection_sha256 == fingerprint),
                   key=lambda r: r.completed_at, default=None)
