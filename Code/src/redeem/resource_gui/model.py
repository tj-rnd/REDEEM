"""Detached editor drafts, typed form conversion and explicit storage actions."""

from copy import deepcopy
from pathlib import Path

from ..resources import ProfileStore, ProfileValidationError, validate_profile, validate_profiles
from ..resources.validation import OPERATIONS, RUNTIME_KINDS


BACKENDS = tuple(OPERATIONS)
PROVIDERS = ('none', 'ssh_agent', 'ssh_key_reference', 'tyger_cli_session')


def key(record: dict) -> tuple[str, str]:
    return record['record_type'], record['id']


def template(kind: str, variant: str, local_root: Path) -> dict:
    """Create an uncommitted form template, never an installed-resource claim."""
    base = dict(schema_version=1, record_type=kind, id='', revision=1)
    if kind == 'resource':
        return dict(base, name='', enabled=True, backend=variant,
                    endpoint=None if variant.startswith('local_') else '',
                    declared_operations=['fft','pocs'] if variant=='local_python' else sorted(OPERATIONS[variant]))
    if kind == 'auth':
        fields = {'none': {}, 'ssh_agent': {'username': ''},
                  'ssh_key_reference': {'username': '', 'identity_file': ''},
                  'tyger_cli_session': {'server_url': ''}}
        return dict(base, provider=variant, enabled=True, **fields[variant])
    if variant == 'ssh':
        variant = 'ssh_bart'
    runtime = {'kind': variant}
    if variant in ('local_bart', 'ssh_bart'):
        runtime.update(executable='bart', temporary_root=str(local_root / 'work'),
                       threads=2, timeout_seconds=600)
        if variant == 'local_bart':
            runtime['wsl_distribution'] = None
        else:
            runtime.update(executable='', remote_root='/tmp/redeem', gpu_device=0)
    elif variant == 'ssh_snraware':
        runtime.update(executable='',source='',source_commit='',model='',model_sha256='',model_name='small',
                       remote_root='/tmp/redeem',gpu_device=0,timeout_seconds=1800)
    elif variant == 'tyger':
        runtime.update(executable='tyger', image='', model_sha256='', model_path='',
                       runtime_python='', node_pool=None, cpu=4, timeout_seconds=2700,
                       poll_seconds=10, run_root=str(local_root / 'test-runs'))
    return dict(base, resource_id='', auth_id='', enabled=True, runtime=runtime)


def fields_for(record: dict) -> list[tuple[str, str, str]]:
    """Return form field paths, human labels and value kinds for one profile."""
    fields = [('id', 'Stable ID', 'text')]
    kind = record['record_type']
    if kind == 'resource':
        fields += [('name', 'Name', 'text'), ('enabled', 'Enabled', 'bool'),
                   ('backend', 'Resource type', 'backend')]
        if not record['backend'].startswith('local_'):
            fields += [('endpoint', 'Host' if record['backend'].startswith('ssh') else 'HTTPS service', 'text')]
        return fields + [('declared_operations', 'Operations (comma separated)', 'operations')]
    if kind == 'auth':
        fields += [('enabled', 'Enabled reference', 'bool'), ('provider', 'Authentication type', 'provider')]
        provider = record['provider']
        if provider.startswith('ssh_'):
            fields += [('username', 'SSH username', 'text')]
        if provider == 'ssh_key_reference':
            fields += [('identity_file', 'Private key file reference', 'file')]
        if provider == 'tyger_cli_session':
            fields += [('server_url', 'HTTPS service', 'text')]
        return fields
    fields += [('resource_id', 'Resource', 'resource'), ('auth_id', 'Authentication reference', 'auth'),
               ('enabled', 'Enabled binding', 'bool')]
    runtime = record['runtime']
    fields += [('runtime.kind', 'Tool / runtime', 'runtime')]
    if runtime['kind'] != 'local_python':
        fields += [('runtime.executable', 'Executable', 'text')]
    specs = {
        'source': ('Remote pinned source checkout','text'),
        'source_commit': ('Source commit (40 hex)','text'),
        'model': ('Remote model path','text'),
        'model_name': ('Public model size (small/medium/large)','text'),
        'wsl_distribution': ('WSL distribution (blank = native)', 'nullable'),
        'temporary_root': ('Local temporary root', 'directory'),
        'remote_root': ('Dedicated remote work root', 'text'),
        'gpu_device': ('GPU index (blank = CPU)', 'nullable_int'),
        'threads': ('Threads', 'int'), 'timeout_seconds': ('Timeout (seconds)', 'number'),
        'image': ('Container image / digest', 'text'), 'model_sha256': ('Model SHA-256', 'text'),
        'model_path': ('Model path in container', 'text'), 'runtime_python': ('Python in container', 'text'),
        'node_pool': ('Node pool (optional)', 'nullable'), 'cpu': ('Requested CPUs', 'int'),
        'poll_seconds': ('Poll interval (seconds)', 'number'), 'run_root': ('Local run-record root', 'directory'),
    }
    for name, (label, value_kind) in specs.items():
        if name in runtime:
            if name == 'gpu_device' and runtime['kind'] == 'ssh_snraware':
                label='GPU index (required)';value_kind='int'
            if name == 'timeout_seconds' and runtime['kind'] == 'tyger':
                value_kind = 'int'
            fields.append(('runtime.' + name, label, value_kind))
    return fields


def form_values(record: dict) -> dict:
    values = {}
    for path, _, value_kind in fields_for(record):
        source = record
        parts = path.split('.')
        for part in parts[:-1]:
            source = source[part]
        value = source.get(parts[-1], True if path == 'enabled' else '')
        values[path] = (', '.join(value) if value_kind == 'operations' else
                        value if value_kind == 'bool' else '' if value is None else str(value))
    return values


def record_from_form(original: dict, values: dict) -> dict:
    """Convert typed fields; validation is delegated to the storage API."""
    result = deepcopy(original)
    for path, _, kind in fields_for(original):
        value = values[path]
        try:
            if kind == 'bool':
                if type(value) is not bool:
                    raise ValueError()
            elif kind == 'operations':
                value = [item.strip() for item in value.split(',') if item.strip()]
            elif kind in ('int', 'nullable_int'):
                value = None if kind == 'nullable_int' and not value.strip() else int(value)
            elif kind == 'number':
                value = float(value)
            elif kind == 'nullable':
                value = value.strip() or None
            else:
                value = value.strip()
        except (ValueError, TypeError, AttributeError):
            raise ProfileValidationError('CONFIG_INVALID', path) from None
        target = result
        parts = path.split('.')
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value
    # Looking at an old enabled auth reference does not migrate it implicitly.
    if original['record_type'] == 'auth' and 'enabled' not in original and result['enabled'] is True:
        result.pop('enabled')
    return result


class ProfileEditor:
    """GUI-free draft controller; disk reads/writes occur only on reload/save."""

    def __init__(self, store: ProfileStore, *, initial_local: bool = False):
        self.store = store
        self.initial_local = initial_local
        self._initial_checked = False
        self.seeded_local = False
        self.initial_selection = None
        self.snapshot = None
        self.records = []
        self.external = ()

    @property
    def dirty(self) -> bool:
        return self.snapshot is not None and tuple(self.records) != self.snapshot.records

    @property
    def catalogue(self) -> tuple[dict, ...]:
        return tuple(deepcopy((*self.external, *self.records)))

    def reload(self, *, discard: bool = False) -> None:
        """Load a valid store; a failed read preserves the current draft."""
        if self.dirty and not discard:
            raise ValueError('Unsaved draft; explicitly save or discard before reloading')
        snapshot = self.store.load()
        self.snapshot = snapshot
        self.records = list(deepcopy(snapshot.records))
        self.external = deepcopy(snapshot.catalogue[:len(snapshot.catalogue) - len(snapshot.records)])
        self.seeded_local = False
        if (self.initial_local and not self._initial_checked and self.store.scope == 'local'
                and not self.store.path.exists()):
            self.initial_selection = self.add_local_defaults()
            self.seeded_local = True
        self._initial_checked = True

    def add_local_defaults(self) -> tuple[str, str]:
        """Stage/reuse local Python defaults without writing or reviving records.

        Compatible enabled records are reused. Other records keep their IDs,
        settings and disabled state; new IDs avoid collisions. Local BART/GPU
        detection and connection/readiness checks are deliberately absent.
        """
        if self.snapshot is None or self.store.scope != 'local':
            raise ValueError('Load a valid local catalogue before adding local defaults')

        def unused(kind, base):
            used = {r['id'] for r in self.catalogue if r['record_type'] == kind}
            candidate, suffix = base, 2
            while candidate in used:
                candidate = f'{base}-{suffix}'
                suffix += 1
            return candidate

        resource = next((r for r in self.catalogue if r['record_type'] == 'resource'
                         and r['backend'] == 'local_python' and r['enabled']
                         and {'fft', 'pocs'} <= set(r['declared_operations'])), None)
        if resource is None:
            resource = template('resource', 'local_python', self.store.path.parent)
            resource.update(id=unused('resource', 'local-python'), name='This computer')
            self.apply(resource)
        auth = next((r for r in self.records if r['record_type'] == 'auth'
                     and r['provider'] == 'none' and r.get('enabled', True)), None)
        if auth is None:
            auth = template('auth', 'none', self.store.path.parent)
            auth['id'] = unused('auth', 'local-user')
            self.apply(auth)
        binding = next((r for r in self.records if r['record_type'] == 'binding'
                        and r['resource_id'] == resource['id'] and r['auth_id'] == auth['id']
                        and r['runtime']['kind'] == 'local_python' and r['enabled']), None)
        if binding is None:
            binding = template('binding', 'local_python', self.store.path.parent)
            binding.update(id=unused('binding', 'local-python-binding'),
                           resource_id=resource['id'], auth_id=auth['id'])
            self.apply(binding)
        return key(resource)

    def editable(self, identity: tuple[str, str]) -> bool:
        return any(key(r) == identity for r in self.records)

    def get(self, identity: tuple[str, str]) -> dict:
        return next(r for r in self.catalogue if key(r) == identity)

    def apply(self, record: dict, *, original_key: tuple[str, str] | None = None) -> tuple[str, str]:
        """Stage a copied profile; full catalogue compatibility is checked at Save."""
        if self.snapshot is None:
            raise ValueError('Load a valid catalogue before editing')
        candidate = validate_profile(record, forbidden_roots=self.store.forbidden_roots)
        identity = key(candidate)
        if self.store.scope == 'shared' and candidate['record_type'] != 'resource':
            raise ValueError('Shared catalogues contain resource definitions only')
        if original_key is not None and (identity != original_key or not self.editable(original_key)):
            raise ValueError('Profile identity is immutable; shared inputs are read-only')
        if original_key is None and any(key(r) == identity for r in self.catalogue):
            raise ValueError('Profile ID already exists')
        baseline = next((r for r in self.snapshot.records if key(r) == identity), None)
        candidate['revision'] = 1 if baseline is None else baseline['revision']
        if baseline is not None and candidate != baseline:
            candidate['revision'] += 1
        if original_key is None:
            self.records.append(candidate)
        else:
            self.records = [candidate if key(r) == identity else r for r in self.records]
        return identity

    def dependencies(self, identity: tuple[str, str]) -> tuple[dict, ...]:
        field = {'resource': 'resource_id', 'auth': 'auth_id'}.get(identity[0])
        return tuple(deepcopy(r) for r in self.records if r['record_type'] == 'binding' and r.get(field) == identity[1]) if field else ()

    def remove(self, identity: tuple[str, str], *, cascade: bool = False) -> None:
        """Remove local draft records; dependent bindings require explicit consent."""
        if not self.editable(identity):
            raise ValueError('Shared input is read-only')
        dependencies = self.dependencies(identity)
        if dependencies and not cascade:
            raise ValueError('Dependent bindings must be removed or rebound explicitly')
        removed = {identity, *(key(r) for r in dependencies)}
        self.records = [r for r in self.records if key(r) not in removed]

    def set_enabled(self, identity: tuple[str, str], enabled: bool) -> None:
        record = self.get(identity)
        record['enabled'] = enabled
        self.apply(record, original_key=identity)

    def validate(self) -> tuple[dict, ...]:
        return validate_profiles(self.catalogue, forbidden_roots=self.store.forbidden_roots)

    def save(self) -> None:
        """Commit the whole draft using its opened token; conflicts retain edits."""
        if self.snapshot is None:
            raise ValueError('Load a valid catalogue before saving')
        self.validate()
        snapshot = self.store.save(self.records, expected_token=self.snapshot.token)
        self.snapshot = snapshot
        self.records = list(deepcopy(snapshot.records))

    def status(self, record: dict) -> str:
        """Configured disabled state is distinct from access, which is unverified."""
        if not record.get('enabled', True):
            return 'Disabled'
        if record['record_type'] == 'binding':
            for kind, field in [('resource', 'resource_id'), ('auth', 'auth_id')]:
                target = next((r for r in self.catalogue if key(r) == (kind, record[field])), None)
                if target is None:
                    return 'Reference missing'
                if not target.get('enabled', True):
                    return f'{kind.capitalize()} disabled'
        return 'Unverified'

    def access_choices(self, identity: tuple[str, str] | None):
        """Saved enabled binding/operation choices only; never probe or save."""
        from ..resources import configured_resources
        if (self.snapshot is None or self.dirty or not identity or identity[0] != 'binding'
                or self.store.scope != 'local'):
            return ()
        return tuple(choice for op in sorted({op for ops in OPERATIONS.values() for op in ops})
                     for choice in configured_resources(self.snapshot.catalogue, op)
                     if choice.binding['id'] == identity[1])

    def saved_access_choice(self, identity, operation):
        """Reject edits by another writer before starting a live check."""
        from ..resources import ProfileConflictError
        if self.snapshot is None or self.store.load().token != self.snapshot.token:
            raise ProfileConflictError()
        choices = [choice for choice in self.access_choices(identity) if choice.operation == operation]
        if len(choices) != 1:
            raise ValueError('Select a saved enabled binding and operation before checking access')
        return choices[0]
