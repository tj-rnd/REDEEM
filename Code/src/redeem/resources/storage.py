"""Versioned JSON profile documents with atomic, conflict-aware replacement."""

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .validation import (
    ProfileValidationError, _excluded_roots, _outside_shared,
    validate_profile, validate_profiles,
)


_MAX_BYTES = 1024 * 1024


class ProfileConflictError(ValueError):
    """A selected source changed or a cooperating writer owns its lock file."""

    code = 'CONFIG_CONFLICT'

    def __init__(self):
        super().__init__('CONFIG_CONFLICT: reload profiles and reconcile changes')


@dataclass(frozen=True, kw_only=True)
class ProfileSnapshot:
    """Detached records and an opaque token identifying all selected source bytes.

    records are the primary file; catalogue includes external shared definitions.
    Editing these copied dictionaries never edits persisted data. Pass token to
    save; do not use a mutable snapshot as proof of validated readiness.
    """

    records: tuple[dict, ...]
    catalogue: tuple[dict, ...]
    token: str


def default_profile_path() -> Path:
    """Machine-local profiles path; no directory/file creation on inspection."""
    if os.environ.get('REDEEM_LOCAL_ROOT'):
        root = Path(os.environ['REDEEM_LOCAL_ROOT'])
    elif os.name == 'nt':
        root = Path(os.environ['LOCALAPPDATA']) / 'REDEEM'
    else:
        root = Path.home() / '.config' / 'redeem'
    return root / 'resources' / 'profiles.json'


def _invalid(field: str) -> None:
    raise ProfileValidationError('CONFIG_INVALID', field)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    value = {}
    for key, item in pairs:
        if key in value:
            _invalid('json.duplicate_key')
        value[key] = item
    return value


def _decode(raw: bytes) -> list[dict]:
    try:
        def reject_constant(value):
            _invalid('json.nonfinite')
        document = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_object,
                              parse_constant=reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as error:
        if isinstance(error, ProfileValidationError):
            raise
        raise ProfileValidationError('CONFIG_INVALID', 'json.document') from None
    if type(document) is not dict or set(document) != {'schema_version', 'records'}:
        _invalid('document.fields')
    if type(document['schema_version']) is not int or document['schema_version'] != 1:
        raise ProfileValidationError('UNSUPPORTED_VERSION', 'document.schema_version')
    if type(document['records']) is not list:
        _invalid('document.records')
    return document['records']


def _read(path: Path, *, missing_ok: bool) -> bytes | None:
    try:
        with path.open('rb') as stream:
            raw = stream.read(_MAX_BYTES + 1)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    if len(raw) > _MAX_BYTES:
        _invalid('document.size')
    return raw


def _revision_check(old: Iterable[dict], new: Iterable[dict]) -> None:
    previous = {(r['record_type'], r['id']): r for r in old}
    for record in new:
        before = previous.get((record['record_type'], record['id']))
        if before is None:
            if record['revision'] != 1:
                _invalid('revision.new_record')
        elif before != record:
            if record['revision'] != before['revision'] + 1:
                _invalid('revision.changed_record')


class ProfileStore:
    """One writable profile file plus optional read-only shared catalogues.

    scope='local' accepts resources/bindings/auth and enforces an external local
    path. scope='shared' accepts resource definitions only. external_paths must
    already exist and contain resource-only v1 documents. Construction checks
    path policy without reading profile contents or writing files. All selected
    source identities participate in the token.
    JSON is bounded to 1 MiB per file; no credentials or reports are accepted.
    """

    def __init__(self, path: Path | None = None, *, scope: str = 'local',
                 external_paths: Iterable[Path] = (), forbidden_roots: Iterable[Path] = ()):
        if scope not in ('local', 'shared'):
            _invalid('scope')
        self.path = Path(path) if path is not None else default_profile_path()
        if not self.path.is_absolute():
            _invalid('store.path')
        self.scope = scope
        self.forbidden_roots = tuple(Path(root) for root in forbidden_roots)
        self.external_paths = tuple(Path(p) for p in external_paths)
        if any(not p.is_absolute() for p in self.external_paths):
            _invalid('external.path')
        if self.scope == 'local' and self.path.drive.startswith('\\\\'):
            raise ProfileValidationError('STORAGE_POLICY', 'store.path')
        selected = [self.path.resolve(), *(p.resolve() for p in self.external_paths)]
        if len(set(selected)) != len(selected):
            raise ProfileValidationError('CONFIG_CONFLICT', 'source.paths')
        self._check_location()

    def _check_location(self) -> None:
        # Recheck at I/O time as well: environment/symlink targets can change.
        if self.scope == 'local':
            _outside_shared(self.path, _excluded_roots(self.forbidden_roots), 'store.path')
        if self.path.is_symlink():
            _invalid('store.symlink')

    def _capture(self) -> tuple[bytes | None, tuple[dict, ...], str, list]:
        self._check_location()
        raw = _read(self.path, missing_ok=True)
        identity = [(str(self.path.resolve()), None if raw is None else hashlib.sha256(raw).hexdigest())]
        external = []
        for path in self.external_paths:
            data = _read(path, missing_ok=False)
            records = _decode(data)
            if any(type(r) is not dict or r.get('record_type') != 'resource' for r in records):
                _invalid('external.record_type')
            external.extend(records)
            identity.append((str(path.resolve()), hashlib.sha256(data).hexdigest()))
        token = hashlib.sha256(json.dumps(identity, separators=(',', ':')).encode('utf-8')).hexdigest()
        return raw, tuple(external), token, identity

    def load(self) -> ProfileSnapshot:
        """Read/validate selected files; only a missing primary means empty/new.

        Missing/unreadable selected external files and malformed primary files
        raise. Returns detached copies, never a live dictionary-backed database.
        """
        raw, external, token, _ = self._capture()
        records = () if raw is None else tuple(_decode(raw))
        if self.scope == 'shared' and any(type(r) is not dict or r.get('record_type') != 'resource' for r in records):
            _invalid('shared.record_type')
        catalogue = validate_profiles((*external, *records), forbidden_roots=self.forbidden_roots)
        return ProfileSnapshot(records=deepcopy(records), catalogue=catalogue, token=token)

    def save(self, records: Iterable[dict], *, expected_token: str) -> ProfileSnapshot:
        """Validate a replacement and atomically save iff all sources still match.

        Existing changed records need revision+1; new records start at 1. Deletion
        is explicit omission and cannot leave dangling bindings. Unknown fields,
        malformed files and newer versions are never silently rewritten. A short
        sibling .lock serializes cooperating writers; stale locks require manual
        reconciliation. It is not a OneDrive/distributed edit lock or a guarantee
        against a non-cooperating editor racing the final check.
        """
        self._check_location()
        proposed = tuple(validate_profile(r, forbidden_roots=self.forbidden_roots) for r in records)
        if self.scope == 'shared' and any(r['record_type'] != 'resource' for r in proposed):
            _invalid('shared.record_type')
        if type(expected_token) is not str:
            _invalid('expected_token')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = self.path.with_name(self.path.name + '.lock')
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            raise ProfileConflictError() from None
        temporary = None
        try:
            os.close(descriptor)
            current = self.load()
            if current.token != expected_token:
                raise ProfileConflictError()
            _revision_check(current.records, proposed)
            _, external, token, identity = self._capture()
            if token != current.token:
                raise ProfileConflictError()
            validate_profiles((*external, *proposed), forbidden_roots=self.forbidden_roots)
            payload = json.dumps({'schema_version': 1, 'records': proposed},
                                 indent=2, ensure_ascii=True, allow_nan=False).encode('utf-8') + b'\n'
            if len(payload) > _MAX_BYTES:
                _invalid('document.size')
            # Same-directory staging is necessary for atomic config replacement;
            # no numerical working data or credentials are written here.
            with tempfile.NamedTemporaryFile(mode='wb', prefix='.' + self.path.name + '-',
                                             suffix='.tmp', dir=self.path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            if self._capture()[2] != current.token:
                raise ProfileConflictError()
            os.replace(temporary, self.path)
            temporary = None
            # Return the committed identity, without a second read which could
            # accidentally report a different editor's subsequent replacement.
            identity[0] = (str(self.path.resolve()), hashlib.sha256(payload).hexdigest())
            committed_token = hashlib.sha256(json.dumps(identity, separators=(',', ':')).encode('utf-8')).hexdigest()
            return ProfileSnapshot(records=deepcopy(proposed),
                                   catalogue=validate_profiles((*external, *proposed), forbidden_roots=self.forbidden_roots),
                                   token=committed_token)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            lock.unlink(missing_ok=True)
