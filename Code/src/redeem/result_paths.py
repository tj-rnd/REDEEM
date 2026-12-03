"""Readable timestamped result paths; numerical identity stays in metadata."""

from datetime import datetime, timezone
from pathlib import Path
import json
import hashlib
import re
import os
from ._storage_paths import io_path, display_path, path_units

MAX_RESULT_PATH_UNITS=240
RESULT_CHILD_BUDGET=48


class ResultPathTooLong(ValueError):
    """A new readable result cannot fit the configured ordinary-path budget."""


def result_label(metadata, method):
    source = metadata.get('source_path')
    dataset = Path(source).stem if source else 'Image'
    return re.sub(r'[^A-Za-z0-9_-]+', '_', dataset[:60] + '_' + method).strip('_')[:110]


def result_directory(root, key, label):
    """Locate a prior identity or propose a new path; never write on lookup."""
    root = Path(root)
    for legacy in (root/key, root/key[:20]):
        if io_path(legacy).is_dir():
            return _readable_directory(legacy)
    matches = []
    for marker in io_path(root).glob('*/result_identity.json'):
        data = json.loads(marker.read_text(encoding='utf-8'))
        if data.get('fingerprint') == key:
            matches.append(display_path(marker.parent))
    if not matches:
        # A validated pair or completion receipt is locatable without its optional marker.
        for name in ('pair.json','pair.pending.json'):
            for record in io_path(root).glob('*/'+name):
                data=json.loads(record.read_text(encoding='utf-8'))
                identity=data.get('identity')
                if identity is not None and hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()==key:
                    parent=display_path(record.parent)
                    if parent not in matches:matches.append(parent)
    if len(matches) > 1:
        raise ValueError('Duplicate saved result identity; reconcile the result folders')
    if matches:
        return _readable_directory(matches[0])
    safe = re.sub(r'[^A-Za-z0-9_-]+', '_', label).strip('_') or 'Result'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    root=display_path(root)
    budget=min(110,MAX_RESULT_PATH_UNITS-path_units(root.absolute())-1-RESULT_CHILD_BUDGET-1-len(stamp)-2)
    if budget<12:
        raise ResultPathTooLong('Result root is too long for readable Windows-safe result names; choose a shorter result root')
    if len(safe)>budget:
        left=budget//2;right=budget-left-1
        split=len(safe)-right;boundary=safe.rfind('_',0,split+1)
        tail=safe[boundary+1:] if boundary>=len(safe)-(budget-8) else safe[-right:]
        safe=safe[:budget-len(tail)-1].rstrip('_')+'_'+tail
    return root/(safe + '__' + stamp)


def _readable_directory(path):
    """Retain existing completed folders, including paths older writers made too long."""
    ordinary=display_path(path)
    return io_path(ordinary) if os.name=='nt' and path_units(ordinary.absolute())+1+len('result_identity.json')>259 else ordinary


def write_result_identity(directory, key):
    """Atomically annotate a validated result; timestamp is never its cache key."""
    from .execution.tyger import write_json
    write_json(Path(directory)/'result_identity.json',{'fingerprint':key})
