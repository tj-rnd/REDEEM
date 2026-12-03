"""Explicit, offline catalogue transformations; never read or save implicitly."""

from copy import deepcopy

from .validation import validate_profiles


def merge_ssh_resources(records, resource_ids, *, target_id, name):
    """Merge same-host tool resources, preserving binding IDs and runtime values.

    Caller backs up and commits with ProfileStore's source token. Refuse host or
    enabled-state conflicts rather than inventing the user's intended policy.
    Auth references and all unrelated records remain unchanged.
    """
    result = list(validate_profiles(records))
    ids = set(resource_ids)
    selected = [r for r in result if r['record_type'] == 'resource' and r['id'] in ids]
    if (len(selected) != len(ids) or target_id not in ids or not ids
            or any(r['backend'] not in ('ssh', 'ssh_bart', 'ssh_snraware') for r in selected)):
        raise ValueError('Select existing SSH resources including the retained target ID')
    if len({r['endpoint'].lower().rstrip('.') for r in selected}) != 1:
        raise ValueError('Cannot merge different SSH hosts')
    if len({r['enabled'] for r in selected}) != 1:
        raise ValueError('Resolve different resource enabled states before merging')
    target = deepcopy(next(r for r in selected if r['id'] == target_id))
    target.update(backend='ssh', name=name,
                  declared_operations=sorted({op for r in selected for op in r['declared_operations']}),
                  revision=target['revision'] + 1)
    merged = []
    for record in result:
        if record['record_type'] == 'resource' and record['id'] in ids:
            if record['id'] == target_id:
                merged.append(target)
            continue
        if record['record_type'] == 'binding' and record['resource_id'] in ids - {target_id}:
            record['resource_id'] = target_id
            record['revision'] += 1
        merged.append(record)
    return validate_profiles(merged)
