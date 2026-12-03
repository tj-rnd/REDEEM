"""Short accessible table labels; full diagnostics stay in Usage and status."""

STATE_COLORS = {
    'Connected': '#278444', 'Checked': '#278444',
    'Partial': '#b07b00', 'Stale': '#b07b00',
    'Failed': '#c23b36', 'Timeout': '#c23b36', 'Missing': '#c23b36',
    'Checking': '#287ac0', 'Unknown': '#808080', 'Disabled': '#808080', 'Canceled': '#808080',
}


def short_state(state: str) -> str:
    if state.startswith('Stale'):
        return 'Stale'
    if 'disabled' in state.lower():
        return 'Disabled'
    return {
        'Unverified': 'Unknown', 'Reference missing': 'Missing',
        'Connected; runtime unverified': 'Connected',
        'Accessible; execution untested': 'Checked',
        'Accessible; checks incomplete': 'Partial',
        'Accessible; checks failed': 'Failed', 'Access failed': 'Failed',
        'Timed out': 'Timeout', 'Canceled': 'Canceled',
    }.get(state, 'Unknown')


def aggregate_states(states) -> str:
    values = set(states)
    if not values:
        return 'Unknown'
    for state in ('Failed', 'Timeout', 'Missing', 'Checking', 'Partial', 'Stale'):
        if state in values:
            return state
    if values <= {'Checked', 'Connected'}:
        return 'Connected' if 'Connected' in values else 'Checked'
    return next(iter(values)) if len(values) == 1 else 'Partial'
