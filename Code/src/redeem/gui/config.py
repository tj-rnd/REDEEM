"""Machine-local project storage settings; no GUI or scientific processing."""

import json
import os
from pathlib import Path


def development_paths() -> tuple[Path | None, Path | None]:
    """Return configured development input/result roots, or memory-only defaults.

    REDEEM_STORAGE_CONFIG overrides REDEEM_LOCAL_ROOT/storage.json. Otherwise use
    LOCALAPPDATA/REDEEM on Windows or ~/.config/redeem on Linux. No directory is
    inferred from this computer's OneDrive/NAS name or created on import.
    """
    default = Path(os.environ['LOCALAPPDATA'])/'REDEEM' if os.name == 'nt' else Path.home()/'.config/redeem'
    root = Path(os.environ.get('REDEEM_LOCAL_ROOT', default))
    path = Path(os.environ.get('REDEEM_STORAGE_CONFIG', root/'storage.json'))
    if not path.exists():
        return None, None
    config = json.loads(path.read_text(encoding='utf-8'))
    if set(config) != {'input_root', 'result_root'}:
        raise ValueError('Storage configuration requires input_root and result_root')
    inputs, results = Path(config['input_root']).resolve(), Path(config['result_root']).resolve()
    if inputs == results or inputs in results.parents or results in inputs.parents:
        raise ValueError('Development input/result directories must be separate')
    return inputs, results
