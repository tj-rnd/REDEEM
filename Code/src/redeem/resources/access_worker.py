"""Read-only SSH prerequisite inspection, sent as source; never installs or runs jobs."""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys


def inspect(spec):
    """Return only fixed boolean observations; remote diagnostics never leave here."""
    signal.alarm(55)
    result = {'python_imports': True}

    def command(args):
        try:
            value = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                                   timeout=10, check=False)
            return value.returncode, value.stdout
        except (OSError, subprocess.TimeoutExpired):
            return -1, b''

    executable = spec['executable']
    executable = shutil.which(executable) or executable
    result['runtime_identity'] = os.path.isfile(executable) and os.access(executable, os.X_OK)
    if spec['kind'] == 'ssh_bart':
        result['runtime_identity'] &= command([executable, 'version'])[0] == 0
        result['bart_commands'] = command([executable, 'pics', '-h'])[0] == 0
    else:
        code, output = command([executable, '-B', '-c',
            'import numpy, torch; print("REDEEM_IMPORTS_OK")'])
        result['runtime_identity'] &= code == 0
        result['python_imports'] = code == 0 and output.strip() == b'REDEEM_IMPORTS_OK'
        code, head = command(['git', '-C', spec['source'], 'rev-parse', 'HEAD'])
        dirty_code, dirty = command(['git', '--no-optional-locks', '-C', spec['source'], 'status',
                                    '--porcelain', '--untracked-files=normal'])
        result['source_identity'] = (code == 0 and head.strip().decode('ascii', 'ignore') == spec['source_commit']
                                     and dirty_code == 0 and not dirty.strip())
        try:
            with open(spec['model'], 'rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            result['model_identity'] = digest == spec['model_sha256']
        except OSError:
            result['model_identity'] = False
    device = spec['gpu_device']
    if device is None:
        result['device'] = True
    else:
        code, output = command(['nvidia-smi', '-i', str(device), '--query-gpu=index',
                                '--format=csv,noheader,nounits'])
        result['device'] = code == 0 and output.strip() == str(device).encode('ascii')
    # Inspect permissions only. No mkdir, allocation, uploads, model load or solver.
    root = spec['remote_root']
    while not os.path.exists(root) and root != '/':
        root = os.path.dirname(root)
    result['workspace_permissions'] = os.path.isdir(root) and os.access(root, os.W_OK | os.X_OK)
    return result


if __name__ == '__main__':
    try:
        print(json.dumps(inspect(json.loads(sys.argv[1]))))
    except Exception:
        sys.exit(1)
