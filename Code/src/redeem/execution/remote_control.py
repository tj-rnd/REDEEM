"""Stop only the private Linux process session created for one SSH request."""

import shlex
from .control import run_cancellable

STOP_OWN_SESSION = r'''
import os,sys,time,signal,json,re
from pathlib import Path
root=Path(sys.argv[1])
assert root.is_absolute() and re.fullmatch(r'redeem-snraware-[a-z0-9_]+',root.name)
pidfile=root/'pid'
for _ in range(20):
    if pidfile.exists():break
    time.sleep(.1)
if not pidfile.exists():
    print('unknown');sys.exit(0)
group=int(pidfile.read_text().strip())
assert group>1
def members():
    result=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdecimal():continue
        pid=int(path.name)
        try:
            if os.getpgid(pid)!=group:continue
            state=(path/'stat').read_text().split(') ',1)[1].split()[0]
            if state=='Z':continue
            cmd=(path/'cmdline').read_bytes()
            result.append((pid,os.getsid(pid)==group and str(root).encode() in cmd))
        except (ProcessLookupError,PermissionError,FileNotFoundError):pass
    return result
live=members()
if not live:
    print('stopped');sys.exit(0)
if not any(owned for _,owned in live):
    print('unknown');sys.exit(0)
os.killpg(group,signal.SIGTERM)
for _ in range(10):
    time.sleep(.1)
    if not members():print('stopped');sys.exit(0)
if any(owned for _,owned in members()):
    os.killpg(group,signal.SIGKILL)
    for _ in range(10):
        time.sleep(.1)
        if not members():print('stopped');sys.exit(0)
print('unknown')
'''


def session_command(command, remote):
    """Record the new session leader before exec; private directory is exclusive."""
    return ['setsid', 'sh', '-c', 'echo "$$" > "$1" || exit 73; shift; exec "$@"',
            'redeem-snraware', remote+'/pid', *command]


def stop_remote_session(transport, remote):
    command=['ssh',*transport._options(),transport.host,shlex.join(['python3','-c',STOP_OWN_SESSION,remote])]
    result=run_cancellable(command,cancel=None,timeout=20)
    return result['stdout'].strip() == 'stopped'
