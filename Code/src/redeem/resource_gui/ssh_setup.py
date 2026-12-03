"""SSH-key setup guidance: metadata checks and copyable commands, no execution."""

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import shutil
import sys

from ..resources import ProfileValidationError, validate_profile


@dataclass(frozen=True, kw_only=True)
class SshKeyPlan:
    """Instructions only; file existence is not key validity or server access."""

    platform: str
    private_path: Path
    public_path: Path
    private_exists: bool
    public_exists: bool
    can_use_path: bool
    keygen_available: bool
    generation: str | None
    agent: str
    verify: str | None
    notes: tuple[str, ...]


def suggested_key_path(identifier: str = '') -> Path:
    """Suggest a user-local reference; never create folders or inspect key data."""
    label = re.sub(r'[^A-Za-z0-9_.-]+', '_', identifier)[:40].strip('._-') or 'ssh'
    return Path.home() / '.ssh' / f'redeem_{label}_ed25519'


def _command(arguments: list[str], windows: bool) -> str:
    if windows:
        return '& ' + ' '.join("'" + arg.replace("'", "''") + "'" for arg in arguments)
    return shlex.join(arguments)


def key_setup_plan(private_path: Path, *, username: str = '', host: str = '',
                   platform: str | None = None, forbidden_roots=()) -> SshKeyPlan:
    """Prepare local OS instructions; no file reads/writes, processes or network.

    Uses existing reference policy; .pub is never offered as a private reference.
    Existing private/public outputs block generation instructions. Copied commands
    recheck before keygen, whose interactive overwrite prompt must also be refused.
    Paths/permissions on other OSes are guidance, not verified installations.
    """
    path = Path(private_path)
    record = dict(schema_version=1, record_type='auth', id='ssh-key-setup', revision=1,
                  provider='ssh_key_reference', username=username or 'ssh-setup', identity_file=str(path))
    validate_profile(record, forbidden_roots=forbidden_roots)
    if path.suffix.casefold() == '.pub':
        raise ProfileValidationError('CONFIG_INVALID', 'private_path.public_key_selected')
    platform = platform or sys.platform
    if platform not in ('win32', 'darwin', 'linux'):
        raise ValueError('Guidance is available for Windows, macOS and Linux')
    windows = platform == 'win32'
    public = Path(str(path) + '.pub')
    private_exists, public_exists = os.path.lexists(path), os.path.lexists(public)
    generation = None
    keygen = _command(['ssh-keygen', '-t', 'ed25519', '-f', str(path)], windows)
    if not private_exists and not public_exists:
        if windows:
            literal = "'" + str(path).replace("'", "''") + "'"
            folder = "'" + str(path.parent).replace("'", "''") + "'"
            generation = (
                f'$redeemSshKeyPath = {literal}\n'
                "if ((Test-Path -LiteralPath $redeemSshKeyPath) -or "
                "(Test-Path -LiteralPath ($redeemSshKeyPath + '.pub'))) "
                "{ throw 'Choose a new filename; do not overwrite existing key files.' }\n"
                f'[System.IO.Directory]::CreateDirectory({folder}) | Out-Null\n{keygen}'
            )
        else:
            quoted, quoted_pub = shlex.quote(str(path)), shlex.quote(str(public))
            generation = (
                f'if [ -e {quoted} ] || [ -L {quoted} ] || [ -e {quoted_pub} ] || [ -L {quoted_pub} ]; then\n'
                "  printf '%s\\n' 'Choose a new filename; do not overwrite existing key files.' >&2\n"
                'else\n'
                f'  (umask 077; mkdir -p {shlex.quote(str(path.parent))} && {keygen})\nfi'
            )
    verify = None
    if host:
        validate_profile(dict(schema_version=1, record_type='resource', id='ssh-setup-target', revision=1,
                              name='SSH setup target', enabled=True, backend='ssh_bart', endpoint=host,
                              declared_operations=['bart_cs']))
    if username and host:
        verify = _command(['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                           '-o', 'IdentitiesOnly=yes', '-i', str(path), f'{username}@{host}', 'hostname'], windows)
    notes = [
        '1. Reuse an existing private key through Browse if you have one. This helper never reads key contents.',
        '2. To create a new pair, choose a new local filename outside OneDrive/shared folders. '
        'Copy the generation command into your own terminal; enter a protective passphrase in OpenSSH. '
        'If an overwrite prompt appears, answer No and choose another filename.',
        f'3. Keep the private file ({path.name}) on this computer. Give only the public file '
        f'({public.name}) to the server administrator for your intended remote account. '
        'A lost private key cannot be restored from the public key; a new pair needs new authorization.',
        '4. Load a protected key into your operating system SSH agent using the agent command. '
        'If the agent is unavailable, follow your OS/INI setup; REDEEM does not start services or change permissions.',
        '5. Confirm the server host-key fingerprint with its administrator and establish trusted known_hosts '
        'using your normal SSH setup. The verification command below keeps strict trust checks; '
        'an unknown/changed host key must be resolved explicitly.',
        '6. After setup, select Use private-key path, Apply to draft, then Save catalogue. '
        'File existence, key generation and saved registration do not prove authenticated access or runtime readiness.',
    ]
    notes.append('Windows: use PowerShell with OpenSSH Client (not OpenSSH Server). '
                 'Client installation or ssh-agent service setup may need your administrator; verify private-file ACLs.'
                 if windows else 'macOS/Linux: use a POSIX terminal and your OS OpenSSH client/agent. '
                 'Keep the private key owner-only (typically mode 600) and its key folder private (typically 700).')
    if private_exists or public_exists:
        notes.append('Generation is unavailable at this filename because a private or public output already exists. '
                     'Existing files are not opened or overwritten. Reuse a valid existing private file or choose a new filename.')
    available = shutil.which('ssh-keygen') is not None
    if not available:
        notes.append('ssh-keygen was not found on this process PATH. Install/locate the OpenSSH client before running commands.')
    return SshKeyPlan(platform=platform, private_path=path, public_path=public,
                      private_exists=private_exists, public_exists=public_exists,
                      can_use_path=path.is_file(), keygen_available=available,
                      generation=generation, agent=_command(['ssh-add', str(path)], windows),
                      verify=verify, notes=tuple(notes))


def show_key_setup(parent, *, initial_path: str = '', identifier: str = '', username: str = '',
                   forbidden_roots=(), on_use=None):
    """Open a compact instruction dialog; clipboard commands are never executed."""
    import tkinter as tk
    from tkinter import filedialog, ttk

    window = tk.Toplevel(parent)
    window.title('REDEEM | SSH key setup')
    width, height = min(640, parent.winfo_screenwidth() - 60), min(540, parent.winfo_screenheight() - 90)
    window.geometry(f'{max(480, width)}x{max(400, height)}')
    window.minsize(480, 400)
    window.transient(parent)
    window.columnconfigure(1, weight=1)
    window.rowconfigure(3, weight=1)
    path = tk.StringVar(value=initial_path or str(suggested_key_path(identifier)))
    user = tk.StringVar(value=username)
    host = tk.StringVar()
    status = tk.StringVar(value='Instructions only. REDEEM does not create keys, run commands or authorize a server.')
    variables = [('Private key path', path), ('SSH username (optional)', user), ('Server host (optional)', host)]
    for row, (label, variable) in enumerate(variables):
        ttk.Label(window, text=label).grid(row=row, column=0, sticky='w', padx=10, pady=5)
        ttk.Entry(window, textvariable=variable).grid(row=row, column=1, sticky='ew', padx=(0, 10), pady=5)
    def choose():
        selected = filedialog.asksaveasfilename(parent=window, title='Choose existing private key or a NEW filename',
                                              confirmoverwrite=False)
        if selected:
            path.set(selected)
    ttk.Button(window, text='Choose…', command=choose).grid(row=0, column=2, padx=(0, 10))
    body = ttk.Frame(window)
    body.grid(row=3, column=0, columnspan=3, sticky='nsew', padx=10, pady=8)
    body.rowconfigure(0, weight=1)
    body.columnconfigure(0, weight=1)
    text = tk.Text(body, wrap='word', state='disabled', padx=8, pady=8)
    text.grid(row=0, column=0, sticky='nsew')
    scroll = ttk.Scrollbar(body, command=text.yview)
    scroll.grid(row=0, column=1, sticky='ns')
    text.configure(yscrollcommand=scroll.set)
    controls = ttk.Frame(window)
    controls.grid(row=4, column=0, columnspan=3, sticky='w', padx=10)
    state = {'plan': None}

    def copy(which):
        update()
        plan = state['plan']
        value = getattr(plan, which, None) if plan else None
        if value:
            window.clipboard_clear()
            window.clipboard_append(value)
            status.set('Command copied. Review it and run it yourself in PowerShell or a terminal; REDEEM has not run it.')

    def use():
        update()
        plan = state['plan']
        if not plan or not plan.can_use_path:
            return
        if on_use:
            on_use(str(plan.private_path))
        window.destroy()

    buttons = {}
    for column, (label, which) in enumerate((('Copy generation command', 'generation'), ('Copy agent command', 'agent'),
                                            ('Copy verification command', 'verify'))):
        buttons[which] = ttk.Button(controls, text=label, command=lambda w=which: copy(w))
        buttons[which].grid(row=column // 2, column=column % 2, sticky='w', padx=(0, 6), pady=4)
    use_button = ttk.Button(controls, text='Use private-key path', command=use)
    use_button.grid(row=1, column=1, sticky='w', padx=(0, 6), pady=4)
    ttk.Button(controls, text='Close', command=window.destroy).grid(row=2, column=0, sticky='w', pady=4)
    ttk.Button(controls, text='Refresh file status', command=lambda: update()).grid(row=2, column=1, sticky='w', pady=4)
    status_label = ttk.Label(window, textvariable=status, wraplength=590, padding=10)
    status_label.grid(row=5, column=0, columnspan=3, sticky='ew')
    window.bind('<Configure>', lambda event: status_label.configure(wraplength=max(360, window.winfo_width() - 24))
                if event.widget is window else None)

    def update(*_):
        try:
            plan = key_setup_plan(Path(path.get().strip()), username=user.get().strip(), host=host.get().strip(),
                                  forbidden_roots=forbidden_roots)
            state['plan'] = plan
            content = '\n\n'.join(plan.notes)
            for label, value in (('Generation command', plan.generation), ('Agent command', plan.agent),
                                 ('Manual verification command', plan.verify)):
                content += '\n\n' + label + ':\n' + (value or 'Unavailable: choose a fresh filename or provide username and host.')
            status.set('Private path present (contents not inspected).' if plan.can_use_path else
                       'Private key file is missing. Follow the generation and registration steps, then refresh file status.')
            for which, button in buttons.items():
                button.configure(state='normal' if getattr(plan, which) else 'disabled')
            use_button.configure(state='normal' if plan.can_use_path else 'disabled')
        except (ValueError, OSError) as error:
            state['plan'] = None
            content = (str(error) if isinstance(error, ProfileValidationError) else 'Choose an absolute local private-key path outside shared folders.')
            status.set('Instructions unavailable for these fields. No files or settings were changed.')
            for button in buttons.values():
                button.configure(state='disabled')
            use_button.configure(state='disabled')
        text.configure(state='normal')
        text.delete('1.0', 'end')
        text.insert('1.0', content)
        text.configure(state='disabled')

    for variable in (path, user, host):
        variable.trace_add('write', update)
    update()
    # Expose the same view state/commands for native widget tests and accessibility.
    window.setup_variables = {'path': path, 'username': user, 'host': host}
    window.setup_buttons = {**buttons, 'use': use_button}
    window.setup_text = text
    window.setup_update = update
    window.grab_set()
    return window
