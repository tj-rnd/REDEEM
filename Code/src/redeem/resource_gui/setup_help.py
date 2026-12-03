"""Offline Resource Manager instructions; opening help never configures a host."""

TOPICS = {
    'Getting started': """RESOURCE SETUP: START HERE

The Resource Manager records an existing installation. Opening starts lightweight background connectivity checks for saved enabled targets whose connection evidence is missing or older than five minutes. It does not install software, download models, sign you in or start processing. Slower runtime/model checks require the separate Check access action.

1. On a fresh installation, ask your server/service administrator for the host or HTTPS service address, your access method, installed tool paths and model versions. For your own server, install the required software and models first using their maintained installation instructions. There is no automatic installer in REDEEM yet.
2. Set up access from this computer: SSH for a remote computer, or an existing Tyger CLI login for TEP. Confirm access separately. Your colleague's successful connection does not establish yours.
3. Add a Resource: a descriptive name, backend, endpoint and declared operations. For a remote computer choose resource type ssh; its BART and SNRAware bindings share the same resource.
4. Add or reuse an Auth reference: your account and authentication mechanism. Never enter passwords, passphrases, tokens or private-key contents in this editor.
5. Add a Binding: select the Resource first so the correct tool fields appear, then select Auth and enter the installed tool/model settings.
6. Click Apply to draft for each form. Click Save catalogue to persist the whole draft. Apply alone does not save. Stable IDs are permanent identifiers; use Name for a resource's display name.
7. Return to the reconstruction front panel. Saved changes reload on focus; Refresh GUI also reloads them. Choose a method and a compatible resource, then explicitly request processing.

Configured / Unverified means the settings are recorded, not that the remote tool, model, login or GPU is ready. Read the relevant topic before filling in advanced fields. If an installation detail is unknown, obtain it from the installer rather than guessing.""",
    'Check access': """EXPLICIT ACCESS DIAGNOSTICS

On opening, saved connection results appear immediately. Missing/stale targets are checked in the background once per shared SSH account/host or Tyger CLI/service/session. Local connectivity means only this local user process; local runtimes are not probed automatically. Stop checks cancels the startup batch. Editing stays available and failed startup checks do not show pop-ups. Selecting, saving, reloading, Help and display timers do not trigger more probes. Reopening/Refresh can start another batch when evidence is missing/stale; fresh failed results are cached too, and canceled checks can be retried.

For slower checks, Apply and Save all edits, expand the resource, select its enabled tool/model binding, then Usage and status. Choose the operation and click Check access. Results have a checked time and five-minute expiry; Cancel check stops the manual check. Stop the startup batch first if a manual check is needed immediately. Automatic connection reports never replace manual capability history.

The small LED and State text work together: green Connected/Checked means connectivity or prerequisites passed, not execution readiness. Amber Partial/Stale needs review; red Failed/Timeout/Missing needs attention; blue Checking is in progress; gray Unknown/Disabled/Canceled supplies no positive evidence. Parent resources/Auth summarize their bindings; full explanations and timestamps remain here.

SSH checks account access with strict host-key trust, runtime/import prerequisites, pinned SNRAware source/model identities and configured GPU-index visibility. Tyger checks the existing service-bound CLI session and a read-only authenticated service request. It cannot establish worker/model/GPU availability without a separate execution check.

Reports are separate local diagnostic files, never credentials or shared profiles. Changed settings, expired reports and unavailable facts do not become Ready. GPU visibility is not allocation; workspace permissions are not a write/transfer test. No data upload, inference, solver or job submission occurs in Check access. Synthetic execution and readiness-qualified CORE selection remain planned; existing processing provenance stays separate.

If another app changes the catalogue, Reload and reconcile before checking again. If SSH host trust or Tyger login is missing, perform authorized setup separately; Check access never accepts a new host key or changes your login.""",
    'Records and authentication': """RESOURCE, AUTH AND BINDING

Resource describes a computer or service. Select Resource type before completing the other fields: changing it resets type-specific fields. Use ssh for a remote computer with multiple tools. Legacy ssh_bart / ssh_snraware resources remain supported. Host is a DNS name or IP address without username@. Tyger uses a credential-free HTTPS service URL.

Operations are declarations of installed capabilities, not detected capabilities:
  local_python: fft, pocs; bm4d only when installed and explicitly declared.
  local_bart: bart_cs (bart_poisson is a declared capability; the independent undersampling panel is not yet routed through this catalogue).
  ssh: bart_cs, snraware_public; tool-specific bindings determine which method can use each binding.
  ssh_bart: bart_cs (legacy tool-specific resource).
  ssh_snraware: snraware_public.
  tyger: snraware.

Auth is local to this computer/user. Reuse a suitable saved reference:
  none: local processing.
  ssh_agent: SSH username and an already loaded, authorized agent identity.
  ssh_key_reference: SSH username and the path to your private key, never its contents. Use SSH key setup in that form for manual guidance. Register the public key on the server and unlock the private key locally when needed. Check a new server's host key through your administrator before trusting it.
  tyger_cli_session: the same HTTPS service URL as the Tyger resource; authentication uses your existing CLI session.

Binding connects one Resource and Auth with the installed runtime and model settings. Bindings appear underneath their resource in the list. Select Resource first, then choose Tool / runtime: ssh_bart or ssh_snraware for an ssh computer. Create a binding for each model you intend to expose. Resource, Auth and Binding must all be enabled and compatible. Shared catalogues contain resources only; Auth and Bindings remain local. An unavailable selection does not fall back to another server.

Do not put credentials or private keys in OneDrive/shared catalogues. Store environments, caches and temporary work outside OneDrive. Resource Manager is not a credentials vault.""",
    'SNRAware over SSH (Maraca)': """ADD SNRAWARE ON AN SSH SERVER

Prerequisites: an accessible SSH account, installed Python/PyTorch/CUDA runtime, a clean pinned SNRAware source checkout, downloaded compatible model files and a working GPU. Ask the installer for its installation manifest. Maraca is one example; its paths must not be copied to another server.

1. Add or reuse Resource with type ssh, the server Host and operation snraware_public (also bart_cs if BART is installed there). Apply to draft.
2. Add or reuse a suitable ssh_agent / ssh_key_reference Auth for your account.
3. Add Binding and select that Resource, Tool / runtime ssh_snraware, then Auth. Fill in:
  Executable: absolute remote Python launcher path from the installer, not BART or your local Python.
  Remote pinned source checkout: absolute server path to the clean source checkout.
  Source commit (40 hex): exact Git commit recorded by the installer.
  Remote model path: absolute server path to the installed checkpoint (.pts).
  Model SHA-256: the checkpoint's 64-character hash from verified installation records; not its YAML hash or a guessed value.
  Public model size: small, medium or large, matching that checkpoint.
  Dedicated remote work root: approved writable server workspace for REDEEM temporary jobs.
  GPU index (required): administrator-approved CUDA device number; do not assume 0.
  Timeout: maximum wait in seconds; 1800 is the current form's starting value.
4. Enable, Apply to draft and Save catalogue. Repeat with a distinct binding ID for each installed model size, retaining the matching model path/hash.
5. In the front panel select the matching SNRAware size and saved binding. Registration alone does not run inference.

Where do these values come from? The server's installation manifest, deployment configuration and administrator. Source commit pins code; SHA-256 identifies exact model bytes. Neither proves scientific quality or current connectivity. Never invent these values. The TEP container model is a separate deployment and is not selected by the public small/medium/large size field.""",
    'SNRAware through Tyger TEP': """ADD SNRAWARE THROUGH TYGER TEP

Prerequisites: the Tyger CLI installed on this computer, your authorized CLI session for the service, and a deployed compatible SNRAware worker image/model. Obtain deployment settings from the TEP administrator. Registration does not install Tyger or log you in.

1. Add Resource: backend tyger, HTTPS service address and operation snraware. Apply to draft.
2. Add Auth: type tyger_cli_session and exactly the same HTTPS service address. Apply to draft. No token/password belongs in the form.
3. Add Binding: choose the Resource and Auth. Fill in:
  Executable: installed local Tyger CLI command/path.
  Container image / digest: administrator-provided compatible worker image; use an immutable digest when supplied.
  Model SHA-256: verified 64-character checkpoint hash for that deployment.
  Model path in container: absolute model path inside the worker image, not on this PC.
  Python in container: deployed Python interpreter path inside the image.
  Node pool (optional): administrator-assigned pool, or blank when no explicit pool is required.
  Requested CPUs: deployment allocation (form starts at 4).
  Timeout (seconds): maximum wait (form starts at 2700).
  Poll interval (seconds): status polling interval (form starts at 10).
  Local run-record root: writable local working directory outside OneDrive for payloads and job state. Keep incomplete run records; do not move them while a job is pending.
4. Enable, Apply to draft and Save catalogue. Return to the front panel and choose SNRAware (Tyger) with this binding.

Image, model hash and container paths come from deployment records, not from the public Maraca model installation. Numeric form defaults are starting values, not proof of a suitable deployment. An explicit processing request may upload MRI image data and use service compute. Follow your project's data-transfer authorization. A completed result can be reused; selection or opening Help submits nothing.""",
    'Local processing and BART': """LOCAL PROCESSING AND BART

Local Python: Add local defaults stages local_python + none Auth + a local binding for FFT/POCS. Save catalogue explicitly. To expose BM4D, first install the optional package in the processing environment and explicitly add bm4d to the local Resource operations. No package installation or detection is performed by this editor.

Local BART: install BART separately. Use local_bart / bart_cs, none Auth, installed executable, local temporary root outside OneDrive, threads and timeout. On Windows, supply the installed WSL distribution if required; blank means native. Obtain the working executable/distribution from your installation records.

SSH BART: use an ssh computer resource declaring bart_cs, server Host and your SSH Auth; select ssh_bart in the binding Tool / runtime. Binding requires remote BART executable, approved remote working root, local temporary root outside OneDrive, threads, timeout and GPU index when using GPU (blank selects CPU). Obtain the approved executable and device from the server administrator.

A BART binding does not imply SNRAware is installed. Under the same ssh computer resource, add ssh_snraware bindings for each installed model and declare snraware_public on the resource. Do not duplicate the computer. Legacy separate tool resources still load; merging is an explicit backed-up migration, never automatic on launch.""",
    'If a method or resource is missing': """TROUBLESHOOTING

Choice missing from the front panel?
1. Apply each edited form, then Save catalogue. Unsaved drafts do not count.
2. Confirm you opened Resources from that front panel and are editing the same local catalogue. Use Name/ID and the displayed catalogue path to check; opening an unrelated file does not configure the panel.
3. Check Resource, Auth and Binding are enabled. Check declared operation, backend, selected Resource/Auth references and model size match the method.
4. Return to the panel or Refresh GUI. Select the intended binding explicitly if a prior one was removed/disabled. There is no automatic alternate-server fallback.

Save rejected? Check the field named in the error. IDs must be unique; model hashes/commits must be complete; paths belong to the indicated machine. On a catalogue conflict, reload and reconcile rather than overwriting another writer's changes. Reload/Refresh guard unsaved edits; Help does not change them.

Processing fails even though configuration is accepted? Registration validates settings, not live access. Check VPN/network, SSH key/agent or Tyger CLI login, permissions, installed executable, source/model identity and approved GPU with the administrator. The manual SSH guidance can help with key setup. Do not create replacement jobs for an uncertain or pending Tyger run before reconciling its recorded job state.

Old maraca.json, snraware-maraca.json and tyger.json may provide installation settings, but do not register resources automatically. Another researcher's paths or successful tests do not prove this computer has access.

This Help window is offline, read-only guidance. It reads no credentials and performs no installs, saves, logins, connection checks or processing.""",
}


def show_setup_help(parent):
    """Open one nonmodal, scrollable guide without touching editor state."""
    import tkinter as tk
    from tkinter import ttk

    previous = getattr(parent, '_setup_help_window', None)
    if previous is not None and previous.winfo_exists():
        previous.deiconify()
        previous.lift()
        return previous
    window = tk.Toplevel(parent)
    parent._setup_help_window = window
    window.title('REDEEM | Resource setup help')
    window.geometry(f'{min(680, parent.winfo_screenwidth()-80)}x{min(540, parent.winfo_screenheight()-100)}')
    window.minsize(420, 320)
    window.transient(parent)
    window.columnconfigure(0, weight=1)
    window.rowconfigure(1, weight=1)
    topic = tk.StringVar(window, value=next(iter(TOPICS)))
    selector = ttk.Combobox(window, textvariable=topic, values=tuple(TOPICS), state='readonly')
    selector.grid(row=0, column=0, sticky='ew', padx=12, pady=10)
    body = ttk.Frame(window)
    body.grid(row=1, column=0, sticky='nsew', padx=12)
    body.columnconfigure(0, weight=1)
    body.rowconfigure(0, weight=1)
    text = tk.Text(body, wrap='word', padx=10, pady=10, font=('Segoe UI', 10))
    text.grid(row=0, column=0, sticky='nsew')
    scroll = ttk.Scrollbar(body, command=text.yview)
    scroll.grid(row=0, column=1, sticky='ns')
    text.configure(yscrollcommand=scroll.set)

    def update(*_):
        text.configure(state='normal')
        text.delete('1.0', 'end')
        text.insert('1.0', TOPICS[topic.get()])
        text.configure(state='disabled')
        text.yview_moveto(0)

    topic.trace_add('write', update)
    ttk.Button(window, text='Close', command=window.destroy).grid(row=2, column=0, sticky='e', padx=12, pady=10)
    window.bind('<Escape>', lambda event: window.destroy())
    window.help_topic = topic
    window.help_text = text
    update()
    return window
