"""Configurable SSH adapter for pinned public SNRAware TorchScript models."""
from dataclasses import dataclass, asdict
from pathlib import Path, PurePosixPath
import hashlib
import re
import shlex
import subprocess
import tempfile
import json
import os
import numpy as np
from ..contracts import ImageVolume, DenoisingPair, ProcessingResult
from ..execution.tyger import file_hash
from ..reconstruction import SshBartRuntime
from ..execution.control import ProcessingCancelled, check_cancel, run_cancellable
from ..execution.remote_control import session_command, stop_remote_session
from .snraware import _prepare_input, snraware_input_warning


@dataclass(frozen=True, kw_only=True)
class SshSnrawareRuntime:
    """Explicit SSH/model paths; no secrets, discovery, or implicit CPU fallback."""
    host: str
    launcher: str
    source: str
    source_commit: str
    model: str
    model_sha256: str
    remote_root: str
    model_name: str
    gpu_device: int = 1
    timeout_seconds: float = 1800
    identity_file: str | None = None

    def __post_init__(self):
        # Reuse the checked SSH host/options contract, not BART reconstruction.
        self._transport()
        for name in ('launcher','source','model','remote_root'):
            value=getattr(self,name);path=PurePosixPath(value)
            if not path.is_absolute() or str(path)=='/' or '..' in path.parts or any(c in value for c in '\n\r\0'):
                raise ValueError('Use absolute dedicated remote paths')
        if not re.fullmatch('[a-f0-9]{64}',self.model_sha256) or not re.fullmatch('[a-f0-9]{40}',self.source_commit):
            raise ValueError('Use pinned model SHA256 and source commit')
        if self.model_name not in ('small','medium','large'):
            raise ValueError('Unknown public SNRAware model')

    def _transport(self):
        return SshBartRuntime(host=self.host,remote_root=self.remote_root,gpu_device=self.gpu_device,
                              timeout_seconds=self.timeout_seconds,identity_file=self.identity_file)


def denoise_snraware_ssh(image: ImageVolume, *, runtime: SshSnrawareRuntime, allow_unverified_input: bool = False, cancel=None, progress=None) -> ProcessingResult:
    """Denoise a complex image, preserving its exact cast pair and supplied units.

    Calibration outside the reference route requires allow_unverified_input=True;
    the resulting warning is recorded, and no automatic rescaling is applied.

    Uses direct running_inference to propagate public inference errors.
    Transfer/check hashes and validate returned input, output and model identity.
    Temporary local/remote files are isolated; credentials use SSH key/agent.
    """
    check_cancel(cancel)
    notify=progress or (lambda message:None)
    notify('SNRAware SSH · preparing input')
    submitted=_prepare_input(image,allow_unverified_input=allow_unverified_input)
    transport=runtime._transport()
    def process(command):
        if cancel is None:return transport._process(command)
        return run_cancellable(command,cancel=cancel,timeout=runtime.timeout_seconds+30)
    def ssh(arguments):
        if cancel is None:return transport._ssh(arguments)
        return process(['ssh',*transport._options(),runtime.host,shlex.join(arguments)])
    worker=Path(__file__).with_name('public_worker.py')
    with tempfile.TemporaryDirectory(prefix='redeem-snraware-') as temporary:
        local=Path(temporary);remote=str(PurePosixPath(runtime.remote_root)/local.name)
        np.save(local/'input.npy',submitted,allow_pickle=False)
        payload_hash=file_hash(local/'input.npy');worker_hash=file_hash(worker)
        transport._ssh(['python3','-c','import os,sys; os.makedirs(sys.argv[1],exist_ok=True); os.mkdir(sys.argv[2],mode=0o700)',runtime.remote_root,remote])
        keep_remote=False;remote_running=False
        try:
            check_cancel(cancel)
            if cancel is not None:
                notify('SNRAware SSH · checking cancellation support')
                ssh(['sh','-c','command -v setsid >/dev/null'])
            notify('SNRAware SSH · uploading input')
            process(['scp',*transport._options(),str(local/'input.npy'),str(worker),runtime.host+':'+remote+'/'])
            check='import hashlib,sys; assert hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest()==sys.argv[2]'
            ssh(['python3','-c',check,remote+'/public_worker.py',worker_hash])
            command=['env',f'CUDA_VISIBLE_DEVICES={runtime.gpu_device}',runtime.launcher,remote+'/public_worker.py',
                '--input',remote+'/input.npy','--output',remote+'/output.npz','--model',runtime.model,
                '--model-sha256',runtime.model_sha256,'--source',runtime.source,
                '--commit',runtime.source_commit,'--input-sha256',payload_hash]
            check_cancel(cancel)
            notify('SNRAware SSH · filtering on server')
            remote_running=True
            ssh(session_command(command,remote) if cancel is not None else command)
            remote_running=False
            check_cancel(cancel)
            notify('SNRAware SSH · downloading output')
            remote_hash=ssh(['sha256sum',remote+'/output.npz'])['stdout'].split()[0]
            process(['scp',*transport._options(),runtime.host+':'+remote+'/output.npz',str(local/'output.npz')])
            if file_hash(local/'output.npz')!=remote_hash:raise ValueError('Downloaded output hash mismatch')
            with np.load(local/'output.npz',allow_pickle=False) as bundle:
                returned=bundle['returned_original'];output=bundle['denoised']
                metadata=json.loads(bundle['metadata_json'].item())
            if returned.dtype!=submitted.dtype or returned.shape!=submitted.shape or not np.array_equal(returned,submitted):
                raise ValueError('Returned input differs from submitted image')
            if output.dtype!=np.complex64 or output.shape!=submitted.shape or not np.isfinite(output).all():
                raise ValueError('Invalid public SNRAware output')
            expected={'model_sha256':runtime.model_sha256,'source_commit':runtime.source_commit,
                'input_payload_sha256':payload_hash,'cutout':[64,64,16],'overlap':[16,16,8],
                'batch_size':1,'g_factor':'unity','scaling_factor':1.}
            if any(metadata.get(k)!=v for k,v in expected.items()):raise ValueError('Worker settings mismatch')
        except Exception as error:
            if remote_running and cancel is not None:
                notify('SNRAware SSH · stopping owned remote session')
                try:confirmed=stop_remote_session(transport,remote)
                except Exception:confirmed=False
                if not confirmed:
                    keep_remote=True
                    if isinstance(error,ProcessingCancelled):
                        raise ProcessingCancelled('Stopped locally; remote cancellation unconfirmed. Private remote workspace retained: '+remote,remote_uncertain=True) from error
                    raise RuntimeError('Remote failure; stopping the remote session could not be confirmed. Workspace retained: '+remote) from error
            raise
        finally:
            if not keep_remote:
                cleanup=['python3','-c','import os,sys; p=sys.argv[1]; [(os.unlink(p+"/"+n) if os.path.exists(p+"/"+n) else None) for n in ("input.npy","public_worker.py","output.npz","pid")]; os.rmdir(p)',remote]
                if cancel is None:transport._ssh(cleanup)
                else:
                    try:
                        run_cancellable(['ssh',*transport._options(),runtime.host,shlex.join(cleanup)],cancel=None,timeout=20)
                    except Exception as error:
                        if cancel.is_set():raise ProcessingCancelled('Denoising stopped; remote temporary files could not be removed: '+remote) from error
                        raise
    check_cancel(cancel)
    record={'method':'snraware_public','label':f'SNRAware {runtime.model_name} · Maraca GPU',
            'runtime':asdict(runtime),'worker_sha256':worker_hash,'worker':metadata,
            'execution':{'backend':'SSH GPU','host':runtime.host,'gpu_device':runtime.gpu_device}}
    warning=snraware_input_warning(image)
    if warning:record['input_warning']=warning
    pair=DenoisingPair(input_image=ImageVolume(data=submitted,units=image.units,geometry=image.geometry,metadata=image.metadata),
        output_image=ImageVolume(data=output,units=image.units,geometry=image.geometry,metadata={'denoising':record}))
    return ProcessingResult(non_denoised=image,denoising_pair=pair,provenance={'denoising':record})
