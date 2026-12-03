"""Remote-only pinned public SNRAware inference. Failure never returns input as output."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    for name in ('input','output','model','model-sha256','source','commit','input-sha256'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    if subprocess.check_output(['git','-C',args.source,'rev-parse','HEAD'],text=True).strip()!=args.commit:
        raise ValueError('Public source revision mismatch')
    if subprocess.check_output(['git','-C',args.source,'status','--porcelain'],text=True).strip():
        raise ValueError('Public source worktree is modified')
    if digest(args.model)!=args.model_sha256 or digest(args.input)!=args.input_sha256:
        raise ValueError('Input/model hash mismatch')
    import torch
    from snraware.projects.mri.denoising.inference import running_inference
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU fallback')
    torch.set_num_threads(2)
    original=np.load(args.input,allow_pickle=False)
    if original.dtype!=np.complex64 or original.ndim!=3 or not np.isfinite(original).all():
        raise ValueError('Expected finite complex64 zyx input')
    channels=np.stack((original.real,original.imag,np.ones(original.shape,np.float32)))
    model=torch.jit.load(args.model,map_location='cpu').eval().to('cuda:0')
    with torch.inference_mode():
        predicted=np.asarray(running_inference(model=model,image=channels,cutout=(64,64,16),
            overlap=(16,16,8),batch_size=1,device=torch.device('cuda:0'),verbose=False))
    if predicted.shape!=(2,*original.shape) or not np.isfinite(predicted).all():
        raise ValueError('Invalid public SNRAware prediction')
    output=np.asarray(predicted[0]+1j*predicted[1],dtype=np.complex64)
    record={'model_sha256':args.model_sha256,'source_commit':args.commit,
            'input_payload_sha256':args.input_sha256,'cutout':[64,64,16],
            'overlap':[16,16,8],'batch_size':1,'g_factor':'unity','scaling_factor':1.,
            'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0)}
    np.savez_compressed(args.output,returned_original=original,denoised=output,
                        metadata_json=json.dumps(record))

if __name__=='__main__':main()
