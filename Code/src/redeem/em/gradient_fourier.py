"""Finite native Fourier synthesis; direct reference or controlled type-2 NUFFT."""
import numpy as np
from ..reconstruction.fft import centered_transform


def _direct(coeff,modes,positions):
    values=np.empty(len(positions),complex)
    for i,p in enumerate(positions):
        factors=[np.exp(2j*np.pi*k*s) for k,s in zip(modes,p)]
        values[i]=np.einsum('i,j,k,ijk->',*factors,coeff,optimize=True)/np.sqrt(coeff.size)
    return values


def synthesize(image,encoding,positions,*,backend,eps):
    if backend not in ('auto','direct','finufft'):raise ValueError('fourier_backend must be auto, direct or finufft')
    if not np.isfinite(eps) or not 1e-14<=eps<=1e-3:raise ValueError('fourier_eps must be between 1e-14 and 1e-3')
    modes=encoding.modes_cycles_per_m
    modulation=np.ones(image.shape,complex)
    for d,(n,k) in enumerate(zip(image.shape,modes)):
        dk=(k[-1]-k[0])/(n-1);s=(np.arange(n)-n//2)/(n*dk)
        shape=[1,1,1];shape[d]=n
        modulation*=np.exp(-2j*np.pi*k[n//2]*s).reshape(shape)
    coeff=centered_transform(image*modulation)
    # _direct uses actual native offsets; coeff is in centered integer order.
    relative=tuple(k-k[len(k)//2] for k in modes)
    carriers=np.array([k[len(k)//2] for k in modes])
    count=image.size*len(positions)
    if backend=='auto':backend='direct' if count<=2_000_000 else 'finufft'
    if backend=='direct':
        if count>50_000_000:raise ValueError('Direct finite Fourier synthesis is too large; use optional finufft backend')
        output=_direct(coeff,relative,positions)
        version=np.__version__
    else:
        try:import finufft
        except ImportError as error:raise ImportError('Large gradient correction requires optional finufft==2.4.1; install the gradient backend or request a small direct reference') from error
        angles=[np.ascontiguousarray(2*np.pi*((k[-1]-k[0])/(len(k)-1))*positions[:,d]) for d,k in enumerate(modes)]
        output=finufft.nufft3d2(*angles,np.ascontiguousarray(coeff),eps=eps,isign=1,modeord=0,nthreads=1)/np.sqrt(coeff.size)
        version=finufft.__version__
    output*=np.exp(2j*np.pi*(positions@carriers))
    sample=np.unique(np.linspace(0,len(positions)-1,min(len(positions),16),dtype=int))
    reference=_direct(coeff,relative,positions[sample])*np.exp(2j*np.pi*(positions[sample]@carriers))
    bound=float(np.sum(abs(coeff))/np.sqrt(coeff.size))
    error=float(np.max(abs(output[sample]-reference))/max(bound,np.finfo(float).tiny))
    if error>max(1e-10,100*eps):raise ValueError('Finite Fourier literal-sum check failed')
    return output,{'backend':backend,'version':version,'requested_eps':float(eps),
        'literal_check_count':len(sample),'literal_max_error_over_coefficient_l1_bound':error,
        'normalization':'centered unitary; demodulate native carriers before FFT, restore them after synthesis',
        'query_count':len(positions),'computational_zero_fill_does_not_extend_prior_validity':True}
