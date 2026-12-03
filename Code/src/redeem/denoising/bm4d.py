"""Optional full-volume component-wise BM4D; no GUI or calibration inference."""
from importlib.metadata import version
import numpy as np
from ..contracts import ImageVolume, DenoisingPair, ProcessingResult


def denoise_bm4d(image: ImageVolume, *, sigma_real: float, sigma_imag: float,
                 threads: int = 4, progress=None) -> ProcessingResult:
    """Filter signed real/imag independently using bm4d 4.2.5 LC, both stages.

    Explicit sigmas use input brightness/SNR units; zero skips that component.
    Internal positive amplitude scaling is reversed. No resampling or clipping.
    """
    if not isinstance(image, ImageVolume) or image.representation != 'complex':
        raise ValueError('BM4D adapter requires a complex ImageVolume')
    sigmas = (float(sigma_real), float(sigma_imag))
    if any(not np.isfinite(s) or s < 0 for s in sigmas) or type(threads) is not int or threads < 1:
        raise ValueError('Use finite nonnegative component sigmas and positive integer threads')
    notify=progress or (lambda message:None)
    notify('BM4D · loading filter')
    import bm4d
    package = version('bm4d')
    if package != '4.2.5':
        raise ValueError('This adapter requires bm4d 4.2.5')
    profile = bm4d.profiles.BM4DProfileLC()
    profile.num_threads = threads
    profile.split_block_extraction = (False, False, True)
    profile.print_info = False
    output = np.empty(image.data.shape, dtype=np.complex64)
    for index,(component, sigma) in enumerate(zip(('real', 'imag'), sigmas),1):
        notify(f'BM4D · {component} component ({index}/2)' if sigma else f'BM4D · skipping {component} (zero noise SD)')
        values = np.asarray(getattr(image.data, component), dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError('Input out of float32 range')
        scale = max(float(np.max(abs(values))), sigma, np.finfo(np.float32).tiny)
        filtered = (bm4d.bm4d(values/scale, sigma/scale, profile=profile,
                    stage_arg=bm4d.BM4DStages.ALL_STAGES)*scale) if sigma else values.copy()
        if filtered.shape != values.shape or not np.isfinite(filtered).all():
            raise ValueError('Invalid BM4D output')
        if sigma and np.ptp(values)>0 and np.ptp(filtered)==0:
            raise ValueError('BM4D returned a constant volume; possible native allocation failure')
        getattr(output, component)[:] = filtered
    notify('BM4D · filtering complete')
    record = {'method':'bm4d', 'label':'BM4D · local CPU', 'package_version':package,
              'profile':'lc', 'stages':'all', 'sigma_real':sigmas[0], 'sigma_imag':sigmas[1],
              'threads':threads, 'axis_order':'zyx', 'execution':{'backend':'local CPU'},
              'procedure':'independent signed real/imag; amplitude scaling reversed'}
    pair = DenoisingPair(input_image=image, output_image=ImageVolume(data=output, units=image.units,
                         geometry=image.geometry, metadata={'denoising':record}))
    return ProcessingResult(non_denoised=image, denoising_pair=pair, provenance={'denoising':record})
