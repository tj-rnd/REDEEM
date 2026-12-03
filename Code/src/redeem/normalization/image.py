"""Empirical completed-image ROI scaling, also used for BART PICS in the GUI.

No claim of measured noise calibration or validated nonlinear noise propagation
is made by this utility. FFT/POCS retain their measured-noise calibration route.
"""

import numpy as np

from ..analysis.background import BackgroundROI, background_statistics
from ..contracts import ImageVolume


def normalize_image(image: ImageVolume, roi: BackgroundROI, *, pool_volume: bool = False) -> ImageVolume:
    """Divide by pooled real/imag background component SD; preserve image means.

    This is an ROI-derived scalar, not validated propagation through a nonlinear
    reconstruction or a spatial noise map. The calibration ROI is not an
    independent check. No profile correction, Gaussian filter or demeaning.
    """
    if not isinstance(image,ImageVolume) or image.representation!='complex':
        raise ValueError('ROI SNR scaling currently requires a complex image')
    qc=background_statistics(image,roi,pool_volume=pool_volume)
    if qc.status!='available':
        raise ValueError(qc.reason)
    sigma=float(np.sqrt((qc.values['real_sd']**2+qc.values['imag_sd']**2)/2))
    if not np.isfinite(sigma) or sigma<=0:
        raise ValueError('Background ROI must have positive finite component variance')
    record={'method':'background_roi_component_sd','sigma_image':sigma,
        'roi':roi.record(),'pool_volume':pool_volume,'filtering':None,'demeaning':False,
        'profile_correction':False,'calibration_roi_is_independent_check':False,
        'warning':'ROI-scaled: representative signal-free, spatially uniform background is assumed; nonlinear reconstruction noise may be signal-dependent',
        'scale_statistics':dict(qc.values)}
    return ImageVolume(data=image.data/sigma,units='SNR',geometry=image.geometry,
                       metadata={**image.metadata,'normalization':record})
