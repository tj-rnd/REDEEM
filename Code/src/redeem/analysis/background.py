"""Background ROI proposal and pooled complex/magnitude statistics."""

from dataclasses import dataclass

import numpy as np

from ..contracts import ImageVolume, QCRecord


@dataclass(frozen=True)
class BackgroundROI:
    """Rectangle [x0,y0,x1,y1], exclusive upper bounds, zero-based slice.

    Automatic regions are candidates, not certified signal-free background.
    """
    slice_index: int
    xyxy: tuple[int, int, int, int]
    origin: str = 'manual'

    def __post_init__(self):
        if type(self.slice_index) is not int or self.slice_index < 0:
            raise ValueError('ROI slice must be a nonnegative integer')
        if (not isinstance(self.xyxy, tuple) or len(self.xyxy) != 4 or
                any(type(v) is not int or v < 0 for v in self.xyxy) or
                self.xyxy[2] <= self.xyxy[0] or self.xyxy[3] <= self.xyxy[1]):
            raise ValueError('ROI must have increasing integer [x0,y0,x1,y1] bounds')
        if self.origin not in ('manual', 'automatic_candidate'):
            raise ValueError('ROI origin must be manual or automatic_candidate')

    def record(self):
        return {'slice_index': self.slice_index, 'xyxy': list(self.xyxy), 'origin': self.origin}


def _validate(image, roi):
    if not isinstance(image, ImageVolume) or not isinstance(roi, BackgroundROI):
        raise TypeError('Expected ImageVolume and BackgroundROI')
    z,y,x=image.data.shape
    if roi.slice_index >= z or roi.xyxy[2] > x or roi.xyxy[3] > y:
        raise ValueError('ROI lies outside the image')


def select_background_roi(image: ImageVolume, slice_index: int) -> BackgroundROI:
    """Propose the lowest-median border patch, independently of reference moments.

    Tests a fixed grid of eight perimeter patches, size about 1/8 per dimension
    (at least 8 pixels). No target mean/SD, noise scale, smoothing or image change
    enters selection. Low-signal selection may bias noise statistics; inspection
    is required and candidates can contain anatomy, aliases or other artifacts.
    """
    if not isinstance(image, ImageVolume):
        raise TypeError('Automatic ROI requires ImageVolume')
    z,y,x=image.data.shape
    if type(slice_index) is not int or not 0 <= slice_index < z or min(y,x)<16:
        raise ValueError('Select a valid slice with at least 16x16 pixels for automatic ROI')
    h,w=max(8,y//8),max(8,x//8)
    xs,ys=(0,(x-w)//2,x-w),(0,(y-h)//2,y-h)
    candidates=[(xx,yy,xx+w,yy+h) for iy,yy in enumerate(ys) for ix,xx in enumerate(xs)
                if ix in (0,2) or iy in (0,2)]
    plane=abs(image.data[slice_index])
    box=min(candidates,key=lambda b:float(np.median(plane[b[1]:b[3],b[0]:b[2]])))
    return BackgroundROI(slice_index,box,'automatic_candidate')


def background_statistics(image: ImageVolume, roi: BackgroundROI, *, pool_volume: bool = False) -> QCRecord:
    """Compute moments from the exact ROI voxels; sample SD uses ddof=1.

    pool_volume uses the same rectangle across all slices. No mean subtraction
    or rescaling of scientific data is performed. Reference Rayleigh values
    apply only to signal-free magnitude of circular complex unit-component noise.
    """
    _validate(image,roi)
    if type(pool_volume) is not bool:
        raise TypeError('pool_volume must be bool')
    x0,y0,x1,y1=roi.xyxy
    selection=slice(None) if pool_volume else slice(roi.slice_index,roi.slice_index+1)
    values=image.data[selection,y0:y1,x0:x1].ravel()
    if values.size<2:
        return QCRecord(status='undefined',reason='At least two ROI voxels are required for sample SD')
    result={'roi':roi.record(),'scope':'whole_volume' if pool_volume else 'current_slice',
        'n_voxels':int(values.size),'units':image.units,
        'real_mean':float(values.real.mean()),'real_sd':float(values.real.std(ddof=1)),
        'imag_mean':float(values.imag.mean()),'imag_sd':float(values.imag.std(ddof=1)),
        'magnitude_mean':float(abs(values).mean()),'magnitude_sd':float(abs(values).std(ddof=1)),
        'magnitude_reference_mean':float(np.sqrt(np.pi/2)),
        'magnitude_reference_sd':float(np.sqrt((4-np.pi)/2)),
        'reference_applicable_units':image.units=='SNR' and image.representation=='complex',
        'warning':'Signal-free background and circular unit-component noise are assumptions; agreement is not scientific acceptance'}
    if roi.origin=='automatic_candidate':
        result['selection_warning']='Lowest-median border proposal requires inspection; selection may bias measured noise moments'
    return QCRecord(status='available',values=result)


def background_histograms(image: ImageVolume, roi: BackgroundROI, *, pool_volume: bool = False,
                          bins: int = 64, include_unit_noise_reference: bool = False) -> QCRecord:
    """Numeric ROI histograms for scripts/export/any GUI; no plotting dependency.

    Counts, bin edges, moments and optional unit-noise expected bin counts use
    exactly the same selected voxels. Expected counts use the reference PDF at
    bin centres. For complex images in reference-scaled units, set
    include_unit_noise_reference=True to request the same ideal comparison
    as for SNR units. The curves are a diagnostic overlay.
    """
    if type(bins) is not int or bins < 2:
        raise ValueError('Histogram bins must be an integer >= 2')
    if type(include_unit_noise_reference) is not bool:
        raise TypeError('include_unit_noise_reference must be bool')
    stats=background_statistics(image,roi,pool_volume=pool_volume)
    if stats.status!='available':return stats
    show_reference = stats.values['reference_applicable_units'] or (
        include_unit_noise_reference and image.representation == 'complex'
    )
    x0,y0,x1,y1=roi.xyxy
    selection=slice(None) if pool_volume else slice(roi.slice_index,roi.slice_index+1)
    values=image.data[selection,y0:y1,x0:x1].ravel()
    histograms={}
    for name,data in (('real',values.real),('imaginary',values.imag),('magnitude',abs(values))):
        counts,edges=np.histogram(data,bins=bins)
        centers=(edges[:-1]+edges[1:])/2
        expected=None
        if show_reference:
            pdf=(np.where(centers>=0,centers*np.exp(-centers**2/2),0) if name=='magnitude' else
                 np.exp(-centers**2/2)/np.sqrt(2*np.pi))
            expected=(pdf*values.size*np.diff(edges)).tolist()
        histograms[name]={'counts':counts.tolist(),'edges':edges.tolist(),
            'expected_unit_noise_counts':expected,'mean':float(data.mean()),'sd':float(data.std(ddof=1))}
    return QCRecord(status='available',values={**stats.values,'histograms':histograms})
