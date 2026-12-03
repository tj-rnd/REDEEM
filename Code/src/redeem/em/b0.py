"""Headless B0 processing migrated from the released Desktop calculation.

No setup file loader, Qt, storage, cache alias, session or export is imported.
"""
from dataclasses import dataclass, asdict
from collections.abc import Mapping, Callable
from types import MappingProxyType
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import hashlib

import numpy as np

from ..contracts import ImageGeometry
from ..reconstruction.fft import centered_transform
from .contracts import EMInput
from .validation import validate_em_input
from .conjugate_phase import CartesianEncoding, cartesian_cp

B0_PROCESSING_IDENTITY = 'redeem.b0.cartesian_cp.v1'
B0_LEGACY_DESKTOP_IDENTITIES = (MappingProxyType({
    'adapter_sha256':'98c90af204e6873d0e5f7729731ac3599260f6a3fc55e0b29df0a36b29b9306d',
    'engine_sha256':'9f74540181f6ea2fe44537dde6fa9cd1af93ca2a448f87f96a1a3f2022bb5ee4',
}),)


def _hash(array):
    a=np.ascontiguousarray(array)
    h=hashlib.sha256(str((a.shape,a.dtype.str)).encode());h.update(memoryview(a).cast('B'));return h.hexdigest()


def b0_processing_identity() -> dict:
    """Current software/runtime identity, separate from semantic compatibility.

    Legacy identities are eligibility evidence only; callers still verify every
    source/setup/request/payload before adopting a pre-migration result.
    """
    try:scipy=version('scipy')
    except PackageNotFoundError:scipy=None
    module=Path(__file__);root=module.parent.parent
    dependencies={'b0.py':module,'conjugate_phase.py':module.with_name('conjugate_phase.py'),
                  'em/contracts.py':module.with_name('contracts.py'),
                  'em/validation.py':module.with_name('validation.py'),
                  'contracts.py':root/'contracts.py','reconstruction/fft.py':root/'reconstruction'/'fft.py'}
    return {'id':B0_PROCESSING_IDENTITY,'numpy':np.__version__,'scipy':scipy,
            'implementation_sha256':{name:hashlib.sha256(path.read_bytes()).hexdigest()
                                     for name,path in dependencies.items()}}


def _registered_field(bundle):
    field=bundle.field_map
    image_affine=bundle.image.geometry.affine_xyz_to_world_mm
    field_affine=field.geometry.affine_xyz_to_world_mm
    shape=bundle.image.data.shape
    if shape==field.values.shape and np.array_equal(image_affine,field_affine):
        return np.where(field.valid_mask,field.values,np.nan),field.valid_mask
    try:from scipy.interpolate import RegularGridInterpolator
    except ImportError as error:
        raise ImportError('B0 field registration requires the optional CORE b0 extra (SciPy).') from error
    transform=np.linalg.solve(field_affine,image_affine)
    axes=tuple(np.arange(n) for n in field.values.shape)
    samples=np.where(field.valid_mask,field.values,0)
    values_at=RegularGridInterpolator(axes,samples,bounds_error=False,fill_value=0)
    support_at=RegularGridInterpolator(axes,field.valid_mask.astype(float),bounds_error=False,fill_value=0)
    values=np.empty(shape);valid=np.empty(shape,dtype=bool)
    y,x=np.indices(shape[1:],dtype=float)
    xy=np.vstack((x.ravel(),y.ravel()))
    base=transform[:3,:2]@xy+transform[:3,3,None]
    for z in range(shape[0]):
        points=(base+transform[:3,2,None]*z)[::-1].T
        # Released policy: only nonzero interpolation weights require support.
        valid[z]=(support_at(points)>=1-1e-12).reshape(shape[1:])
        values[z]=values_at(points).reshape(shape[1:])
    return np.where(valid,values,np.nan),valid


def register_b0_field(bundle: EMInput) -> tuple[np.ndarray,np.ndarray]:
    """Validate and sample the supplied map on the native image grid.

    Return read-only Hz values (NaN at uncovered samples) and explicit coverage.
    No extrapolation or invalid-to-zero scientific field is returned. Zero-Hz
    measured nodes remain valid. Registration declarations are not physical proof.
    """
    report=validate_em_input(bundle);report.raise_for_errors()
    field,valid=_registered_field(bundle)
    field=np.array(field,copy=True);valid=np.array(valid,copy=True)
    field.setflags(write=False);valid.setflags(write=False)
    return field,valid


@dataclass(frozen=True,eq=False,kw_only=True)
class B0CorrectionResult:
    """Masked complex B0 result, preserving native geometry and amplitude units.

    valid_mask describes registered field coverage, not acquired support, output
    FoV membership or proven geometry. No Jacobian intensity compensation occurs.
    """
    corrected: np.ndarray
    field_hz: np.ndarray
    valid_mask: np.ndarray
    displacement_m: np.ndarray
    geometry: ImageGeometry
    units: str
    qc: Mapping
    provenance: Mapping

    def __post_init__(self):
        corrected=np.asarray(self.corrected);valid=np.asarray(self.valid_mask)
        if corrected.ndim!=3 or corrected.dtype.kind!='c' or valid.dtype!=np.bool_ or valid.shape!=corrected.shape:
            raise ValueError('B0 result requires complex ZYX data and matching boolean coverage')
        for name in ('field_hz','displacement_m'):
            a=np.asarray(getattr(self,name))
            if a.shape!=corrected.shape or a.dtype.kind!='f' or not np.isfinite(a[valid]).all() or not np.isnan(a[~valid]).all():
                raise ValueError('B0 field/displacement must match coverage and use NaN at gaps')
        if not valid.any() or not np.isfinite(corrected[valid]).all() or not np.isnan(corrected[~valid]).all():
            raise ValueError('B0 corrected values and coverage disagree')
        if not isinstance(self.geometry,ImageGeometry) or not isinstance(self.units,str) or not self.units:
            raise ValueError('B0 result requires geometry and amplitude units')
        for name in ('corrected','field_hz','valid_mask','displacement_m'):
            a=np.array(getattr(self,name),copy=True);a.setflags(write=False);object.__setattr__(self,name,a)
        object.__setattr__(self,'qc',MappingProxyType(dict(self.qc)))
        object.__setattr__(self,'provenance',MappingProxyType(dict(self.provenance)))


def correct_b0_distortion(bundle: EMInput, *, batch_lines: int = 16,
                          progress: Callable[[str],None] | None = None) -> B0CorrectionResult:
    """Run the released separable Cartesian B0 CP calculation without Desktop.

    Canonical EMInput validation remains mandatory. Preserve signed echo-relative
    times/Hz, full working grid, complex phase/scale and original measured mask.
    Missing field samples have zero displacement only during computation; the
    scientific output is NaN there. Combined zero-offset extension is an explicit
    caller policy, not silently returned as supported B0 correction.
    """
    report=validate_em_input(bundle);report.raise_for_errors()
    if bundle.image.metadata.get('real_only'):raise ValueError('B0 correction needs the complex image, including phase.')
    if type(batch_lines) is not int or batch_lines<1:raise ValueError('batch_lines must be a positive integer')
    if progress is not None and not callable(progress):raise TypeError('progress must be callable')
    notify=progress or (lambda _:None)
    notify('Registering B0 field map…')
    field,valid=_registered_field(bundle)
    if not valid.any():raise ValueError('The field map does not cover any image voxels after registration.')
    notify('Applying B0 conjugate-phase correction…')
    k=bundle.encoding.k_axes_cycles_per_m
    dt=np.diff(bundle.encoding.effective_readout_times_s).mean()
    displacement_m=np.where(valid,field,0)*dt/(k[-1][1]-k[-1][0])
    image_data=bundle.image.data
    spacing_m=np.linalg.norm(bundle.image.geometry.affine_xyz_to_world_mm[:3,:3],axis=0)[::-1]*.001
    positions=tuple((np.arange(n)-n//2)*step for n,step in zip(image_data.shape,spacing_m))
    encoding=CartesianEncoding(positions,k)
    signal=centered_transform(image_data)*np.sqrt(image_data.size)
    corrected=cartesian_cp(signal,encoding,displacement_m,batch_lines=batch_lines)
    corrected=np.where(valid,corrected,np.nan+1j*np.nan)
    field=np.where(valid,field,np.nan)
    qc={'method':'B0 conjugate phase preview',
        'coverage':float(valid.mean()),'coverage_by_slice':valid.mean(axis=(1,2)).tolist(),
        'field_range_hz':[float(field[valid].min()),float(field[valid].max())],
        'max_displacement_mm':float(np.max(np.abs(displacement_m[valid]))*1000),
        'validation':dict(report.summary),'warnings':[asdict(issue) for issue in report.warnings]}
    provenance={'processing':b0_processing_identity(),'batch_lines':batch_lines,
        'image_source_id':bundle.image_source_id,'field_source_id':bundle.field_map.source_id,
        'encoding_source_id':bundle.encoding.source_id,'input_sha256':_hash(image_data),
        'field_values_sha256':_hash(bundle.field_map.values),'field_valid_sha256':_hash(bundle.field_map.valid_mask),
        'registered_field_sha256':_hash(field),'coverage_sha256':_hash(valid),
        'image_affine_xyz_to_world_mm':bundle.image.geometry.affine_xyz_to_world_mm.tolist(),
        'field_affine_xyz_to_world_mm':bundle.field_map.geometry.affine_xyz_to_world_mm.tolist(),
        'units':bundle.image.units,'world_frame':bundle.image.geometry.world_frame,
        'effective_readout_times_s':bundle.encoding.effective_readout_times_s.tolist(),
        'k_axes_cycles_per_m':[a.tolist() for a in k],
        'readout_direction_world':bundle.encoding.readout_direction_world.tolist(),
        'fourier_origin_world_mm':bundle.encoding.fourier_origin_world_mm.tolist(),
        'reference_frame_id':bundle.image_reference_frame_id,'frequency_reference_id':bundle.image_frequency_reference_id,
        'registration_evidence':bundle.registration_evidence,'input_provenance':dict(bundle.provenance),
        'measured_mask_sha256':_hash(bundle.measured_mask_zy) if bundle.measured_mask_zy is not None else None,
        'support_source':bundle.support_source,'measured_mask_reapplied':False,
        'interpolation':'released trilinear RGI; support weight >= 1-1e-12; no extrapolation',
        'fourier':'centered unitary input FFT times sqrt(N); positive CP sum divided by N',
        'missing_field':'zero offset only internally; scientific complex/field/displacement NaN at gaps',
        'periodic_series':'finite CP evaluation, not an output FoV or fold assessment',
        'jacobian_compensation':False,'normalization_undo':False,'correction_state':'B0_corrected',
        'physical_geometry_validated':False}
    return B0CorrectionResult(corrected=corrected,field_hz=field,valid_mask=valid,
        displacement_m=np.where(valid,displacement_m,np.nan),geometry=bundle.image.geometry,
        units=bundle.image.units,qc=qc,provenance=provenance)
