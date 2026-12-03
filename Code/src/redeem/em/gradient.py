"""Coupled gradient-coordinate pullback on a declared full native Cartesian grid.

Arrays remain ZYX. Scanner and map coordinates are mm; native modes cycles/m.
No file loading, tuning, GUI, B0 correction or display fallback is performed.
"""
from dataclasses import dataclass, field
from collections.abc import Mapping, Iterable, Callable
from types import MappingProxyType
import hashlib
import numpy as np


def _readonly(value, dtype=None):
    a=np.array(value,dtype=dtype,copy=True);a.setflags(write=False);return a


def _affine(value, name, rigid=False):
    a=np.asarray(value,dtype=float)
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.array_equal(a[3],[0,0,0,1]):
        raise ValueError(name+' must be a finite homogeneous 4x4 affine')
    if abs(np.linalg.det(a[:3,:3]))<1e-12:raise ValueError(name+' must be invertible')
    if rigid and not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),rtol=0,atol=1e-10):
        raise ValueError(name+' must be rigid (signed orthogonal rotation/reflection)')
    return _readonly(a)


def _vector(value,name):
    a=np.asarray(value,dtype=float)
    if a.shape!=(3,) or not np.isfinite(a).all():raise ValueError(name+' must be finite XYZ')
    return _readonly(a)


@dataclass(frozen=True,eq=False,kw_only=True)
class GradientEncoding:
    """Native array order, actual signed uniform modes and scanner geometry.

    affine maps index xyz=(readout,phase,partition) into scanner XYZ in mm.
    Its signed spacings and encoded shift must match the centered native mode
    lattice; initial scope excludes oblique/scanner-nonseparable encodings.
    fully_sampled declares acquisition support. If False, the caller must
    declare reconstructed_on_native_grid for a complete complex image in
    the declared native Fourier basis. Neither flag is inferred from zeros.
    """
    shape_zyx: tuple[int,int,int]
    modes_cycles_per_m: tuple[np.ndarray,np.ndarray,np.ndarray]
    scanner_axis_for_native: tuple[int,int,int]
    image_to_scanner_mm: np.ndarray
    scanner_to_encoded_shift_mm: np.ndarray
    fully_sampled: bool
    reconstructed_on_native_grid: bool = False

    def __post_init__(self):
        if (not isinstance(self.shape_zyx,tuple) or len(self.shape_zyx)!=3 or
                any(type(n) is not int or n<2 for n in self.shape_zyx)):
            raise ValueError('shape_zyx requires three native dimensions of at least two')
        if type(self.fully_sampled) is not bool or type(self.reconstructed_on_native_grid) is not bool:
            raise ValueError('fully_sampled and reconstructed_on_native_grid must be bool')
        if not (self.fully_sampled or self.reconstructed_on_native_grid):
            raise ValueError('Gradient correction requires a fully sampled Cartesian acquisition '
                             'or a declared complete complex reconstruction on its native grid')
        if (not isinstance(self.scanner_axis_for_native,tuple) or
                any(type(a) is not int for a in self.scanner_axis_for_native) or
                sorted(self.scanner_axis_for_native)!=[0,1,2]):
            raise ValueError('scanner_axis_for_native must be a permutation of scanner XYZ')
        if not isinstance(self.modes_cycles_per_m,tuple) or len(self.modes_cycles_per_m)!=3:
            raise ValueError('Provide three actual signed native mode vectors')
        modes=[];expected=np.eye(4);expected[:3,:3]=0
        shift=_vector(self.scanner_to_encoded_shift_mm,'scanner_to_encoded_shift_mm')
        expected[:3,3]=-shift
        for d,(values,n,axis) in enumerate(zip(self.modes_cycles_per_m,self.shape_zyx,self.scanner_axis_for_native)):
            raw=np.asarray(values)
            if raw.dtype.kind not in 'fiu' or raw.shape!=(n,) or not np.isfinite(raw).all():
                raise ValueError('Each mode vector must be finite, real and match its native dimension')
            k=np.asarray(raw,dtype=float);step=(k[-1]-k[0])/(n-1)
            tolerance=64*np.finfo(float).eps*max(float(np.max(abs(k))),abs(step),1.)
            if step==0 or np.max(abs(np.diff(k)-step))>tolerance:
                raise ValueError('Native modes must be uniformly ordered with nonzero signed increment')
            spacing=1000/(n*step)
            expected[axis,2-d]=spacing
            expected[axis,3]-=(n//2)*spacing
            modes.append(_readonly(k))
        affine=_affine(self.image_to_scanner_mm,'image_to_scanner_mm')
        if not np.allclose(affine,expected,rtol=1e-7,atol=1e-6):
            raise ValueError('Image affine/shift do not match the actual signed native mode lattice')
        object.__setattr__(self,'modes_cycles_per_m',tuple(modes))
        object.__setattr__(self,'image_to_scanner_mm',affine)
        object.__setattr__(self,'scanner_to_encoded_shift_mm',shift)


@dataclass(frozen=True,eq=False,kw_only=True)
class GradientProfile:
    """Normalized center-relative scalar coordinate f, in mm on a map ZYX grid.

    scanner_to_map_mm is applied to scanner (r-center), NOT to absolute r.
    Normalizing raw longitudinal fields by signed slope/intercept is caller work.
    All eight nodes of the selected trilinear cell must be valid for value and
    analytic derivative support. No extrapolation or invalid-to-zero substitution.
    """
    encoded_coordinate_mm: np.ndarray
    valid_mask: np.ndarray
    grid_affine_mm: np.ndarray
    scanner_to_map_mm: np.ndarray
    source_id: str = 'caller_supplied'
    provenance: Mapping = field(default_factory=dict)

    def __post_init__(self):
        raw=np.asarray(self.encoded_coordinate_mm)
        if raw.dtype.kind not in 'fiu' or raw.ndim!=3 or min(raw.shape)<2:
            raise ValueError('Profile requires a real ZYX grid with at least two nodes per axis')
        mask=np.asarray(self.valid_mask)
        if mask.dtype!=np.bool_ or mask.shape!=raw.shape or not mask.any():
            raise ValueError('Profile valid_mask must be boolean, nonempty and match the grid')
        if not np.isfinite(raw[mask]).all() or np.isinf(raw).any():
            raise ValueError('Valid profile nodes must be finite; infinity is unsupported')
        if not isinstance(self.source_id,str) or not self.source_id.strip():raise ValueError('source_id is required')
        if not isinstance(self.provenance,Mapping):raise TypeError('provenance must be a mapping')
        object.__setattr__(self,'encoded_coordinate_mm',_readonly(raw,float))
        object.__setattr__(self,'valid_mask',_readonly(mask))
        object.__setattr__(self,'grid_affine_mm',_affine(self.grid_affine_mm,'grid_affine_mm'))
        object.__setattr__(self,'scanner_to_map_mm',_affine(self.scanner_to_map_mm,'scanner_to_map_mm',rigid=True))
        object.__setattr__(self,'provenance',MappingProxyType(dict(self.provenance)))


@dataclass(frozen=True,eq=False,kw_only=True)
class GradientChannel:
    scanner_axis: int
    profile: GradientProfile
    scale: float = 1.
    center_mm: np.ndarray = field(default_factory=lambda:np.zeros(3))

    def __post_init__(self):
        if type(self.scanner_axis) is not int or self.scanner_axis not in (0,1,2):raise ValueError('scanner_axis must be 0,1,2')
        if not isinstance(self.profile,GradientProfile):raise TypeError('profile must be GradientProfile')
        if isinstance(self.scale,(bool,np.bool_)) or not np.isscalar(self.scale) or not np.isreal(self.scale) or not np.isfinite(self.scale):raise ValueError('scale must be finite and real')
        object.__setattr__(self,'scale',float(self.scale))
        object.__setattr__(self,'center_mm',_vector(self.center_mm,'center_mm'))


@dataclass(frozen=True,eq=False,kw_only=True)
class GradientCorrectionResult:
    """Scientific masked complex result; invalid values are NaN, never fallback.

    Rejection masks can overlap; jacobian_floor_mask marks accepted stabilized
    samples (not failures). Positive determinant is local, not global invertibility.
    """
    corrected: np.ndarray
    valid_mask: np.ndarray
    determinant: np.ndarray
    prior_invalid_mask: np.ndarray
    map_missing_mask: np.ndarray
    nonpositive_jacobian_mask: np.ndarray
    outside_fov_mask: np.ndarray
    jacobian_floor_mask: np.ndarray
    encoded_coordinates_mm: np.ndarray
    provenance: Mapping

    def __post_init__(self):
        shape=np.asarray(self.corrected).shape
        if len(shape)!=3 or np.asarray(self.corrected).dtype.kind!='c':raise ValueError('Corrected output must be a complex ZYX array')
        for name in ('valid_mask','prior_invalid_mask','map_missing_mask','nonpositive_jacobian_mask','outside_fov_mask','jacobian_floor_mask'):
            value=np.asarray(getattr(self,name))
            if value.shape!=shape or value.dtype!=np.bool_:raise ValueError('Result masks must be boolean on the output grid')
        if np.asarray(self.determinant).shape!=shape or np.asarray(self.encoded_coordinates_mm).shape!=(*shape,3):raise ValueError('Result geometry arrays must match output grid')
        if not np.isfinite(np.asarray(self.corrected)[self.valid_mask]).all():raise ValueError('Gradient synthesis produced non-finite accepted values')
        if not (np.isfinite(np.asarray(self.determinant)[self.valid_mask]).all() and (np.asarray(self.determinant)[self.valid_mask]>0).all() and np.isfinite(np.asarray(self.encoded_coordinates_mm)[self.valid_mask]).all()):raise ValueError('Accepted geometry requires finite coordinates and positive determinant')
        rejects=self.prior_invalid_mask|self.map_missing_mask|self.nonpositive_jacobian_mask|self.outside_fov_mask
        if np.any(self.valid_mask&rejects) or np.any(self.jacobian_floor_mask&~self.valid_mask):raise ValueError('Result support masks are inconsistent')
        if not np.isnan(np.asarray(self.corrected)[~self.valid_mask]).all():raise ValueError('Invalid scientific output must be complex NaN')
        for name in ('corrected','valid_mask','determinant','prior_invalid_mask','map_missing_mask',
                     'nonpositive_jacobian_mask','outside_fov_mask','jacobian_floor_mask','encoded_coordinates_mm'):
            object.__setattr__(self,name,_readonly(getattr(self,name)))
        object.__setattr__(self,'provenance',MappingProxyType(dict(self.provenance)))


def _sample_profile(profile, scanner_relative):
    """Analytic trilinear value and full scanner-coordinate derivative row."""
    inv=np.linalg.inv(profile.grid_affine_mm)
    transform=inv@profile.scanner_to_map_mm
    xyz=scanner_relative@transform[:3,:3].T+transform[:3,3]
    sizes=np.array(profile.encoded_coordinate_mm.shape[::-1])
    inside=np.isfinite(xyz).all(axis=1)&((xyz>=0)&(xyz<=sizes-1)).all(axis=1)
    ids=np.flatnonzero(inside);values=np.full(len(xyz),np.nan);rows=np.full((len(xyz),3),np.nan)
    if not len(ids):return values,rows,inside
    u=xyz[ids];base=np.minimum(np.floor(u).astype(int),sizes-2);t=u-base
    val=np.zeros(len(ids));der=np.zeros((len(ids),3));good=np.ones(len(ids),bool);corners=[]
    for bx in (0,1):
        for by in (0,1):
            for bz in (0,1):
                bits=np.array([bx,by,bz]);index=base+bits
                ok=profile.valid_mask[index[:,2],index[:,1],index[:,0]];good &= ok
                v=profile.encoded_coordinate_mm[index[:,2],index[:,1],index[:,0]]
                v=np.where(ok,v,0.)  # unsupported cells never enter accepted output
                corners.append(v)
                weights=np.where(bits,t,1-t)
                val+=v*np.prod(weights,axis=1)
                for axis in range(3):
                    other=[a for a in range(3) if a!=axis]
                    der[:,axis]+=v*(1 if bits[axis] else -1)*np.prod(weights[:,other],axis=1)
    # Evaluate an exactly affine cell as a global affine expression. This avoids
    # cancellation of map-grid translations turning an identity field into an
    # off-lattice query at an acquired endpoint. No coordinate epsilon is used.
    v0,vz,vy,vyz,vx,vxz,vxy,vxyz=corners
    gx=vx-v0;gy=vy-v0;gz=vz-v0
    xy=(vxy-vy)-gx;xz=(vxz-vz)-gx;yz=(vyz-vz)-gy
    xyz_term=((vxyz-vyz)-(vxz-vz))-xy
    affine=(xy==0)&(xz==0)&(yz==0)&(xyz_term==0)
    grad=np.column_stack((gx,gy,gz))
    global_rows=grad[affine]@transform[:3,:3]
    offset=v0[affine]+np.sum(grad[affine]*(transform[:3,3]-base[affine]),axis=1)
    val[affine]=np.sum(scanner_relative[ids[affine]]*global_rows,axis=1)+offset
    der[affine]=grad[affine]
    inside[ids]&=good
    values[ids[good]]=val[good]
    rows[ids[good]]=der[good]@transform[:3,:3]
    return values,rows,inside



def map_gradient_coordinates(points_xyz_mm, channels):
    """Return encoded XYZ (mm), determinant and support for physical XYZ points.

    Input points have shape (N, 3). The output coordinates include channel
    gain and placement. Acquisition shifts and FoV tests are left to callers.
    A supported point can have a nonpositive determinant.
    """
    points = np.asarray(points_xyz_mm, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Provide finite scanner XYZ points with shape (N, 3).")
    channels = tuple(channels)
    if any(not isinstance(channel, GradientChannel) for channel in channels):
        raise TypeError("channels must contain GradientChannel")
    if len({channel.scanner_axis for channel in channels}) != len(channels):
        raise ValueError("Only one enabled channel per scanner axis is supported")
    return _map_gradient_coordinates(points, channels)


def _map_gradient_coordinates(r, channels):
    q=r.copy();jac=np.broadcast_to(np.eye(3),(len(r),3,3)).copy();support=np.ones(len(r),bool)
    for channel in channels:
        relative=r-channel.center_mm
        value,row,keep=_sample_profile(channel.profile,relative)
        q[:,channel.scanner_axis]=channel.center_mm[channel.scanner_axis]+channel.scale*value
        identity=(channel.scale==1)&(row==np.eye(3)[channel.scanner_axis]).all(axis=1)&(value==relative[:,channel.scanner_axis])
        q[identity,channel.scanner_axis]=r[identity,channel.scanner_axis]
        jac[:,channel.scanner_axis,:]=channel.scale*row
        support &= keep
    with np.errstate(invalid='ignore',over='ignore'):
        det=np.linalg.det(jac)
    support &= np.isfinite(q).all(axis=1)&np.isfinite(jac).all(axis=(1,2))&np.isfinite(det)
    return q,det,support


def _prior_support(valid, lattice, fixed):
    """Conservative exact-cardinal support: all samples in off-grid directions.

    Fixed native dimensions select one fiber/slice. No intensity-based threshold
    or local interpolation support replaces the global finite Fourier kernel.
    """
    bad=~valid;answer=np.zeros(len(lattice),bool)
    if not bad.any():return answer
    for code in range(8):
        pattern=np.array([bool(code&(1<<d)) for d in range(3)])
        ids=np.flatnonzero((fixed==pattern).all(axis=1))
        if not len(ids):continue
        axes=tuple(np.flatnonzero(~pattern))
        marginal=bad.any(axis=axes) if axes else bad
        chosen=np.flatnonzero(pattern)
        answer[ids]=marginal[tuple(lattice[ids,d] for d in chosen)] if len(chosen) else bool(marginal)
    return answer


def _hash(a):
    value=np.ascontiguousarray(a)
    h=hashlib.sha256(str((value.shape,value.dtype.str)).encode());h.update(memoryview(value).cast('B'));return h.hexdigest()


def correct_gradient_distortion(
    image: np.ndarray, encoding: GradientEncoding, channels: Iterable[GradientChannel], *,
    input_valid: np.ndarray | None = None, jacobian_floor: float = .2,
    progress: Callable[[str],None] | None = None, fourier_backend: str = 'auto',
    fourier_eps: float = 1e-12,
) -> GradientCorrectionResult:
    """Pull back full native complex image by coupled gradient coordinates.

    q_i=c_i+a_i*f_i(T_i(r-c_i)); disabled rows are identity. Evaluate the
    finite native-mode Fourier series at q+shift, then multiply by max(det,floor)
    for det>0. No intensity/phase fallback is filled at invalid samples.
    Optional prior-stage validity is propagated through exact cardinal support;
    invalid input values may be NaN but are never treated as known measurements.
    progress, when supplied, is called with human-readable phase strings.
    """
    from .gradient_fourier import synthesize
    if fourier_backend not in ('auto','direct','finufft'):raise ValueError('fourier_backend must be auto, direct or finufft')
    if isinstance(fourier_eps,(bool,np.bool_)) or not np.isscalar(fourier_eps) or not np.isreal(fourier_eps) or not np.isfinite(fourier_eps) or not 1e-14<=fourier_eps<=1e-3:raise ValueError('fourier_eps must be between 1e-14 and 1e-3')
    if not isinstance(encoding,GradientEncoding):raise TypeError('encoding must be GradientEncoding')
    a=np.array(image,copy=True)
    if a.shape!=encoding.shape_zyx or a.dtype.kind!='c' or a.dtype.itemsize>16:raise ValueError('Supply complex image on the unmodified native ZYX grid')
    valid=np.ones(a.shape,bool) if input_valid is None else np.array(input_valid,copy=True)
    if valid.shape!=a.shape or valid.dtype!=np.bool_:raise ValueError('input_valid must be a boolean native-grid mask')
    if not np.isfinite(a[valid]).all():raise ValueError('Valid input samples must be finite')
    if isinstance(jacobian_floor,(bool,np.bool_)) or not np.isscalar(jacobian_floor) or not np.isreal(jacobian_floor) or not np.isfinite(jacobian_floor) or jacobian_floor<=0:raise ValueError('jacobian_floor must be finite and positive')
    channels=tuple(channels)
    if any(not isinstance(c,GradientChannel) for c in channels):raise TypeError('channels must contain GradientChannel')
    if len({c.scanner_axis for c in channels})!=len(channels):raise ValueError('Only one enabled channel per scanner axis is supported')
    if progress is not None and not callable(progress):raise TypeError('progress must be callable')
    if progress:progress('Mapping gradient profiles and full Jacobian')
    ijk=np.indices(a.shape).reshape(3,-1).T
    r=ijk[:,::-1]@encoding.image_to_scanner_mm[:3,:3].T+encoding.image_to_scanner_mm[:3,3]
    q,det,support=_map_gradient_coordinates(r,channels)
    query=q+encoding.scanner_to_encoded_shift_mm
    outside=np.zeros(len(r),bool);lattice=np.zeros((len(r),3),int);fixed=np.zeros((len(r),3),bool)
    native_query=[]
    for d,(n,k,axis) in enumerate(zip(a.shape,encoding.modes_cycles_per_m,encoding.scanner_axis_for_native)):
        step=(k[-1]-k[0])/(n-1);s=query[:,axis]*.001
        native=(np.arange(n)-n//2)/(n*step)
        # Unchanged coordinate rows are exactly known native lattice positions.
        unchanged=q[:,axis]==r[:,axis]
        s[unchanged]=native[ijk[unchanged,d]]
        query[unchanged,axis]=s[unchanged]*1000
        lower=-.5/abs(step);upper=.5/abs(step)
        oriented=np.sign(step)*s
        outside |= ~unchanged & np.isfinite(oriented)&((oriented<lower)|(oriented>=upper))
        u=s*(n*step)+n//2
        nearest=np.rint(np.clip(np.where(np.isfinite(u),u,-1),-1,n)).astype(int)
        bounded=(nearest>=0)&(nearest<n)
        nearest=np.clip(nearest,0,n-1)
        # Strict equality is conservative; near-lattice values remain dense.
        match=bounded&(s==native[nearest]);match |= unchanged
        lattice[:,d]=nearest;lattice[unchanged,d]=ijk[unchanged,d]
        fixed[:,d]=match;native_query.append(s)
    geometry=support&(det>0)&~outside
    prior=_prior_support(valid,lattice,fixed)&geometry
    accepted=geometry&~prior
    output=np.full(a.size,complex(np.nan,np.nan),np.complex128)
    if progress:progress('Synthesizing finite native Fourier series')
    numerical={};ids=np.flatnonzero(accepted)
    if len(ids):
        exact=fixed[ids].all(axis=1)
        direct_ids=ids[exact]
        output[direct_ids]=a[tuple(lattice[direct_ids].T)]
        mixed=ids[~exact]
        if len(mixed):
            values,numerical=synthesize(np.where(valid,a,0),encoding,
                np.stack(native_query,axis=1)[mixed],backend=fourier_backend,eps=fourier_eps)
            output[mixed]=values
        output[ids]*=np.maximum(det[ids],jacobian_floor)
    floor_mask=accepted&(det<jacobian_floor)
    channels_record=[{'scanner_axis':c.scanner_axis,'scale':c.scale,'center_mm':c.center_mm.tolist(),
        'profile_source_id':c.profile.source_id,'profile_sha256':_hash(c.profile.encoded_coordinate_mm),
        'profile_valid_sha256':_hash(c.profile.valid_mask),'grid_affine_mm':c.profile.grid_affine_mm.tolist(),
        'scanner_to_map_mm':c.profile.scanner_to_map_mm.tolist(),'profile_provenance':dict(c.profile.provenance)} for c in channels]
    records={'algorithm':'gradient_coupled_native_fourier_v1',
        'fully_sampled_declared':encoding.fully_sampled,
        'reconstructed_on_native_grid_declared':encoding.reconstructed_on_native_grid,
        'lattice_affine_tolerance':{'rtol':1e-7,'atol_mm':1e-6},
        'shape_zyx':list(a.shape),'input_sha256':_hash(a),'input_valid_sha256':_hash(valid),
        'scanner_axis_for_native':list(encoding.scanner_axis_for_native),
        'image_to_scanner_mm':encoding.image_to_scanner_mm.tolist(),
        'scanner_to_encoded_shift_mm':encoding.scanner_to_encoded_shift_mm.tolist(),
        'native_modes_cycles_per_m':[k.tolist() for k in encoding.modes_cycles_per_m],
        'channels':channels_record,'jacobian_floor':float(jacobian_floor),
        'interpolation':'Trilinear value and analytic full derivative; all eight nodes valid',
        'fov':'sign(dk)*encoded_coordinate in [-1/(2*abs(dk)), +1/(2*abs(dk))) per native axis; no wrapping',
        'prior_validity':'Exact-cardinal fibers; off-grid axes have global support; strict lattice equality',
        'input_normalization':'none; no SNR undo or amplitude-domain conversion','numpy_version':np.__version__,
        'invalid_fill':'complex NaN, no B0/display fallback','small_positive_jacobian':'accepted and multiplied by floor',
        'local_positive_determinant_is_not_global_injectivity':True,
        'input_invalid_count':int((~valid).sum()),'valid_count':int(accepted.sum()),
        'map_missing_count':int((~support).sum()),'nonpositive_jacobian_count':int((support&(det<=0)).sum()),
        'outside_fov_count':int((support&outside).sum()),'prior_invalid_count':int(prior.sum()),
        'jacobian_floor_count':int(floor_mask.sum()),'native_lattice_values_copied':int(len(ids) and fixed[ids].all(axis=1).sum()),
        'fourier':numerical or {'backend':'native_lattice_identity','finite_series_equivalent':True}}
    if progress:progress('Gradient correction complete')
    shape=a.shape
    return GradientCorrectionResult(corrected=output.reshape(shape),valid_mask=accepted.reshape(shape),
        determinant=det.reshape(shape),prior_invalid_mask=prior.reshape(shape),map_missing_mask=(~support).reshape(shape),
        nonpositive_jacobian_mask=(support&(det<=0)).reshape(shape),outside_fov_mask=(support&outside).reshape(shape),
        jacobian_floor_mask=floor_mask.reshape(shape),encoded_coordinates_mm=query.reshape((*shape,3)),provenance=records)
