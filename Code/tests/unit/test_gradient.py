"""Analytic/literal-sum checks of native coupled gradient processing."""
from dataclasses import replace
from itertools import permutations
import numpy as np
import pytest
from redeem.em import (GradientEncoding,GradientProfile,GradientChannel,correct_gradient_distortion)


def encoding(shape=(3,4,5),order=(2,1,0),signs=(1,1,1),carriers=(7.,-11.,3.)):
    affine=np.eye(4);affine[:3,:3]=0;shift=np.array([3.,-2.,5.])
    affine[:3,3]=-shift;modes=[]
    for d,(n,axis,sign,carrier) in enumerate(zip(shape,order,signs,carriers)):
        step=sign*1000/(n*2.)
        modes.append((np.arange(n)-n//2)*step+carrier)
        affine[axis,2-d]=sign*2
        affine[axis,3]-=(n//2)*sign*2
    return GradientEncoding(shape_zyx=shape,modes_cycles_per_m=tuple(modes),scanner_axis_for_native=order,
        image_to_scanner_mm=affine,scanner_to_encoded_shift_mm=shift,fully_sampled=True)


def positions(enc):
    indices=np.indices(enc.shape_zyx).reshape(3,-1).T
    return (indices[:,::-1]@enc.image_to_scanner_mm[:3,:3].T+enc.image_to_scanner_mm[:3,3]).reshape((*enc.shape_zyx,3))


def profile(row,intercept=0.,transform=None):
    affine=np.eye(4);affine[:3,3]=-30
    z,y,x=np.indices((61,61,61));xyz=np.stack((x-30,y-30,z-30),axis=-1)
    return GradientProfile(encoded_coordinate_mm=xyz@np.array(row)+intercept,valid_mask=np.ones(z.shape,bool),
        grid_affine_mm=affine,scanner_to_map_mm=np.eye(4) if transform is None else transform)


def coefficients_image(enc):
    rng=np.random.default_rng(14);coeff=rng.normal(size=enc.shape_zyx)+1j*rng.normal(size=enc.shape_zyx)
    matrices=[]
    for n,k in zip(enc.shape_zyx,enc.modes_cycles_per_m):
        step=(k[-1]-k[0])/(n-1);s=(np.arange(n)-n//2)/(n*step)
        matrices.append(np.exp(2j*np.pi*np.outer(s,k))/np.sqrt(n))
    image=np.einsum('ai,bj,ck,ijk->abc',*matrices,coeff,optimize=True)
    return coeff,image


def literal(coeff,enc,query):
    values=[]
    for q in query:
        factors=[np.exp(2j*np.pi*k*q[axis]*.001) for k,axis in zip(enc.modes_cycles_per_m,enc.scanner_axis_for_native)]
        values.append(np.einsum('i,j,k,ijk->',*factors,coeff)/np.sqrt(coeff.size))
    return np.array(values)


@pytest.mark.parametrize('order',list(permutations(range(3))))
@pytest.mark.parametrize('signs',[(1,1,1),(-1,1,-1)])
def test_native_identity_all_axis_permutations_signs_and_carriers(order,signs):
    enc=encoding(order=order,signs=signs);_,image=coefficients_image(enc);before=image.copy()
    out=correct_gradient_distortion(image,enc,[])
    assert out.valid_mask.all();np.testing.assert_array_equal(out.corrected,image)
    np.testing.assert_array_equal(image,before)
    assert not out.corrected.flags.writeable and not out.valid_mask.flags.writeable
    assert not out.outside_fov_mask.any();np.testing.assert_array_equal(out.determinant,1)
    assert out.provenance['fully_sampled_declared'] is True
    assert out.provenance['reconstructed_on_native_grid_declared'] is False


@pytest.mark.parametrize('backend',['direct','finufft'])
@pytest.mark.parametrize('order',[(2,1,0),(1,0,2)])
@pytest.mark.parametrize('signs',[(1,1,1),(-1,1,-1)])
def test_full_jacobian_and_literal_complex_native_sums(backend,order,signs):
    if backend=='finufft':pytest.importorskip('finufft')
    enc=encoding(order=order,signs=signs);coeff,image=coefficients_image(enc)
    matrix=np.array([[.8,.1,.04],[.05,.9,.03],[-.01,.02,.95]])
    centers=[np.array([.4,-.3,.2]),np.array([-.1,.2,.3]),np.array([.2,.3,-.2])]
    channels=[GradientChannel(scanner_axis=i,profile=profile(row),center_mm=centers[i]) for i,row in enumerate(matrix)]
    out=correct_gradient_distortion(image,enc,channels,fourier_backend=backend)
    jac=np.linalg.det(matrix)
    assert abs(jac-np.prod(np.diag(matrix)))>1e-3
    np.testing.assert_allclose(out.determinant,jac,rtol=1e-12,atol=1e-12)
    assert out.valid_mask.any()
    expected=literal(coeff,enc,out.encoded_coordinates_mm[out.valid_mask])*jac
    np.testing.assert_allclose(out.corrected[out.valid_mask],expected,rtol=3e-11,atol=3e-11)
    r=positions(enc)
    for axis in range(3):
        want=centers[axis][axis]+(r-centers[axis])@matrix[axis]+enc.scanner_to_encoded_shift_mm[axis]
        np.testing.assert_allclose(out.encoded_coordinates_mm[...,axis],want,atol=1e-12)
    assert np.isnan(out.corrected[~out.valid_mask]).all()


def test_undersampled_acquisition_accepts_complete_native_grid_reconstruction():
    enc = replace(encoding(order=(1, 0, 2), signs=(-1, 1, -1)),
                  fully_sampled=False, reconstructed_on_native_grid=True)
    coeff, image = coefficients_image(enc)
    channel = GradientChannel(scanner_axis=0, profile=profile([.83, .08, 0]))
    result = correct_gradient_distortion(image, enc, [channel], fourier_backend='direct')

    assert result.valid_mask.any()
    assert result.provenance['fourier']['backend'] == 'direct'
    assert result.provenance['fully_sampled_declared'] is False
    assert result.provenance['reconstructed_on_native_grid_declared'] is True
    expected = literal(coeff, enc, result.encoded_coordinates_mm[result.valid_mask]) * .83
    np.testing.assert_allclose(result.corrected[result.valid_mask], expected, atol=3e-12)


@pytest.mark.parametrize('change', [
    {'fully_sampled': 1, 'reconstructed_on_native_grid': True},
    {'fully_sampled': np.bool_(True)},
    {'reconstructed_on_native_grid': 'false'},
    {'reconstructed_on_native_grid': np.bool_(False)},
])
def test_sampling_declarations_require_explicit_boolean_flags(change):
    with pytest.raises(ValueError, match='must be bool'):
        replace(encoding(), **change)


def test_signed_rigid_map_transform_and_full_derivative_chain():
    enc=encoding();_,image=coefficients_image(enc)
    transform=np.eye(4);transform[:3,:3]=[[0,-1,0],[1,0,0],[0,0,-1]];transform[:3,3]=[1,2,-3]
    # map-Y coordinate becomes scanner-X, despite signed map axes and translation.
    channel=GradientChannel(scanner_axis=0,profile=profile([0,1,0],-2,transform),center_mm=[1,2,3],scale=.7)
    out=correct_gradient_distortion(image,enc,[channel])
    np.testing.assert_allclose(out.determinant,.7,atol=1e-13)
    r=positions(enc);expected=1+.7*(r[...,0]-1)+enc.scanner_to_encoded_shift_mm[0]
    np.testing.assert_allclose(out.encoded_coordinates_mm[...,0],expected,atol=1e-12)


@pytest.mark.parametrize('gain',[-1.,0.,.1])
def test_nonpositive_jacobian_and_small_positive_stabilization(gain):
    enc=encoding();coeff,image=coefficients_image(enc)
    channel=GradientChannel(scanner_axis=0,profile=profile([1,0,0]),scale=gain)
    out=correct_gradient_distortion(image,enc,[channel],jacobian_floor=.2)
    np.testing.assert_allclose(out.determinant,gain,atol=1e-13)
    if gain<=0:
        assert out.nonpositive_jacobian_mask.all() and not out.valid_mask.any()
        assert np.isnan(out.corrected).all()
    else:
        assert out.valid_mask.any() and out.jacobian_floor_mask[out.valid_mask].all()
        np.testing.assert_allclose(out.corrected[out.valid_mask],literal(coeff,enc,out.encoded_coordinates_mm[out.valid_mask])*.2,atol=2e-12)


@pytest.mark.parametrize('sign',[1,-1])
def test_half_open_oriented_fov_boundaries(sign):
    enc=encoding(shape=(4,4,4),signs=(1,1,sign),carriers=(3,4,7))
    enc=replace(enc,scanner_to_encoded_shift_mm=np.zeros(3),image_to_scanner_mm=enc.image_to_scanner_mm+np.array([[0,0,0,3],[0,0,0,-2],[0,0,0,5],[0,0,0,0]]))
    _,image=coefficients_image(enc)
    out=correct_gradient_distortion(image,enc,[GradientChannel(scanner_axis=0,profile=profile([1,0,0],sign*2))])
    assert out.outside_fov_mask[:,:,-1].all()
    assert not out.outside_fov_mask[:,:,:-1].any()
    # A translated lower endpoint is included; exterior beyond it is rejected.
    out=correct_gradient_distortion(image,enc,[GradientChannel(scanner_axis=0,profile=profile([1,0,0],-sign*2))])
    assert out.outside_fov_mask[:,:,0].all()
    assert out.valid_mask[:,:,1].all()


def test_missing_map_cell_is_not_zero_field_or_fallback():
    enc=encoding();_,image=coefficients_image(enc);p=profile([1,0,0])
    mask=p.valid_mask.copy();mask[25:35,25:35,25:35]=False
    p=replace(p,valid_mask=mask,encoded_coordinate_mm=np.where(mask,p.encoded_coordinate_mm,np.nan))
    out=correct_gradient_distortion(image,enc,[GradientChannel(scanner_axis=0,profile=p)])
    assert out.map_missing_mask.any()
    assert not out.valid_mask[out.map_missing_mask].any()
    assert np.isnan(out.corrected[out.map_missing_mask]).all()


def test_prior_b0_support_propagates_along_global_fourier_fibers():
    enc=encoding(shape=(4,4,4));_,image=coefficients_image(enc)
    keep=np.ones(image.shape,bool);keep[0,0,0]=False
    image=image.copy();image[~keep]=np.nan+1j*np.nan
    out=correct_gradient_distortion(image,enc,[GradientChannel(scanner_axis=0,profile=profile([1,0,0]),scale=.75,center_mm=-enc.scanner_to_encoded_shift_mm)],input_valid=keep)
    # The active scanner-X changes native readout; other axes stay exactly fixed.
    assert out.prior_invalid_mask[0,0].any()
    assert not out.prior_invalid_mask[1:].any()
    assert not out.prior_invalid_mask[:,1:].any()
    assert out.valid_mask[0,0,2]  # exact native query is independent of the missing sample
    assert np.isnan(out.corrected[out.prior_invalid_mask]).all()
    ident=correct_gradient_distortion(image,enc,[],input_valid=keep)
    np.testing.assert_array_equal(ident.valid_mask,keep)
    np.testing.assert_array_equal(ident.corrected[keep],image[keep])


def test_affine_forward_density_and_pullback_consistency():
    enc=encoding(shape=(6,6,6),carriers=(0,0,0))
    r=positions(enc);u=(r+enc.scanner_to_encoded_shift_mm)*.001
    # Integer shear keeps the chosen plane wave in the finite native mode basis.
    matrix=np.array([[1.,1,0],[0,1,0],[0,0,1]])
    target_k=np.array([1,1,0])*1000/12
    source_k=np.linalg.solve(matrix.T,target_k)
    shift=enc.scanner_to_encoded_shift_mm*.001
    source=np.exp(2j*np.pi*(u@source_k))
    channels=[GradientChannel(scanner_axis=i,profile=profile(row)) for i,row in enumerate(matrix)]
    out=correct_gradient_distortion(source,enc,channels)
    expected=np.exp(2j*np.pi*(r*.001@target_k+shift@source_k))
    np.testing.assert_allclose(out.corrected[out.valid_mask],expected[out.valid_mask],atol=4e-12)


def test_contracts_reject_unsupported_and_do_not_mutate_arrays():
    enc=encoding();_,image=coefficients_image(enc)
    for change in ({'fully_sampled':False},{'scanner_axis_for_native':(0,0,2)},
                   {'image_to_scanner_mm':np.eye(4)}, {'modes_cycles_per_m':(enc.modes_cycles_per_m[0]**2,*enc.modes_cycles_per_m[1:])}):
        with pytest.raises(ValueError):replace(enc,**change)
    with pytest.raises(ValueError):correct_gradient_distortion(image.real,enc,[])
    with pytest.raises(ValueError):correct_gradient_distortion(image,enc,[],input_valid=np.ones(image.shape,int))
    with pytest.raises(ValueError):correct_gradient_distortion(image,enc,[],jacobian_floor=0)
    c=GradientChannel(scanner_axis=0,profile=profile([1,0,0]))
    with pytest.raises(ValueError):correct_gradient_distortion(image,enc,[c,c])
    scaled=np.eye(4);scaled[0,0]=2
    with pytest.raises(ValueError):replace(c.profile,scanner_to_map_mm=scaled)
    assert not enc.modes_cycles_per_m[0].flags.writeable
    assert not c.profile.encoded_coordinate_mm.flags.writeable


def test_trilinear_mixed_field_and_full_chain_rule_are_analytic():
    from redeem.em.gradient import _sample_profile
    angle=.37;rot=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,-1]])
    transform=np.eye(4);transform[:3,:3]=rot;transform[:3,3]=[1,2,3]
    z,y,x=np.indices((11,12,13));xyz=np.stack((x-6,y-5,z-4),axis=-1)
    def polynomial(p):
        x,y,z=p.T
        return x+.2*y-.3*z+.01*x*y-.02*x*z+.03*y*z+.001*x*y*z
    def gradient(p):
        x,y,z=p.T
        return np.column_stack((1+.01*y-.02*z+.001*y*z,.2+.01*x+.03*z+.001*x*z,-.3-.02*x+.03*y+.001*x*y))
    affine=np.eye(4);affine[:3,3]=[-6,-5,-4]
    f=GradientProfile(encoded_coordinate_mm=polynomial(xyz.reshape(-1,3)).reshape(z.shape),valid_mask=np.ones(z.shape,bool),grid_affine_mm=affine,scanner_to_map_mm=transform)
    query=np.array([[.3,-.4,.2],[1.2,.7,-.3],[-1.1,.2,.4]])
    mapped=query@rot.T+transform[:3,3]
    value,row,support=_sample_profile(f,query)
    assert support.all()
    np.testing.assert_allclose(value,polynomial(mapped),atol=1e-14)
    np.testing.assert_allclose(row,gradient(mapped)@rot,atol=2e-14)


def test_masked_fiber_outputs_are_independent_of_unknown_input_values():
    enc=encoding(shape=(4,4,4));_,original=coefficients_image(enc)
    mask=np.ones(original.shape,bool);mask[0,0,0]=False
    a=original.copy();a[~mask]=np.nan
    channel=GradientChannel(scanner_axis=0,profile=profile([1,0,0]),scale=.73,center_mm=-enc.scanner_to_encoded_shift_mm)
    result=correct_gradient_distortion(a,enc,[channel],input_valid=mask)
    changed=original.copy();changed[~mask]=20+30j
    reference=correct_gradient_distortion(changed,enc,[channel])
    assert result.valid_mask.any() and result.prior_invalid_mask.any()
    np.testing.assert_allclose(result.corrected[result.valid_mask],reference.corrected[result.valid_mask],atol=2e-12)
    all_bad=correct_gradient_distortion(a,enc,[channel],input_valid=np.zeros(a.shape,bool))
    assert not all_bad.valid_mask.any() and np.isnan(all_bad.corrected).all()


def test_coupled_prior_support_is_conservative_for_global_cardinal_series():
    enc=encoding(shape=(4,4,4));_,original=coefficients_image(enc)
    mask=np.ones(original.shape,bool);mask[0,0,0]=False
    channels=[GradientChannel(scanner_axis=d,profile=profile(np.eye(3)[d]),scale=.73,center_mm=-enc.scanner_to_encoded_shift_mm) for d in range(3)]
    a=original.copy();a[~mask]=np.nan
    result=correct_gradient_distortion(a,enc,channels,input_valid=mask)
    assert result.prior_invalid_mask.any() and result.valid_mask.any()
    changed=original.copy();changed[~mask]=20+30j
    full=correct_gradient_distortion(changed,enc,channels)
    np.testing.assert_allclose(result.corrected[result.valid_mask],full.corrected[result.valid_mask],atol=3e-12)


def test_identity_endpoints_with_nonbinary_spacings_are_not_lost_to_roundoff():
    shape=(34,32,30);modes=tuple((np.arange(n)-n//2)*step+3.3 for n,step in zip(shape,[4.1,-7.3,8.7]))
    affine=np.eye(4);affine[:3,:3]=0;affine[:3,3]=0
    for d,(n,k) in enumerate(zip(shape,modes)):
        step=(k[-1]-k[0])/(n-1);affine[2-d,2-d]=1000/(n*step);affine[2-d,3]=-(n//2)*1000/(n*step)
    enc=GradientEncoding(shape_zyx=shape,modes_cycles_per_m=modes,scanner_axis_for_native=(2,1,0),image_to_scanner_mm=affine,scanner_to_encoded_shift_mm=np.zeros(3),fully_sampled=True)
    output=correct_gradient_distortion(np.ones(shape,complex),enc,[])
    assert output.valid_mask.all() and not output.outside_fov_mask.any()


def test_controls_are_checked_even_on_identity_fast_path():
    enc=encoding();image=np.ones(enc.shape_zyx,complex)
    for controls in ({'fourier_backend':'spline'},{'fourier_eps':0},{'fourier_eps':True}):
        with pytest.raises(ValueError):correct_gradient_distortion(image,enc,[],**controls)


def test_auto_accelerated_volume_and_progress_are_checked_against_literal_sums():
    pytest.importorskip('finufft')
    enc=encoding(shape=(18,20,22));_,image=coefficients_image(enc)
    channels=[GradientChannel(scanner_axis=i,profile=profile(np.eye(3)[i]),scale=.93,center_mm=-enc.scanner_to_encoded_shift_mm) for i in range(3)]
    phases=[]
    result=correct_gradient_distortion(image,enc,channels,progress=phases.append)
    assert result.valid_mask.all()
    assert result.provenance['fourier']['backend']=='finufft'
    assert result.provenance['fourier']['literal_check_count']==16
    assert result.provenance['fourier']['literal_max_error_over_coefficient_l1_bound']<1e-10
    assert phases[0].startswith('Mapping') and phases[-1].endswith('complete')


def test_missing_optional_accelerator_never_substitutes_a_spline(monkeypatch):
    import builtins
    original=builtins.__import__
    def guarded(name,*args,**kwargs):
        if name=='finufft':raise ImportError('test missing optional backend')
        return original(name,*args,**kwargs)
    enc=encoding();_,image=coefficients_image(enc)
    channel=GradientChannel(scanner_axis=0,profile=profile([1,0,0]),scale=.93)
    monkeypatch.setattr(builtins,'__import__',guarded)
    with pytest.raises(ImportError,match='optional finufft'):
        correct_gradient_distortion(image,enc,[channel],fourier_backend='finufft')
    assert correct_gradient_distortion(image,enc,[channel],fourier_backend='direct').valid_mask.any()


def test_acquired_zero_samples_are_not_inferred_as_missing():
    enc=encoding();image=np.zeros(enc.shape_zyx,complex)
    channel=GradientChannel(scanner_axis=0,profile=profile([1,0,0]),scale=.93,center_mm=-enc.scanner_to_encoded_shift_mm)
    result=correct_gradient_distortion(image,enc,[channel])
    assert result.valid_mask.all() and not result.prior_invalid_mask.any()
    np.testing.assert_array_equal(result.corrected,0)


def test_documented_exports_and_result_provenance_are_available():
    import json
    import redeem.em as em
    for name in ('GradientEncoding','GradientProfile','GradientChannel','GradientCorrectionResult','correct_gradient_distortion'):
        assert name in em.__all__ and hasattr(em,name)
    enc=encoding();result=correct_gradient_distortion(np.ones(enc.shape_zyx,complex),enc,[])
    stored=json.loads(json.dumps(dict(result.provenance)))
    assert stored['valid_count']==np.prod(enc.shape_zyx)
    assert stored['input_normalization'].startswith('none')


def test_active_identity_profile_preserves_nonbinary_grid_and_prior_support():
    shape=(4,6,8);modes=[];affine=np.eye(4);affine[:3,:3]=0;affine[:3,3]=0
    for d,(n,spacing) in enumerate(zip(shape,(1.3,-2.1,3.7))):
        k=(np.arange(n)-n//2)*1000/(n*spacing)+3.3;modes.append(k)
        affine[2-d,2-d]=spacing;affine[2-d,3]=-(n//2)*spacing
    enc=GradientEncoding(shape_zyx=shape,modes_cycles_per_m=tuple(modes),scanner_axis_for_native=(2,1,0),image_to_scanner_mm=affine,scanner_to_encoded_shift_mm=np.zeros(3),fully_sampled=True)
    rng=np.random.default_rng(12);image=rng.normal(size=shape)+1j*rng.normal(size=shape)
    mask=np.ones(shape,bool);mask[0,0,0]=False;image[~mask]=np.nan
    channels=[GradientChannel(scanner_axis=d,profile=profile(np.eye(3)[d]),center_mm=[.2,3.7,-1.1]) for d in range(3)]
    result=correct_gradient_distortion(image,enc,channels,input_valid=mask)
    np.testing.assert_array_equal(result.valid_mask,mask)
    np.testing.assert_allclose(result.corrected[mask],image[mask],atol=1e-15)
    assert not result.outside_fov_mask.any()


def test_call_snapshots_mutable_input_before_progress_callbacks():
    enc=encoding();image=np.ones(enc.shape_zyx,complex);mask=np.ones(image.shape,bool)
    def changed(phase):
        if phase.startswith('Mapping'):
            image[:]=7;mask[:]=False
    result=correct_gradient_distortion(image,enc,[],input_valid=mask,progress=changed)
    assert result.valid_mask.all()
    np.testing.assert_array_equal(result.corrected,1)
