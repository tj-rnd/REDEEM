"""Headless B0 migration parity against the frozen released Desktop behavior."""
import ast
import hashlib
import importlib.util
import sys
from dataclasses import replace,asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator
from redeem import ImageGeometry,ImageVolume,centered_transform
from redeem.em import (CartesianEMEncoding,EMInput,OffResonanceMap,validate_em_input,
    correct_b0_distortion,register_b0_field,b0_processing_identity,B0_PROCESSING_IDENTITY,
    B0_LEGACY_DESKTOP_IDENTITIES)


def bundle(shape=(3,5,8),hz=0.,*,rotation=None,field_dtype=np.float64):
    affine=np.diag([2.,3.,4.,1.]);affine[:3,3]=[13,-17,8]
    if rotation is not None:affine[:3]=rotation@affine[:3]
    geo=ImageGeometry(affine_xyz_to_world_mm=affine,world_frame='scanner_xyz')
    rng=np.random.default_rng(413)
    image=ImageVolume(data=rng.normal(size=shape)+1j*rng.normal(size=shape),units='brightness',geometry=geo)
    spacing=np.linalg.norm(affine[:3,:3],axis=0)
    origin=(affine@np.r_[np.array(shape[::-1])//2,1])[:3]
    enc=CartesianEMEncoding(k_axes_cycles_per_m=tuple(np.fft.fftshift(np.fft.fftfreq(n,d=s*.001)) for n,s in zip(shape,spacing[::-1])),
        effective_readout_times_s=(np.arange(shape[-1])-shape[-1]//2)*1e-4,
        readout_direction_world=affine[:3,0]/spacing[0],fourier_origin_world_mm=origin,
        reference_frame_id='frame',frequency_reference_id='carrier',source_id='clock')
    field=OffResonanceMap(values=np.full(shape,hz,dtype=field_dtype),valid_mask=np.ones(shape,bool),geometry=geo,
        units='Hz',reference_frame_id='frame',frequency_reference_id='carrier',source_id='field')
    return EMInput(image=image,field_map=field,encoding=enc,image_source_id='image',image_reference_frame_id='frame',
        image_frequency_reference_id='carrier',registration_evidence='Analytic shared frame',intensity_domain='signal',correction_state='uncorrected')


def legacy(b):
    """Compile captured unchanged numerical functions; no Desktop/Qt imports."""
    frozen=Path(__file__).resolve().parents[1]/'fixtures'/'b0_desktop_v1'
    spec=importlib.util.spec_from_file_location('frozen_cp',frozen/'conjugate_phase.py')
    cp=importlib.util.module_from_spec(spec);sys.modules[spec.name]=cp;spec.loader.exec_module(cp)
    tree=ast.parse((frozen/'em.py').read_text(encoding='utf-8'))
    functions=ast.Module(body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('_registered_field','correct_em')],type_ignores=[])
    def capture(cache,request,shape,geometry,names,calculate,restore,**kwargs):return calculate()
    ns={'np':np,'RegularGridInterpolator':RegularGridInterpolator,'validate_em_input':validate_em_input,
        'centered_transform':centered_transform,'asdict':asdict,'Path':Path,'__file__':str(frozen/'em.py'),'conjugate_phase':cp,
        'prepare_input':lambda *args,**kwargs:b,'stored_em_result':capture,'restore_output':lambda *args:None,
        '_file_digest':lambda path:hashlib.sha256(path.read_bytes()).hexdigest(),
        '_array_hash':lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()}
    exec(compile(functions,str(frozen/'em.py'),'exec'),ns)
    return ns['correct_em'](b.image,{'sha256':'analytic'},SimpleNamespace(field_sha256='field',details_sha256='clock'),None)


@pytest.mark.parametrize('shape',[(3,5,8),(2,4,7),(1,3,6)])
@pytest.mark.parametrize('hz',[-125.,0.,125.])
@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_exact_legacy_complex_field_mask_qc_parity(shape,hz,dtype):
    b=bundle(shape,hz,field_dtype=dtype)
    mask=b.field_map.valid_mask.copy();mask[...,0]=False
    b=replace(b,field_map=replace(b.field_map,valid_mask=mask))
    qc,(pixels,field,valid)=legacy(b)
    result=correct_b0_distortion(b)
    np.testing.assert_array_equal(result.corrected,pixels)
    np.testing.assert_array_equal(result.field_hz,field)
    np.testing.assert_array_equal(result.valid_mask,valid)
    assert dict(result.qc)=={key:value for key,value in qc.items() if key!='request'}
    assert result.geometry is b.image.geometry and result.units==b.image.units
    assert not result.corrected.flags.writeable and not result.field_hz.flags.writeable
    assert np.isnan(result.displacement_m[~valid]).all()
    assert result.provenance['normalization_undo'] is False


@pytest.mark.parametrize('sign',[-1,1])
def test_constant_signed_field_shifts_one_voxel_and_preserves_complex_scale(sign):
    b=bundle(hz=sign/(8*1e-4))
    out=correct_b0_distortion(b)
    np.testing.assert_allclose(out.corrected,np.roll(b.image.data,-sign,axis=2),atol=2e-14)
    assert out.qc['max_displacement_mm']==pytest.approx(2)
    np.testing.assert_allclose(out.displacement_m,sign*.002,atol=1e-18)


def test_zero_field_oblique_reflected_native_geometry_and_measured_support():
    angle=.3;rot=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,-1]])
    b=bundle(rotation=rot);mask=np.ones(b.image.data.shape[:2],bool);mask[0]=False
    b=replace(b,measured_mask_zy=mask,support_source='test_acquisition_records')
    out=correct_b0_distortion(b)
    np.testing.assert_allclose(out.corrected,b.image.data,atol=2e-14)
    assert out.valid_mask.all() and out.qc['validation']['measured_readouts']==int(mask.sum())
    assert out.provenance['measured_mask_reapplied'] is False
    assert out.provenance['readout_direction_world']==b.encoding.readout_direction_world.tolist()


def test_varying_field_registration_and_partial_coverage_match_released_rgi():
    b=bundle();affine=b.field_map.geometry.affine_xyz_to_world_mm.copy()
    affine[:3,:3]=np.diag([2.4,2.7,4.4]);affine[:3,3]+=[.2,.3,-.4]
    shape=(5,7,10);z,y,x=np.indices(shape);values=x*x*.5+y-z*.3
    mask=np.random.default_rng(11).uniform(size=shape)>.13
    field=replace(b.field_map,values=np.where(mask,values,np.nan),valid_mask=mask,
        geometry=ImageGeometry(affine_xyz_to_world_mm=affine,world_frame='scanner_xyz'))
    b=replace(b,field_map=field)
    qc,(pixels,hz,valid)=legacy(b);out=correct_b0_distortion(b,batch_lines=3)
    assert valid.any() and not valid.all()
    np.testing.assert_array_equal(out.field_hz,hz);np.testing.assert_array_equal(out.valid_mask,valid)
    np.testing.assert_array_equal(out.corrected,pixels)
    assert dict(out.qc)=={key:value for key,value in qc.items() if key!='request'}


def test_node_with_zero_weight_invalid_neighbor_keeps_released_coverage():
    b=bundle(shape=(2,3,4));affine=b.image.geometry.affine_xyz_to_world_mm.copy();affine[:3,3]-=[2,0,0]
    shape=(2,3,6);mask=np.ones(shape,bool);mask[:,:,2]=False
    b=replace(b,field_map=replace(b.field_map,values=np.zeros(shape),valid_mask=mask,
        geometry=ImageGeometry(affine_xyz_to_world_mm=affine,world_frame='scanner_xyz')))
    field,valid=register_b0_field(b)
    assert valid[:,:,0].all() and not valid[:,:,1].any() and valid[:,:,2:].all()
    np.testing.assert_array_equal(field[valid],0)
    assert np.isnan(field[~valid]).all() and not field.flags.writeable


def test_overlap_bounds_without_actual_interpolation_support_is_an_error():
    b=bundle(shape=(2,2,4));affine=b.image.geometry.affine_xyz_to_world_mm.copy()
    field_shape=(5,5,5);valid=np.zeros(field_shape,bool);valid[0,0,0]=valid[-1,-1,-1]=True
    image_affine=affine.copy();image_affine[:3,3]+=[1,1.5,2]
    geo=ImageGeometry(affine_xyz_to_world_mm=image_affine,world_frame='scanner_xyz')
    origin=(image_affine@np.r_[np.array(b.image.data.shape[::-1])//2,1])[:3]
    b=replace(b,image=replace(b.image,geometry=geo),encoding=replace(b.encoding,fourier_origin_world_mm=origin),
        field_map=replace(b.field_map,values=np.zeros(field_shape),valid_mask=valid))
    assert validate_em_input(b).is_valid
    with pytest.raises(ValueError,match='does not cover'):correct_b0_distortion(b)


@pytest.mark.parametrize('change',[{'intensity_domain':'SNR'},{'correction_state':'corrected'},
    {'image_frequency_reference_id':'other'},{'image_reference_frame_id':'other'}])
def test_invalid_canonical_contract_is_not_bypassed(change):
    with pytest.raises(ValueError):correct_b0_distortion(replace(bundle(),**change))


def test_timing_validation_preserves_signed_echo_reference_and_rejects_reversal():
    b=bundle();assert b.encoding.effective_readout_times_s[0]<0
    with pytest.raises(ValueError,match='nonuniform_effective_readout'):
        correct_b0_distortion(replace(b,encoding=replace(b.encoding,effective_readout_times_s=-b.encoding.effective_readout_times_s)))


def test_explicit_combined_zero_offset_extension_is_original_complex_data_at_gaps():
    b=bundle(hz=100);mask=b.field_map.valid_mask.copy();mask[:,:,1]=False
    b=replace(b,field_map=replace(b.field_map,valid_mask=mask))
    result=correct_b0_distortion(b)
    extended=np.where(result.valid_mask,result.corrected,b.image.data)
    np.testing.assert_array_equal(extended[~mask],b.image.data[~mask])
    assert np.isfinite(extended).all() and np.isnan(result.corrected[~mask]).all()


def test_compatibility_identity_is_specific_and_scientific_kernel_is_identical():
    identity=b0_processing_identity();assert identity['id']==B0_PROCESSING_IDENTITY
    path=Path(__file__).resolve().parents[1]/'fixtures'/'b0_desktop_v1'
    allowed=dict(B0_LEGACY_DESKTOP_IDENTITIES[0])
    assert allowed['adapter_sha256']==hashlib.sha256((path/'em.py').read_bytes()).hexdigest()
    assert allowed['engine_sha256']==hashlib.sha256((path/'conjugate_phase.py').read_bytes()).hexdigest()
    assert identity['implementation_sha256']['conjugate_phase.py']==allowed['engine_sha256']


def test_input_snapshot_and_batch_controls_do_not_mutate_source():
    b=bundle(hz=38);before=b.image.data.copy();phases=[]
    a=correct_b0_distortion(b,batch_lines=1,progress=phases.append)
    c=correct_b0_distortion(b,batch_lines=17)
    np.testing.assert_array_equal(a.corrected,c.corrected);np.testing.assert_array_equal(b.image.data,before)
    assert len(phases)==2 and phases[0].startswith('Registering')
    with pytest.raises(ValueError):correct_b0_distortion(b,batch_lines=0)


def test_headless_import_and_same_grid_operation_need_no_desktop_qt_or_scipy(monkeypatch):
    import builtins
    original=builtins.__import__
    def guard(name,*args,**kwargs):
        if name.startswith(('redeem_desktop','PySide6','tkinter','scipy')):
            raise ImportError('test blocked optional/UI imports')
        return original(name,*args,**kwargs)
    b=bundle()
    monkeypatch.setattr(builtins,'__import__',guard)
    result=correct_b0_distortion(b)
    assert result.valid_mask.all()
    # A distinct map grid requires the explicit optional interpolation dependency.
    shifted=b.field_map.geometry.affine_xyz_to_world_mm.copy();shifted[:3,3]+=[.1,.1,.1]
    different=replace(b,field_map=replace(b.field_map,geometry=ImageGeometry(affine_xyz_to_world_mm=shifted,world_frame='scanner_xyz')))
    with pytest.raises(ImportError,match='optional CORE b0 extra'):correct_b0_distortion(different)


def test_explicit_magnitude_only_metadata_is_not_a_complex_phase_input():
    b=bundle()
    b=replace(b,image=replace(b.image,metadata={'real_only':True}))
    with pytest.raises(ValueError,match='including phase'):correct_b0_distortion(b)


def test_explicit_caller_prepared_amplitude_label_is_preserved_without_rescaling():
    b=bundle();b=replace(b,image=replace(b.image,units='SNR-scaled amplitude'))
    result=correct_b0_distortion(b)
    assert result.units=='SNR-scaled amplitude'
    np.testing.assert_allclose(result.corrected,b.image.data,atol=2e-14)
    literal=replace(b,image=replace(b.image,units='SNR'))
    with pytest.raises(ValueError,match='signal_domain_required'):correct_b0_distortion(literal)


def test_processing_identity_covers_transforms_validation_and_contracts():
    keys=b0_processing_identity()['implementation_sha256']
    assert {'b0.py','conjugate_phase.py','em/contracts.py','em/validation.py','contracts.py','reconstruction/fft.py'}==set(keys)
