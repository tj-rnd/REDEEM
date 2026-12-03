"""Numerical/metadata gates for the canonical EM input boundary."""
from dataclasses import replace

import numpy as np
import pytest

from redeem import ImageGeometry, ImageVolume
from redeem.em import CartesianEMEncoding, EMInput, OffResonanceMap, validate_em_input


def fixture(shape=(4,5,6)):
    affine = np.diag([2.,3.,4.,1.])
    affine[:3,3] = [13.,-17.,8.]
    geo = ImageGeometry(affine_xyz_to_world_mm=affine,world_frame="scanner_xyz")
    origin = (affine@np.r_[np.array(shape[::-1])//2,1])[:3]
    enc = CartesianEMEncoding(
        k_axes_cycles_per_m=tuple(np.fft.fftshift(np.fft.fftfreq(n,d=s*.001)) for n,s in zip(shape,[4,3,2])),
        effective_readout_times_s=(np.arange(shape[2])-shape[2]//2)*1e-5,
        readout_direction_world=np.array([1.,0,0]),fourier_origin_world_mm=origin,
        reference_frame_id="frame-1",frequency_reference_id="carrier-1",source_id="encoding-1")
    field = OffResonanceMap(values=np.zeros((3,4,5)),valid_mask=np.ones((3,4,5),bool),geometry=geo,
        units="Hz",reference_frame_id="frame-1",frequency_reference_id="carrier-1",source_id="map-1")
    return EMInput(image=ImageVolume(data=np.ones(shape,complex),units="brightness",geometry=geo),
        field_map=field,encoding=enc,image_source_id="image-1",image_reference_frame_id="frame-1",
        image_frequency_reference_id="carrier-1",registration_evidence="Known analytic geometry",
        intensity_domain="signal",correction_state="uncorrected")


def codes(bundle):
    return {e.code for e in validate_em_input(bundle).errors}


@pytest.mark.parametrize("shape",[(4,5,6),(3,3,7),(1,4,8)])
def test_regular_grids_and_valid_zero_field(shape):
    result=validate_em_input(fixture(shape))
    assert result.is_valid
    assert result.summary["field_valid_nodes"]==60
    assert result.summary["field_range_hz"]==[0.,0.]
    assert result.warnings[0].code=="measured_support_not_provided"


def test_oblique_reflected_geometry_and_readout_are_supported():
    b=fixture()
    rotation=np.array([[0.,-1,0],[1,0,0],[0,0,-1]])
    aff=b.image.geometry.affine_xyz_to_world_mm.copy()
    aff[:3]=rotation@aff[:3]
    geo=ImageGeometry(affine_xyz_to_world_mm=aff,world_frame="scanner_xyz")
    enc=replace(b.encoding,readout_direction_world=rotation@b.encoding.readout_direction_world,
        fourier_origin_world_mm=rotation@b.encoding.fourier_origin_world_mm)
    changed=replace(b,image=replace(b.image,geometry=geo),field_map=replace(b.field_map,geometry=geo),encoding=enc)
    assert validate_em_input(changed).is_valid


@pytest.mark.parametrize("change,code",[
    ({"correction_state":"b0_corrected"},"uncorrected_input_required"),
    ({"correction_state":"unknown"},"uncorrected_input_required"),
    ({"intensity_domain":"snr"},"signal_domain_required"),
    ({"image_reference_frame_id":"different session"},"reference_frame_mismatch"),
    ({"image_frequency_reference_id":"different carrier"},"frequency_reference_mismatch"),
    ({"support_source":"acquired"},"support_declaration_mismatch"),
])
def test_cross_input_associations_and_state_are_not_guessed(change,code):
    assert code in codes(replace(fixture(),**change))


@pytest.mark.parametrize("change,code",[
    ({"convention":"legacy"},"unsupported_convention"),
    ({"fourier_convention":"unscaled_fft"},"unsupported_convention"),
    ({"time_reference":"adc_start"},"unsupported_time_reference"),
    ({"readout_direction_world":np.array([-1.,0,0])},"readout_direction_mismatch"),
    ({"readout_direction_world":np.array([2.,0,0])},"readout_direction_mismatch"),
    ({"fourier_origin_world_mm":np.zeros(3)},"fourier_origin_mismatch"),
    ({"effective_readout_times_s":np.arange(6)*1e-5},"echo_centre_mismatch"),
    ({"effective_readout_times_s":np.arange(5)*1e-5},"readout_time_shape_mismatch"),
    ({"effective_readout_times_s":np.array([-3,-2,-1,0,2,3])*1e-5},"nonuniform_effective_readout"),
    ({"effective_readout_times_s":-np.array([-3,-2,-1,0,1,2])*1e-5},"nonuniform_effective_readout"),
])
def test_encoding_conventions_and_effective_time(change,code):
    b=fixture()
    assert code in codes(replace(b,encoding=replace(b.encoding,**change)))


@pytest.mark.parametrize("factor",[-1.,2*np.pi,.001])
def test_k_units_and_reversals_must_be_normalized_by_importer(factor):
    b=fixture()
    enc=replace(b.encoding,k_axes_cycles_per_m=tuple(k*factor for k in b.encoding.k_axes_cycles_per_m))
    assert "noncanonical_k_axis" in codes(replace(b,encoding=enc))


def test_acquired_only_k_axis_is_not_a_complete_working_grid():
    b=fixture()
    enc=replace(b.encoding,k_axes_cycles_per_m=(b.encoding.k_axes_cycles_per_m[0][:2],*b.encoding.k_axes_cycles_per_m[1:]))
    assert "working_grid_shape_mismatch" in codes(replace(b,encoding=enc))


def test_magnitude_missing_geometry_shear_and_world_convention_fail():
    b=fixture()
    assert "complex_image_required" in codes(replace(b,image=ImageVolume(data=np.ones(b.image.data.shape),representation="magnitude",geometry=b.image.geometry)))
    assert "geometry_required" in codes(replace(b,image=replace(b.image,geometry=None)))
    aff=b.image.geometry.affine_xyz_to_world_mm.copy();aff[0,1]=.4
    assert "nonorthogonal_grid" in codes(replace(b,image=replace(b.image,geometry=ImageGeometry(affine_xyz_to_world_mm=aff,world_frame="scanner_xyz"))))
    field=replace(b.field_map,geometry=replace(b.field_map.geometry,world_frame="RAS"))
    assert "world_frame_mismatch" in codes(replace(b,field_map=field))


def test_field_units_validity_and_source_arrays_are_preserved():
    b=fixture()
    assert "field_units_hz_required" in codes(replace(b,field_map=replace(b.field_map,units="T")))
    values=b.field_map.values.copy();valid=b.field_map.valid_mask.copy()
    values[0,0,0]=np.nan;valid[0,0,0]=False
    field=replace(b.field_map,values=values,valid_mask=valid)
    values[1,1,1]=99;valid[1,1,1]=False
    assert field.values[1,1,1]==0 and field.valid_mask[1,1,1]
    assert validate_em_input(replace(b,field_map=field)).is_valid
    assert np.isnan(field.values[0,0,0]) and not field.valid_mask[0,0,0]
    assert not field.values.flags.writeable and not field.valid_mask.flags.writeable
    with pytest.raises(ValueError,match="finite valid nodes"):
        replace(field,valid_mask=np.ones(field.values.shape,bool))


def test_measured_support_is_independent_of_full_grid_and_immutable():
    b=fixture();mask=np.ones(b.image.data.shape[:2],bool);mask[0]=False
    changed=replace(b,measured_mask_zy=mask,support_source="explicit analytic acquisition mask")
    mask[:]=False
    result=validate_em_input(changed)
    assert result.is_valid and not result.warnings
    assert result.summary["measured_readouts"]==15
    assert changed.image.data.shape==b.image.data.shape
    assert not changed.measured_mask_zy.flags.writeable
    with pytest.raises(ValueError,match="Measured mask"):
        replace(b,measured_mask_zy=np.ones((2,2),bool))


def test_report_has_actionable_errors_and_no_mutation():
    b=fixture();before=b.image.data.copy()
    report=validate_em_input(replace(b,correction_state="unknown"))
    assert not report.is_valid
    with pytest.raises(ValueError,match="uncorrected_input_required"):
        report.raise_for_errors()
    with pytest.raises(TypeError):report.summary["scope"]="success"
    np.testing.assert_array_equal(before,b.image.data)


def test_disjoint_valid_field_bounds_are_rejected_without_interpolation():
    b=fixture()
    affine=b.field_map.geometry.affine_xyz_to_world_mm.copy();affine[0,3]+=1000
    field=replace(b.field_map,geometry=ImageGeometry(affine_xyz_to_world_mm=affine,world_frame="scanner_xyz"))
    assert "field_domain_disjoint" in codes(replace(b,field_map=field))


def test_float32_mrd_precision_is_accepted_without_mutating_or_casting_inputs():
    b=fixture()
    c,s=np.cos(.37),np.sin(.37)
    rotation=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    aff=b.image.geometry.affine_xyz_to_world_mm.copy();aff[:3]=rotation@aff[:3]
    aff=aff.astype(np.float32)
    geo=ImageGeometry(affine_xyz_to_world_mm=aff,world_frame="scanner_xyz")
    centre=np.asarray(b.image.data.shape[::-1])//2
    enc=replace(b.encoding,k_axes_cycles_per_m=tuple(k.astype(np.float32) for k in b.encoding.k_axes_cycles_per_m),
        effective_readout_times_s=b.encoding.effective_readout_times_s.astype(np.float32),
        readout_direction_world=(aff[:3,0]/np.linalg.norm(aff[:3,0])).astype(np.float32),
        fourier_origin_world_mm=(aff@np.r_[centre,1]).astype(np.float32)[:3])
    changed=replace(b,image=replace(b.image,geometry=geo),field_map=replace(b.field_map,geometry=geo),encoding=enc)
    result=validate_em_input(changed)
    assert result.is_valid, result.errors
    assert changed.encoding.k_axes_cycles_per_m[1].dtype==np.float32


def test_half_precision_encoding_is_rejected_explicitly():
    b=fixture()
    with pytest.raises(ValueError,match="float32 precision"):
        replace(b.encoding,effective_readout_times_s=b.encoding.effective_readout_times_s.astype(np.float16))
