"""Exact model pair and provenance validation without a model/GPU dependency."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from redeem import ImageVolume, denoise_snraware
from redeem.execution.tyger import file_hash


def image():
    rng=np.random.default_rng(37)
    return ImageVolume(data=rng.normal(size=(3,24,32))+1j*rng.normal(size=(3,24,32)),units='SNR',
        metadata={'normalization':{'method':'noise_profile_snr_fft','fully_sampled':True,'origin':'dedicated_rf_off'}})


class Worker:
    model_sha256='a'*64

    def __init__(self, change=None):self.change=change

    def run_inference(self,path,directory,worker):
        a=np.load(path,allow_pickle=False)
        meta={'model_sha256':self.model_sha256,'input_payload_sha256':file_hash(path),
              'input_array_sha256':hashlib.sha256(a.tobytes()).hexdigest(),'input_unchanged_by_apply_model':True,
              'cutout':[64,64,16],'overlap':[16,16,8],'batch_size':2,'scaling_factor':1.,'g_factor':'unity'}
        bundle={'returned_original':a.copy(),'denoised':a*.9,'metadata_json':meta}
        if self.change:self.change(bundle)
        bundle['metadata_json']=np.array(json.dumps(bundle['metadata_json']))
        p=directory/'results.npz';np.savez(p,**bundle)
        return p,{'run_id':'test'}


def test_exact_cast_pair_original_geometry_units_and_no_gui_import(tmp_path):
    a=image();before=a.data.copy()
    r=denoise_snraware(a,runtime=Worker(),run_directory=tmp_path)
    assert r.non_denoised is a
    np.testing.assert_array_equal(r.denoising_pair.input_image.data,a.data.astype(np.complex64))
    assert r.denoising_pair.output_image.data.dtype==np.complex64
    assert r.denoising_pair.input_image.units==r.denoising_pair.output_image.units=='SNR'
    np.testing.assert_array_equal(a.data,before)
    assert not r.provenance['denoising']['normalization_repeated']


@pytest.mark.parametrize('change',[
    lambda b:b['returned_original'].__setitem__((0,0,0),0),
    lambda b:b.update(denoised=b['denoised'].real),
    lambda b:b.update(denoised=b['denoised'][:1]),
    lambda b:b['denoised'].__setitem__((0,0,0),np.nan),
    lambda b:b['metadata_json'].update(model_sha256='b'*64),
    lambda b:b['metadata_json'].update(input_payload_sha256='b'*64),
    lambda b:b['metadata_json'].update(input_array_sha256='b'*64),
    lambda b:b['metadata_json'].update(scaling_factor=2),
    lambda b:b['metadata_json'].update(input_unchanged_by_apply_model=False),
])
def test_invalid_pair_or_provenance_is_rejected(tmp_path,change):
    with pytest.raises(ValueError):denoise_snraware(image(),runtime=Worker(change),run_directory=tmp_path)


def test_unsupported_input_and_changed_directory_rejected_before_execution(tmp_path):
    with pytest.raises(ValueError,match='SNR'):
        denoise_snraware(ImageVolume(data=np.ones((2,8,8),complex)),runtime=None,run_directory=tmp_path)
    other=ImageVolume(data=image().data,units='SNR',metadata={'normalization':{'method':'noise_profile_snr_pocs'}})
    with pytest.raises(ValueError,match='fully sampled FFT'):
        denoise_snraware(other,runtime=None,run_directory=tmp_path)
    denoise_snraware(image(),runtime=Worker(),run_directory=tmp_path)
    different=ImageVolume(data=image().data*2,units='SNR',metadata=image().metadata)
    with pytest.raises(ValueError,match='different inference input'):
        denoise_snraware(different,runtime=None,run_directory=tmp_path)


@pytest.mark.parametrize('units,calibration', [('brightness',{}),('SNR',{'method':'noise_profile_snr_pocs'})])
def test_explicit_unverified_input_preserves_values_units_and_warning(tmp_path,units,calibration):
    from redeem.denoising.snraware import snraware_request_identity,snraware_input_warning
    from redeem import TygerRuntime
    base=image()
    raw=ImageVolume(data=base.data*7,units=units,metadata={'normalization':calibration})
    with pytest.raises(ValueError):denoise_snraware(raw,runtime=Worker(),run_directory=tmp_path)
    result=denoise_snraware(raw,runtime=Worker(),run_directory=tmp_path,allow_unverified_input=True)
    np.testing.assert_array_equal(result.denoising_pair.input_image.data,raw.data.astype(np.complex64))
    assert result.denoising_pair.output_image.units==units
    assert result.provenance['denoising']['input_warning']==snraware_input_warning(raw)
    assert not result.provenance['denoising']['normalization_repeated']
    runtime=TygerRuntime(server_url='https://example.invalid',image='worker',model_sha256='a'*64)
    identity=snraware_request_identity(raw,runtime,allow_unverified_input=True)
    other=ImageVolume(data=raw.data,units='other',metadata=raw.metadata)
    assert identity!=snraware_request_identity(other,runtime,allow_unverified_input=True)
    with pytest.raises(TypeError):denoise_snraware(raw,runtime=Worker(),run_directory=tmp_path,allow_unverified_input='yes')
