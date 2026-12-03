"""Windows path budgets, atomicity and completed-cache compatibility; no inference."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pytest
from redeem._storage_paths import io_path, display_path, path_units
from redeem.execution.tyger import atomic_write, write_json
from redeem.result_paths import result_directory, write_result_identity, MAX_RESULT_PATH_UNITS, RESULT_CHILD_BUDGET


def directory_at(root, units):
    # Use only this test's workspace; each path component stays below 255 units.
    remaining=units-path_units(root.absolute())-1
    assert remaining>0
    path=root/('x'*remaining)
    io_path(path).mkdir(parents=True)
    return path


def test_atomic_replace_preserves_old_record_on_writer_failure(tmp_path):
    path=tmp_path/'state.json';write_json(path,{'before':True})
    def broken(stream):
        stream.write(b'incomplete');raise OSError('simulated disk failure')
    with pytest.raises(OSError):atomic_write(path,broken)
    assert json.loads(path.read_text())=={'before':True}
    assert not list(tmp_path.glob('.w-*'))


@pytest.mark.skipif(os.name!='nt',reason='Native Win32 long-path behavior')
def test_native_222_character_directory_short_temporary_and_deeper_legacy(tmp_path,monkeypatch):
    from redeem.execution import tyger
    folder=directory_at(tmp_path,222);observed=[];real=tyger.os.replace
    def capture(source,target):
        observed.append((Path(source),Path(target)));return real(source,target)
    monkeypatch.setattr(tyger.os,'replace',capture)
    write_json(folder/'pair.json',{'identity':'synthetic, not an execution record'})
    assert json.loads((folder/'pair.json').read_text())['identity'].startswith('synthetic')
    temporary,destination=observed[-1]
    assert temporary.parent==io_path(folder) and path_units(temporary)<260
    assert len(temporary.name)<20 and not list(io_path(folder).glob('.w-*'))
    deep=directory_at(tmp_path,280)
    write_json(deep/'metadata.json',{'deep':True})
    assert json.loads(io_path(deep/'metadata.json').read_text())=={'deep':True}


def test_budget_retains_timestamp_and_both_ends_of_long_readable_label(tmp_path):
    root=tmp_path/'Results';root.mkdir()
    label='Acquisition_'+'a'*90+'_SNRAware_large_SNR'
    path=result_directory(root,'a'*64,label)
    assert path_units(path.absolute())+1+RESULT_CHILD_BUDGET<=MAX_RESULT_PATH_UNITS
    assert path.name.startswith('Acquisition_') and '_SNR__' in path.name
    assert not path.exists() # a lookup must never create or run anything


@pytest.mark.skipif(os.name!='nt',reason='Native legacy cache path')
def test_completed_reconstruction_over_260_chars_reuses_without_rewrite(tmp_path):
    from redeem import CartesianKSpace,ReconstructionStore,reconstruct_fft
    source=CartesianKSpace(data=np.ones((2,4,8),np.complex64),measured_mask=np.ones((2,4),bool))
    store=ReconstructionStore(tmp_path);expected,info=store.get_or_compute(source,'fft',lambda:reconstruct_fft(source))
    original=Path(info['path']);target=tmp_path/('legacy_'+ 'y'*(280-path_units(tmp_path.absolute())-8))
    original.rename(io_path(target))
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in io_path(target).iterdir()}
    actual,reuse=ReconstructionStore(tmp_path).get_or_compute(source,'fft',lambda:pytest.fail('No FFT'),saved_only=True)
    assert reuse['origin']=='disk' and display_path(reuse['path'])==target
    np.testing.assert_array_equal(actual.non_denoised.data,expected.non_denoised.data)
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in io_path(target).iterdir()}



@pytest.mark.skipif(os.name!='nt',reason='Native deep-root compatibility lookup')
def test_legacy_compatible_cache_is_checked_before_new_name_budget(tmp_path):
    from redeem import CartesianKSpace,ReconstructionStore,reconstruct_fft
    source=CartesianKSpace(data=np.ones((2,4,8),np.complex64),measured_mask=np.ones((2,4),bool))
    old=ReconstructionStore(tmp_path/'seed')
    old._implementation['source']['store.py']='historical-persistence-only'
    expected,info=old.get_or_compute(source,'fft',lambda:reconstruct_fft(source))
    deep_root=directory_at(tmp_path,180)
    destination=deep_root/('legacy_'+ 'z'*90)
    original=Path(info['path'])
    assert original.resolve().is_relative_to(tmp_path.resolve())
    assert destination.absolute().is_relative_to(tmp_path.absolute())
    io_path(original).rename(io_path(destination))
    actual,reuse=ReconstructionStore(deep_root).get_or_compute(source,'fft',lambda:pytest.fail('No solver'),saved_only=True)
    assert reuse['origin']=='disk' and display_path(reuse['path'])==destination
    np.testing.assert_array_equal(actual.non_denoised.data,expected.non_denoised.data)
