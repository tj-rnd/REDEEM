"""Limited, audited MRD2→MRD1 acquisition-copy utility for development fixtures."""
from pathlib import Path
import hashlib
import shutil
import tempfile
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import get_args, get_origin, get_type_hints
import numpy as np
from .mrd_source import mrd_format


def _header_value(value, target):
    """Map SDK header fields by schema names, rejecting unrepresentable metadata.

    Upstream mrd2→MRD1 header converter constructs required XSD dataclasses without
    arguments, incompatible with pinned ismrmrd 1.15. This uses their actual types.
    """
    if value is None:return None
    args=get_args(target)
    if get_origin(target) is list:
        return [_header_value(v,args[0]) for v in value]
    if args:
        target=next(t for t in args if t is not type(None))
    if isinstance(value,Enum):
        key=value.name.replace('_','').lower()
        matches=[v for v in target if v.name.replace('_','').lower()==key or str(v.value).replace('_','').lower()==key]
        if not matches:raise ValueError('Unsupported MRD1 header enumeration: '+value.name)
        return matches[0]
    if is_dataclass(target):
        normalize=lambda n:n.replace('_','').lower()
        source={normalize(k):(k,v) for k,v in vars(value).items()}
        types=get_type_hints(target);result={};used=set()
        for field in fields(target):
            key=normalize(field.name)
            if key in source:
                name,v=source[key];used.add(key)
                if isinstance(v,Enum) and v.name=='NOACCELERATION':
                    factor=value.acceleration_factor
                    if factor.kspace_encoding_step_1!=1 or factor.kspace_encoding_step_2!=1:
                        raise ValueError('No-acceleration calibration mode disagrees with acceleration factors')
                    continue # MRD1 represents no acceleration with factors 1 and absent mode.
                if v is not None:result[field.name]=_header_value(v,types[field.name])
        extra=[name for key,(name,v) in source.items() if key not in used and v is not None and (not isinstance(v,(list,tuple)) or len(v)>0)]
        if extra:raise ValueError('MRD1 cannot represent header fields: '+', '.join(extra))
        return target(**result)
    if isinstance(value,(str,int,float,bool,bytes)):
        return value
    raise ValueError('Unsupported MRD1 header value type: '+type(value).__name__)


def convert_mrd2_to_mrd1(source: Path, output: Path) -> dict:
    """Copy header/acquisition records, including noise, into new /dataset HDF5.

    This is not a general export API: reject non-acquisition items, phase/frequency
    corrections and timestamps outside uint32 milliseconds. Rounded standard clock
    fields declare their tick unit in XML; exact original ns live in a small
    auxiliary HDF5 provenance array, without replacing standard acquisitions.
    Original bytes are untouched; data/trajectory samples and flags are retained.
    """
    import mrd
    import ismrmrd
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or output.exists():
        raise FileExistsError('Original and existing files cannot be overwritten')
    if mrd_format(source) != 'MRD2':
        raise ValueError('Conversion source must be an MRD2 binary stream')
    stamp = source.stat()
    with source.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    count = noise = 0
    timestamps=[]
    tick_ns=1_000_000
    with tempfile.TemporaryDirectory(prefix='redeem-mrd1-') as temporary:
        staged = Path(temporary)/'copy.h5'
        with mrd.BinaryMrdReader(str(source), skip_completed_check=True) as reader:
            header = reader.read_header()
            if header is None:
                raise ValueError('Conversion requires an MRD2 header')
            with ismrmrd.Dataset(str(staged), 'dataset', create_if_needed=True) as writer:
                legacy_header=_header_value(header, ismrmrd.xsd.ismrmrdHeader)
                if legacy_header.userParameters is None:legacy_header.userParameters=ismrmrd.xsd.userParametersType()
                marker='REDEEM_MRD1_timestamp_tick_ns'
                if any(p.name==marker for p in legacy_header.userParameters.userParameterLong):
                    raise ValueError('Source already contains an MRD1 timestamp-unit declaration')
                legacy_header.userParameters.userParameterLong.append(ismrmrd.xsd.userParameterLongType(name=marker,value=tick_ns))
                legacy_header.userParameters.userParameterString.append(ismrmrd.xsd.userParameterStringType(name='REDEEM_MRD2_exact_timestamps',value='redeem_provenance/timestamps_ns'))
                writer.write_xml_header(ismrmrd.xsd.ToXML(legacy_header))
                for item in reader.read_data():
                    if not isinstance(item, mrd.StreamItem.Acquisition):
                        raise ValueError('Fixture conversion supports acquisition records only')
                    a = item.value; h = a.head
                    if a.phase is not None or h.acquisition_center_frequency is not None:
                        raise ValueError('MRD1 fixture conversion cannot represent phase/frequency corrections')
                    times=[h.acquisition_time_stamp_ns or 0,*h.physiology_time_stamp_ns]
                    if len(h.physiology_time_stamp_ns)>3 or any(not 0<=t or (t+tick_ns//2)//tick_ns>2**32-1 for t in times):
                        raise ValueError('MRD1 fixture timestamps must fit uint32 millisecond ticks')
                    if a.data.dtype != np.complex64 or a.data.ndim != 2:
                        raise ValueError('Conversion requires complex64 channel/readout arrays')
                    channels, samples = a.data.shape
                    order = list(h.channel_order) or list(range(channels))
                    if len(order) != channels or len(set(order)) != channels or any(not 0 <= c < 1024 for c in order):
                        raise ValueError('Invalid MRD2 receiver channel identities')
                    dwell = float(h.sample_time_ns or 0)
                    if dwell <= 0 or round(float(np.float32(dwell/1000))*1000) != dwell:
                        raise ValueError('MRD1 float32 dwell time would change integer nanoseconds')
                    head = ismrmrd.AcquisitionHeader()
                    head.version = 1; head.flags = int(h.flags)
                    head.measurement_uid = h.measurement_uid
                    head.scan_counter = h.scan_counter or 0
                    head.acquisition_time_stamp=((h.acquisition_time_stamp_ns or 0)+tick_ns//2)//tick_ns
                    for i,t in enumerate(h.physiology_time_stamp_ns):head.physiology_time_stamp[i]=(t+tick_ns//2)//tick_ns
                    timestamps.append([h.acquisition_time_stamp_ns or 0,*(list(h.physiology_time_stamp_ns)+[0]*3)[:3]])
                    head.number_of_samples = samples
                    head.active_channels = channels; head.available_channels = max(order)+1
                    for c in order: head.channel_mask[c//64] |= 1 << (c % 64)
                    # MRD1 stores channels in increasing mask order.
                    if order != sorted(order):
                        raise ValueError('Unsorted receiver channels require an explicit reordering policy')
                    for name in ('discard_pre','discard_post','center_sample','encoding_space_ref'):
                        setattr(head, name, getattr(h,name) or 0)
                    head.sample_time_us = dwell/1000
                    for name in ('position','read_dir','phase_dir','slice_dir','patient_table_position'):
                        getattr(head,name)[:] = getattr(h,name)
                    for name in ('kspace_encode_step_1','kspace_encode_step_2','average','slice','contrast','phase','repetition','set','segment'):
                        setattr(head.idx,name,getattr(h.idx,name) or 0)
                    for src, dst in ((h.idx.user,head.idx.user),(h.user_int,head.user_int),(h.user_float,head.user_float)):
                        if len(src)>len(dst):raise ValueError('MRD1 user field capacity exceeded')
                        for i,value in enumerate(src):dst[i]=value
                    trajectory = a.trajectory
                    if trajectory is not None and trajectory.size:
                        if trajectory.ndim!=2 or trajectory.shape[1]!=samples:
                            raise ValueError('MRD2 trajectory must have shape (dimensions,samples)')
                        head.trajectory_dimensions=trajectory.shape[0]
                    record=ismrmrd.Acquisition(head)
                    record.data[:]=a.data
                    if head.trajectory_dimensions:record.traj[:]=trajectory.T
                    writer.append_acquisition(record)
                    count+=1;noise+=int(bool(h.flags & mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT))
        import h5py
        with h5py.File(staged,'r+') as f:
            f['dataset'].create_dataset('redeem_provenance/timestamps_ns',data=np.asarray(timestamps,dtype=np.uint64))
        after=source.stat()
        if (stamp.st_size,stamp.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise ValueError('Source changed during conversion')
        output.parent.mkdir(parents=True,exist_ok=True)
        owned=False
        try:
            with output.open('xb') as target:
                owned=True
                with staged.open('rb') as stream:shutil.copyfileobj(stream,target)
        except BaseException:
            if owned:output.unlink(missing_ok=True)
            raise
    with output.open('rb') as stream:out_digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return {'source_sha256':digest,'output_sha256':out_digest,'source_format':'MRD2',
            'output_format':'MRD1','source_dataset':'dataset','acquisition_records':count,
            'noise_records':noise,'timestamp_policy':'Standard milliseconds rounded; exact MRD2 ns retained in dataset/redeem_provenance/timestamps_ns'}
