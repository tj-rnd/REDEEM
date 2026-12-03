"""Derived MRD acquisition subsets; never overwrite original acquisitions."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .mrd import read_mrd


RETROSPECTIVE_MARKER = 'REDEEM_retrospective_sampling_v1'


def write_undersampled_mrd(source_path: Path, output_path: Path, mask_zy: np.ndarray,
                          *, settings: dict | None = None,
                          expected_source_sha256: str | None = None) -> dict:
    """Write selected original records to a new MRD, with derived provenance.

    First scope: fully sampled single-coil Cartesian acquisition-only streams
    accepted by read_mrd. Preserve noise-labeled records without claiming RF-off
    validity. Excluded imaging records are omitted, not zero placeholders. Native
    geometry/encoding/record content and boundary flags are inherited; this is
    an indexed retrospective fixture, not a new scanner protocol. Existing
    outputs are rejected, and failed new files are removed.
    expected_source_sha256 can bind a mask preview to the source bytes before
    any output is created, preventing a changed input from being saved silently.
    """
    import mrd

    source_path, output_path = Path(source_path), Path(output_path)
    if source_path.resolve() == output_path.resolve() or output_path.exists():
        raise FileExistsError('Choose a new output path; original and existing files cannot be overwritten')
    from .mrd_source import mrd_format
    if mrd_format(source_path) != 'MRD2':
        raise ValueError('Retrospective export currently requires MRD2 binary input; MRD1 supports loading and normalization')
    source = read_mrd(source_path)
    if expected_source_sha256 is not None and source.metadata['source_sha256'] != expected_source_sha256:
        raise ValueError('Source changed since preview; reopen the input before saving')
    mask = np.asarray(mask_zy)
    if mask.dtype != np.bool_ or mask.shape != source.measured_mask.shape or not mask.any():
        raise ValueError('Mask must be nonempty boolean (z,y) matching the source')
    mask = mask.copy()
    if not source.measured_mask.all() or source.metadata['ignored_nonacquisition_items']:
        raise ValueError('MRD subset export requires a fully sampled acquisition-only source')
    header = copy.deepcopy(source.metadata['mrd_header'])
    record = {'kind': 'retrospective_undersampling', 'schema': 1,
              'source_sha256': source.metadata['source_sha256'],
              'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(),
              'shape_zy': list(mask.shape), 'retained_readouts': int(mask.sum()),
              'source_readouts': int(mask.size), 'settings': settings or {},
              'boundary_flags': 'inherited; indexed retrospective fixture'}
    if header.user_parameters is None:
        header.user_parameters = mrd.UserParametersType()
    header.user_parameters.user_parameter_string.append(mrd.UserParameterStringType(
        name=RETROSPECTIVE_MARKER, value=json.dumps(record, sort_keys=True)))
    source_size = source.metadata['source_size_bytes']
    source_mtime = source.metadata['source_mtime_ns']
    del source

    def selected(reader):
        for item in reader.read_data():
            if not isinstance(item, mrd.StreamItem.Acquisition):
                raise ValueError('Only acquisition stream items are supported for MRD subset export')
            a = item.value
            if a.head.flags & mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT or mask[a.head.idx.kspace_encode_step_2, a.head.idx.kspace_encode_step_1]:
                yield item

    # Exclusive creation prevents accidental overwrite, including concurrent writers.
    with output_path.open('xb') as stream:
        try:
            with mrd.BinaryMrdReader(str(source_path)) as reader, mrd.BinaryMrdWriter(stream) as writer:
                reader.read_header()
                writer.write_header(header)
                writer.write_data(selected(reader))
            stamp = source_path.stat()
            if stamp.st_size != source_size or stamp.st_mtime_ns != source_mtime:
                raise ValueError('Source changed during subset export')
        except Exception:
            stream.close()
            output_path.unlink()
            raise
    with output_path.open('rb') as stream:
        record['output_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return record
