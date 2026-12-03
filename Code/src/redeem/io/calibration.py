"""Explicit, exploratory noise-only MRD calibration matched to loaded imaging."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..contracts import CartesianKSpace, NoiseMeasurements
from .mrd_source import open_mrd_source
from .noise import _check_noise_dwell


def _hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _declaration(header):
    params = header.user_parameters
    rows = [p.value for p in params.user_parameter_string
            if p.name == 'REDEEM_MUST_source'] if params else []
    if len(rows) > 1:
        raise ValueError('Ambiguous calibration preprocessing declaration')
    return json.loads(rows[0]) if rows else None


def read_noise_calibration(path: Path, imaging: CartesianKSpace, *, dataset: str | None = None,
                           preprocessing_confirmation: str) -> NoiseMeasurements:
    """Read an explicitly supplied noise-only MRD without asserting RF-off proof.

    Samples must already have the imaging crop, phase/receiver processing and
    averaging scale. This function never crops, scales or phase-corrects them.
    The caller confirms preprocessing; encoded timing/channel/layout and known
    conversion declarations are checked. Unknown hardware gain remains exploratory.
    """
    import mrd

    if not isinstance(imaging, CartesianKSpace):
        raise TypeError('imaging must be CartesianKSpace')
    if not isinstance(preprocessing_confirmation, str) or not preprocessing_confirmation.strip():
        raise ValueError('Confirm that calibration preprocessing matches imaging')
    first = imaging.metadata.get('mrd_first_imaging_header')
    imaging_sha = imaging.metadata.get('source_sha256')
    if first is None or not imaging_sha:
        raise ValueError('Supplied MRD calibration requires MRD imaging metadata')
    image_path = Path(imaging.metadata['source_path'])
    if _hash(image_path) != imaging_sha:
        raise ValueError('Input file changed; reopen it before normalization')
    path = Path(path); before = path.stat(); digest = _hash(path)
    rows = []
    with open_mrd_source(path, dataset=dataset) as (reader, metadata):
        header = reader.read_header()
        if header is None or len(header.encoding) != 1:
            raise ValueError('Calibration requires one MRD encoding')
        nx = imaging.data.shape[-1]
        if int(header.encoding[0].encoded_space.matrix_size.x) != nx:
            raise ValueError('Calibration and imaging readout lengths differ')
        supplied = _declaration(header)
        acquired = _declaration(imaging.metadata['mrd_header'])
        checks = ['readout length', 'channel', 'exact native dwell', 'centre/discards/flags']
        if supplied is not None or acquired is not None:
            if supplied is None or acquired is None:
                raise ValueError('Calibration preprocessing declaration does not match imaging')
            for key in ('mat_sha256', 'variant', 'repeats_combined', 'scanner_fov_shift_xyz_mm',
                        'encoded_fov_read_phase_partition_mm', 'imaging_crop_zero_based'):
                if key not in supplied or supplied[key] != acquired.get(key):
                    raise ValueError('Calibration preprocessing mismatch: ' + key)
            if (supplied.get('role') != 'derived calibration only' or
                    supplied.get('calibration_noise_crop_zero_based') != acquired['imaging_crop_zero_based'] or
                    not np.isclose(supplied.get('noise_amplitude_multiplier', np.nan),
                                   1/np.sqrt(acquired['repeats_combined']), rtol=1e-12, atol=0)):
                raise ValueError('Calibration crop or averaging-scale declaration mismatch')
            checks.append('declared source/variant/crop/averaging scale')
        for item in reader.read_data():
            if not isinstance(item, mrd.StreamItem.Acquisition):
                raise ValueError('Calibration file must contain only noise acquisitions')
            a = item.value; head = a.head
            if not head.flags & mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT:
                raise ValueError('Choose a noise-only calibration file')
            if a.data.shape != (1, nx) or not np.isfinite(a.data).all():
                raise ValueError('Calibration requires finite single-channel readouts on the imaging grid')
            _check_noise_dwell(head,first)
            if (tuple(head.channel_order) != tuple(first.channel_order) or
                    head.center_sample != first.center_sample or head.center_sample != nx//2 or
                    (head.discard_pre or 0) or (head.discard_post or 0) or
                    (head.encoding_space_ref or 0)):
                raise ValueError('Calibration/imaging dwell, channel, centre or preprocessing mismatch')
            unsupported = (mrd.AcquisitionFlags.IS_REVERSE | mrd.AcquisitionFlags.IS_NAVIGATION_DATA |
                           mrd.AcquisitionFlags.IS_PHASECORR_DATA)
            if head.flags & unsupported or a.trajectory is not None and np.size(a.trajectory):
                raise ValueError('Calibration has unsupported reversal/navigation/phase/trajectory preprocessing')
            rows.append(a.data[0].copy())
    if len(rows) < 2:
        raise ValueError('Calibration requires at least two noise readouts')
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or _hash(path) != digest:
        raise ValueError('Calibration file changed during reading')
    return NoiseMeasurements(readouts=np.stack(rows), source_id=digest, metadata={
        'origin': 'supplied_exploratory', 'compatibility_checked': True,
        'preprocessing_confirmation': preprocessing_confirmation.strip(),
        'compatibility_checks': checks, 'preprocessing_declaration': supplied,
        'source_path': str(path.resolve()), 'source_sha256': digest,
        'source_format': metadata['source_format'], 'source_dataset': metadata.get('source_dataset'),
        'matched_acquisition_sha256': imaging_sha,
        'matched_acquisition_dataset': imaging.metadata.get('source_dataset'),
        'sample_time_ns': first.sample_time_ns,
        'native_sample_time_us': getattr(first, '_mrd1_sample_time_us', None),
        'receiver_channel': tuple(first.channel_order), 'total_noise_records': len(rows),
        'samples_used_as_stored': True, 'additional_amplitude_multiplier': 1.0,
        'rf_off_evidence': None,
        'warning': 'Supplied exploratory calibration; receiver gain and RF-off provenance not independently verified'})



def read_associated_noise_calibration(imaging: CartesianKSpace) -> NoiseMeasurements | None:
    """Use a portable, content-bound noise association beside the input, if present.

    An association identifies prepared input data, not RF-off/gain certification.
    Explicitly selected calibration can override it. Malformed, changed or
    mismatched associations fail rather than silently selecting other noise.
    """
    source = imaging.metadata.get('source_path')
    if not source:return None
    acquisition_path = Path(source)
    association = acquisition_path.with_suffix('.noise.json')
    if not association.is_file():return None
    payload = association.read_bytes()
    record = json.loads(payload)
    if not isinstance(record, dict) or record.get('schema') != 1:
        raise ValueError('Unsupported input noise association schema')
    if (record.get('imaging_sha256') != imaging.metadata.get('source_sha256') or
            record.get('imaging_dataset') != imaging.metadata.get('source_dataset')):
        raise ValueError('Noise association belongs to a different imaging file or dataset')
    name = record.get('noise_file')
    if (not isinstance(name, str) or name in ('', '.', '..') or
            '/' in name or chr(92) in name or ':' in name):
        raise ValueError('Associated noise file must be a filename beside the input')
    noise_path = acquisition_path.parent/name
    if noise_path.resolve().parent != acquisition_path.resolve().parent:
        raise ValueError('Associated noise file must stay beside the input')
    noise = read_noise_calibration(noise_path, imaging, dataset=record.get('noise_dataset'),
        preprocessing_confirmation=record.get('preprocessing_confirmation'))
    if noise.source_id != record.get('noise_sha256'):
        raise ValueError('Associated calibration changed; update its input association before using it')
    if association.read_bytes() != payload:
        raise ValueError('Noise association changed during reading')
    return NoiseMeasurements(readouts=noise.readouts, source_id=noise.source_id, metadata={
        **noise.metadata, 'calibration_selection':'input_association',
        'measurement_role':'Prepared noise measurements associated with the input',
        'association_path':str(association.resolve()),
        'association_sha256':hashlib.sha256(payload).hexdigest(),
        'association_provenance':record.get('provenance')})
