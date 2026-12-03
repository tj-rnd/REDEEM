"""Read explicitly selected noise records without treating flags as RF-off proof."""

import hashlib
from pathlib import Path

import numpy as np

from ..contracts import NoiseMeasurements
from .mrd_source import _Mrd2CartesianLattice, open_mrd_source
from .bandwidth import NoiseBandwidthError, _check_noise_dwell



def read_noise_mrd(path: Path, *, indices: tuple[int, ...] | None = None,
                   rf_off_evidence: str | None = None, dataset: str | None = None) -> NoiseMeasurements:
    """Read single-channel noise records, validating timing against imaging.

    indices are zero-based within the selected volume's noise records. RF-off evidence must
    identify the acquisition/source verification; a flag alone is insufficient.
    Missing receiver gain/preprocessing evidence remains the caller's concern.
    """
    import mrd

    path = Path(path)
    before = path.stat()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    rows, heads, imaging, lattice = [], [], None, None
    with open_mrd_source(path, dataset=dataset) as (reader, format_metadata):
        native_mrd2 = format_metadata['source_format'] == 'MRD2'
        header = reader.read_header()
        if header is None or len(header.encoding) != 1:
            raise ValueError('Noise reader requires one MRD encoding')
        for item in reader.read_data():
            if not isinstance(item, mrd.StreamItem.Acquisition):
                continue
            a = item.value
            if native_mrd2 and a.head.flags & mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA:
                continue
            if a.head.flags & mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT:
                rows.append(a.data.copy())
                heads.append(a.head)
                continue
            if imaging is None:
                imaging = a.head
                if native_mrd2 and imaging.center_sample is None:
                    lattice = _Mrd2CartesianLattice(header.encoding[0])
            if native_mrd2 and a.head.idx.set != imaging.idx.set:
                raise ValueError('Multiple MRD2 acquisition sets; select one set:N dataset')
            if lattice is not None:
                if a.head.center_sample is not None:
                    raise ValueError('MRD2 imaging records mix omitted and explicit readout centers')
                lattice.observe(a)
            elif native_mrd2 and a.head.center_sample is None:
                raise ValueError('MRD2 imaging records mix omitted and explicit readout centers')
    if lattice is not None:
        lattice.metadata()
    if native_mrd2 and imaging is not None:
        pairs = [(row, head) for row, head in zip(rows, heads) if head.idx.set == imaging.idx.set]
        rows = [row for row, _ in pairs]
        heads = [head for _, head in pairs]
    if not rows or imaging is None:
        raise ValueError('Expected noise-flagged and imaging readouts in the MRD')
    selected = tuple(range(len(rows))) if indices is None else indices
    if (not isinstance(selected, tuple) or not selected or
            any(type(i) is not int or not 0 <= i < len(rows) for i in selected) or
            len(set(selected)) != len(selected)):
        raise ValueError('Noise indices must be unique zero-based record indices')
    nx = int(header.encoding[0].encoded_space.matrix_size.x)
    for i in selected:
        head = heads[i]
        if rows[i].shape != (1, nx) or not np.isfinite(rows[i]).all():
            raise ValueError('Noise must be finite single-channel compatible readouts')
        _check_noise_dwell(head,imaging)
        center_matches = (head.center_sample == nx // 2 if lattice is None else head.center_sample is None)
        if (tuple(head.channel_order) != tuple(imaging.channel_order) or
                not center_matches or
                (head.discard_pre or 0) or (head.discard_post or 0) or
                (head.encoding_space_ref or 0)):
            raise ValueError('Noise/imaging dwell, channel, centre or preprocessing mismatch')
        unsupported = (mrd.AcquisitionFlags.IS_REVERSE | mrd.AcquisitionFlags.IS_NAVIGATION_DATA |
                       mrd.AcquisitionFlags.IS_PHASECORR_DATA)
        if head.flags & unsupported:
            raise ValueError('Noise readout has unsupported reversal/navigation/phase-correction flags')
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Noise source changed during reading')
    if rf_off_evidence is not None and not rf_off_evidence.strip():
        raise ValueError('RF-off evidence must be nonempty')
    return NoiseMeasurements(readouts=np.stack([rows[i][0] for i in selected]), source_id=digest,
        metadata={**{k:v for k,v in format_metadata.items() if k in ('source_format','source_dataset')}, 'origin': 'dedicated_rf_off' if rf_off_evidence else 'noise_flagged_unverified',
                  'rf_off_evidence': rf_off_evidence, 'source_path': str(path.resolve()),
                  'source_sha256': digest, 'matched_acquisition_sha256': digest,
                  'matched_acquisition_dataset': format_metadata.get('source_dataset'),
                  'selected_noise_indices_zero_based': selected,
                  'excluded_noise_indices_zero_based': tuple(i for i in range(len(rows)) if i not in selected),
                  'total_noise_records': len(rows), 'sample_time_ns': imaging.sample_time_ns,
                  'receiver_channel': tuple(imaging.channel_order),
                  'receiver_gain_check': 'not encoded; establish matching in source evidence',
                  'compatibility_checked': True})
