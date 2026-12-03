"""Read one supported Cartesian volume from MRD1 HDF5 or MRD2 binary."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..contracts import CartesianKSpace
from .mrd_source import _Mrd2CartesianLattice, mrd_format, open_mrd_source


def is_mrd_file(path: Path) -> bool:
    """Recognize MRD2 binary or an HDF5 container independently of filename."""
    return mrd_format(path) is not None


def read_mrd(path: Path, *, support_policy: str = "records", dataset: str | None = None) -> CartesianKSpace:
    """Read MRD1 HDF5 or MRD2 centered single-coil Cartesian data.

    dataset selects an MRD1 group or an explicit MRD2 imaging set as
    set:N. Multiple MRD2 sets require a separate selection for each volume.
    For omitted MRD2 readout centers, validate the full reported trajectory
    and preserve its signed lattice and origin for FFT reconstruction.

    Uses the optional MRD 2.2.1 SDK. No cropping, oversampling removal, readout
    reversal, coil combination, calibration, or phase correction is performed.
    ``records`` trusts acquisition records. ``nonzero_lines`` is an explicit
    legacy-export heuristic: exclude exactly-zero readouts and label the mask
    inferred, retaining the original record mask. Near-zero values are retained.
    ``auto`` uses records for a validated REDEEM retrospective subset marker,
    otherwise the legacy nonzero-line policy. CORE still defaults to records.
    Missing readouts remain zero. The records policy preserves acquired zeros;
    the inference policy excludes them under its explicitly recorded assumption.
    The native header and first imaging header are retained in metadata. No
    affine is guessed from absent orientation vectors. Explicit trajectory
    arrays do not override the header's Cartesian encoding and remain available
    in the identified original source. Source bytes are never modified.
    """
    import mrd

    if support_policy not in ("records", "nonzero_lines", "auto"):
        raise ValueError("support_policy must be records, nonzero_lines, or auto")
    path = Path(path)
    before = path.stat()
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    count = noise_count = ignored = zero_readouts = 0
    first = volume_key = lattice = None
    dummy_readouts = 0
    noise_sets = {}
    # Keep early validation errors instead of masking them with the SDK's
    # 'closed before all data consumed' error. Success still consumes the stream.
    with open_mrd_source(path, dataset=dataset) as (reader, format_metadata):
        native_mrd2 = format_metadata['source_format'] == 'MRD2'
        header = reader.read_header()
        if header is None or len(header.encoding) != 1:
            raise ValueError("MRD input requires exactly one encoding")
        retrospective = None
        if header.user_parameters:
            markers = [p.value for p in header.user_parameters.user_parameter_string
                       if p.name in ('REDEEM_retrospective_sampling_v1',
                                     'FLOW_retrospective_sampling_v1')]
            if markers:
                if len(markers) != 1:
                    raise ValueError('Duplicate REDEEM retrospective support markers')
                retrospective = json.loads(markers[0])
                if not isinstance(retrospective, dict) or retrospective.get('schema') != 1:
                    raise ValueError('Unsupported REDEEM retrospective support marker')
        if support_policy == 'auto':
            support_policy = 'records' if retrospective is not None else 'nonzero_lines'
        system = header.acquisition_system_information
        if system is not None and system.receiver_channels not in (None, 1):
            raise ValueError("Only single-coil MRD input is supported")
        encoding = header.encoding[0]
        if encoding.trajectory != mrd.Trajectory.CARTESIAN:
            raise ValueError("Only Cartesian MRD input is supported")
        matrix, recon = encoding.encoded_space.matrix_size, encoding.recon_space.matrix_size
        shape = (int(matrix.z), int(matrix.y), int(matrix.x))
        if any(n <= 0 for n in shape):
            raise ValueError("MRD encoded dimensions must be positive")
        if shape != (int(recon.z), int(recon.y), int(recon.x)):
            raise ValueError("Cropping, oversampling, or differing reconstruction matrices are unsupported")
        for name, length in [("kspace_encoding_step_1", shape[1]), ("kspace_encoding_step_2", shape[0])]:
            limit = getattr(encoding.encoding_limits, name)
            if limit is not None and (limit.center != length // 2 or limit.maximum >= length):
                raise ValueError("MRD encoding limits require unsupported index offsets")
        data = np.zeros(shape, dtype=np.complex64)
        mask = np.zeros(shape[:2], dtype=bool)
        for item in reader.read_data():
            if not isinstance(item, mrd.StreamItem.Acquisition):
                ignored += 1
                continue
            acquisition = item.value
            head = acquisition.head
            if native_mrd2 and head.flags & mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA:
                dummy_readouts += 1
                continue
            if head.flags & mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT:
                if native_mrd2:
                    noise_sets[head.idx.set] = noise_sets.get(head.idx.set, 0) + 1
                else:
                    noise_count += 1
                continue
            unsupported = (mrd.AcquisitionFlags.IS_REVERSE | mrd.AcquisitionFlags.IS_NAVIGATION_DATA |
                           mrd.AcquisitionFlags.IS_PHASECORR_DATA | mrd.AcquisitionFlags.IS_PARALLEL_CALIBRATION)
            if head.flags & unsupported:
                raise ValueError("Reversed, navigator, phase-correction, or calibration-only readouts are unsupported")
            if acquisition.data.shape != (1, shape[2]):
                raise ValueError("Expected single-coil MRD readouts matching the encoded readout length")
            if (head.encoding_space_ref or 0) != 0 or (head.discard_pre or 0) or (head.discard_post or 0):
                raise ValueError("Multiple encodings and readout cropping are unsupported")
            if native_mrd2 and head.center_sample is None:
                if first is not None and first.center_sample is not None:
                    raise ValueError("MRD2 imaging records mix omitted and explicit readout centers")
                if lattice is None:
                    lattice = _Mrd2CartesianLattice(encoding)
                lattice.observe(acquisition)
            elif head.center_sample != shape[2] // 2:
                raise ValueError("Readout center does not match the centered FFT convention")
            elif lattice is not None:
                raise ValueError("MRD2 imaging records mix omitted and explicit readout centers")
            if acquisition.phase is not None:
                raise ValueError("Acquisition phase offsets require a separate preprocessing contract")
            idx = head.idx
            key = tuple(getattr(idx, name) or 0 for name in ("average", "slice", "contrast", "phase", "repetition", "set", "segment")) + tuple(idx.user)
            if first is None:
                first, volume_key = head, key
            if native_mrd2 and idx.set != first.idx.set:
                raise ValueError("Multiple MRD2 acquisition sets; select one set:N dataset")
            if key != volume_key:
                raise ValueError("Multiple volumes, contrasts, slices, averages, or segments are unsupported")
            if (getattr(head, '_mrd1_sample_time_us', None) != getattr(first, '_mrd1_sample_time_us', None) or
                    head.sample_time_ns != first.sample_time_ns or tuple(head.channel_order) != tuple(first.channel_order)):
                raise ValueError("MRD imaging readouts must have consistent dwell time and receiver channel")
            if not np.isfinite(acquisition.data).all():
                raise ValueError("MRD readouts must contain finite values")
            for name in ("position", "read_dir", "phase_dir", "slice_dir"):
                if not np.isfinite(getattr(head, name)).all() or not np.array_equal(getattr(head, name), getattr(first, name)):
                    raise ValueError("Varying or nonfinite acquisition geometry is unsupported")
            z, y = idx.kspace_encode_step_2, idx.kspace_encode_step_1
            if z is None or y is None or not (0 <= z < shape[0] and 0 <= y < shape[1]):
                raise ValueError("Missing or out-of-bounds MRD encoding indices")
            for index, name in [(y, "kspace_encoding_step_1"), (z, "kspace_encoding_step_2")]:
                limit = getattr(encoding.encoding_limits, name)
                if limit is not None and not (limit.minimum <= index <= limit.maximum) and not (
                    support_policy == "nonzero_lines" and not np.any(acquisition.data)
                ):
                    raise ValueError("Readout lies outside declared encoding limits; verify exporter support/placeholder conventions")
            if mask[z, y]:
                raise ValueError("Repeated MRD readouts require an explicit combination policy")
            data[z, y] = acquisition.data[0]
            mask[z, y] = True
            count += 1
            zero_readouts += int(not np.any(acquisition.data))
    if not count:
        raise ValueError("MRD file contains no supported imaging acquisitions for the selection")
    if native_mrd2:
        noise_count = noise_sets.get(first.idx.set, 0)
        format_metadata['ignored_dummy_readouts'] = dummy_readouts
    if lattice is not None:
        format_metadata['mrd2_cartesian_lattice'] = lattice.metadata()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("MRD source changed during reading")
    recorded_mask = mask.copy()
    recorded_mask.setflags(write=False)
    if retrospective is not None and (
        retrospective.get('mask_sha256') != hashlib.sha256(recorded_mask.tobytes()).hexdigest()
        or retrospective.get('retained_readouts') != int(recorded_mask.sum())
        or retrospective.get('shape_zy') != list(recorded_mask.shape)
    ):
        raise ValueError('REDEEM retrospective mask provenance does not match acquisition records')
    if support_policy == "nonzero_lines":
        mask = mask & np.any(data != 0, axis=-1)
    return CartesianKSpace(data=data, measured_mask=mask, metadata={
        **format_metadata, "source_path": str(path.resolve()), "source_sha256": checksum,
        "source_size_bytes": before.st_size, "source_mtime_ns": before.st_mtime_ns,
        "support_source": "mrd_acquisition_records" if support_policy == "records" else "inferred_exact_nonzero_readouts",
        "support_policy": support_policy, "recorded_mask": recorded_mask,
        "inference_rule": None if support_policy == "records" else "A readout is missing only if all complex samples are exactly zero",
        "imaging_readouts": count,
        "noise_flagged_readouts": noise_count, "ignored_nonacquisition_items": ignored,
        "zero_valued_acquired_readouts": zero_readouts,
        "mrd_header": header, "mrd_first_imaging_header": first,
        "retrospective_sampling": retrospective,
    })
