"""Decode MRD2 streams or one MRD1/ISMRMRD HDF5 group into SDK records."""
from contextlib import contextmanager
from pathlib import Path
import re
import numpy as np


HDF5_SIGNATURE = b'\x89HDF\r\n\x1a\n'


def mrd_format(path: Path) -> str | None:
    """Identify MRD2 binary or an HDF5 container; schema is validated on opening."""
    path = Path(path)
    with path.open('rb') as stream:
        head = stream.read(8)
        if head[:5] == b'yardl':
            return 'MRD2'
        offset = 0
        while offset + 8 <= path.stat().st_size:
            stream.seek(offset)
            if stream.read(8) == HDF5_SIGNATURE:
                return 'MRD1'
            offset = 512 if offset == 0 else offset * 2
    return None


def mrd1_datasets(path: Path) -> list[str]:
    """List acquisition-bearing ISMRMRD groups, read-only; never merge them."""
    import ismrmrd
    with ismrmrd.File(str(path), mode='r') as source:
        names = sorted([str(p).strip('/') for p in source.find_data()
                 if source[p].has_acquisitions() and source[p].has_header()])
    if not names:
        raise ValueError('HDF5 input contains no ISMRMRD acquisition group with an XML header')
    return names


def _mrd2_set_index(dataset):
    if dataset is None:
        return None
    if not isinstance(dataset, str) or re.fullmatch(r'set:(0|[1-9][0-9]{0,9})', dataset) is None:
        raise ValueError('Select an MRD2 acquisition set as set:N')
    index = int(dataset[4:])
    if index > 2**32 - 1:
        raise ValueError('MRD2 acquisition set is out of bounds')
    return index


def mrd2_acquisition_sets(path: Path) -> tuple[int, ...]:
    """List explicit MRD2 imaging set indices. An unindexed volume returns ()."""
    if mrd_format(path) != 'MRD2':
        raise ValueError('Expected an MRD2 binary acquisition stream')
    import mrd

    sets = set()
    with open_mrd_source(path) as (reader, _):
        reader.read_header()
        for item in reader.read_data():
            if isinstance(item, mrd.StreamItem.Acquisition):
                head = item.value.head
                if not head.flags & (mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT
                                     | mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA):
                    sets.add(head.idx.set)
    if None in sets:
        if len(sets) > 1:
            raise ValueError('MRD2 imaging records mix missing and explicit acquisition sets')
        return ()
    return tuple(sorted(sets))


class _Mrd2SetReader:
    def __init__(self, reader, index):
        self.reader, self.index = reader, index

    def read_header(self):
        return self.reader.read_header()

    def read_data(self):
        import mrd

        for item in self.reader.read_data():
            # Noise and imaging records use the same explicit set selector.
            if not isinstance(item, mrd.StreamItem.Acquisition) or item.value.head.idx.set == self.index:
                yield item


class _Mrd2CartesianLattice:
    """Verify an explicit (readout, PE1, PE2) Cartesian trajectory in cycles/m."""

    def __init__(self, encoding):
        import mrd

        if encoding.trajectory != mrd.Trajectory.CARTESIAN:
            raise ValueError('An omitted MRD2 readout center requires a Cartesian trajectory')
        matrix, fov = encoding.encoded_space.matrix_size, encoding.encoded_space.field_of_view_mm
        self.shape = np.array([matrix.z, matrix.y, matrix.x], dtype=int)
        fov_mm = np.array([fov.z, fov.y, fov.x], dtype=float)
        if (self.shape <= 0).any() or not (np.isfinite(fov_mm) & (fov_mm > 0)).all():
            raise ValueError('An omitted MRD2 readout center requires a finite Cartesian acquisition FOV')
        self.spacing = 1000 / fov_mm
        self.steps = np.where(self.shape == 1, self.spacing, np.nan)
        self.center = np.full(3, np.nan)
        self.anchor = None
        self._readout_bins = np.arange(self.shape[2]) - self.shape[2] // 2

    def observe(self, acquisition):
        nx = self.shape[2]
        trajectory = np.asarray(acquisition.trajectory)
        head = acquisition.head
        idx = head.idx
        if (acquisition.data.shape != (1, nx) or acquisition.phase is not None
                or (head.encoding_space_ref or 0) or (head.discard_pre or 0) or (head.discard_post or 0)):
            raise ValueError('An omitted MRD2 readout center requires a native single-coil Cartesian readout')
        z, y = idx.kspace_encode_step_2, idx.kspace_encode_step_1
        if z is None or y is None or not (0 <= z < self.shape[0] and 0 <= y < self.shape[1]):
            raise ValueError('Missing or out-of-bounds MRD encoding indices')
        if trajectory.shape != (3, nx) or not np.isfinite(trajectory).all():
            raise ValueError('An omitted MRD2 readout center requires a finite (3, readout length) trajectory')

        # Use the FOV-defined spacing, then check every reported sample. A fixed
        # tolerance in bins permits float32 trajectory roundoff, not regridding.
        modes = trajectory[::-1].astype(float)
        tolerance = self.spacing * 1e-4
        indices = np.array([z, y])
        coordinates = modes[:2, 0]
        if self.anchor is None:
            self.anchor = (indices, coordinates)
            self.center[2] = modes[2, nx // 2]
            if nx > 1:
                self.steps[2] = self.spacing[2] * np.sign(modes[2, -1] - modes[2, 0])
        base_indices, base_coordinates = self.anchor
        expected = np.empty_like(modes)
        for axis in (0, 1):
            delta = indices[axis] - base_indices[axis]
            if delta and np.isnan(self.steps[axis]):
                gradient = (coordinates[axis] - base_coordinates[axis]) / delta
                self.steps[axis] = self.spacing[axis] * np.sign(gradient)
            shift = 0 if delta == 0 else self.steps[axis] * delta
            expected[axis] = base_coordinates[axis] + shift
        expected[2] = self.center[2] + self.steps[2] * self._readout_bins
        if (self.steps == 0).any() or not (np.abs(modes - expected) <= tolerance[:, None]).all():
            raise ValueError('MRD2 trajectory is not a fixed signed Cartesian lattice on the native FOV')

    def metadata(self):
        if self.anchor is None or not np.isfinite(self.steps).all():
            raise ValueError('MRD2 acquired indices do not establish all native Cartesian spacings')
        indices, coordinates = self.anchor
        self.center[:2] = coordinates - self.steps[:2] * (indices - self.shape[:2] // 2)
        return {
            'step_cycles_per_m_zyx': tuple(self.steps.tolist()),
            'center_cycles_per_m_zyx': tuple(self.center.tolist()),
        }


def _acquisition(record, tick_ns=None):
    """Reuse upstream field mapping, correcting channel IDs, user counters and dwell."""
    from mrd.tools.ismrmrd_to_mrd import convert_acquisition
    head = record.getHead()
    mapped = convert_acquisition(record)
    channels = [i for i in range(1024) if int(head.channel_mask[i // 64]) & (1 << (i % 64))]
    if channels and len(channels) != head.active_channels:
        raise ValueError('MRD1 channel mask disagrees with active channel count')
    mapped.head.channel_order = channels or list(range(head.active_channels))
    mapped.head.idx.user = list(head.idx.user)
    dwell = float(head.sample_time_us) * 1000
    if not np.isfinite(dwell) or dwell <= 0:
        import mrd
        if mapped.head.flags & mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT:
            from .bandwidth import NoiseBandwidthError
            raise NoiseBandwidthError('Noise bandwidth compatibility is not specified: MRD1 noise dwell time must be finite and positive and match imaging sampling bandwidth. Normalization was not applied.')
        raise ValueError('MRD1 dwell time must be finite and positive')
    # MRD1 stores float32 microseconds; preserve its value, rounded to MRD2 ns.
    mapped.head.sample_time_ns = round(dwell)
    mapped.head._mrd1_sample_time_us = float(head.sample_time_us)
    mapped.trajectory = record.traj.T.copy() if record.traj.size else None
    # Native clock ticks are vendor dependent. Do not invent physical timestamps.
    mapped.head.acquisition_time_stamp_ns = int(head.acquisition_time_stamp)*tick_ns if tick_ns else None
    mapped.head.physiology_time_stamp_ns = [int(t)*tick_ns for t in head.physiology_time_stamp] if tick_ns else []
    return mapped


class _Mrd1Reader:
    def __init__(self, group, metadata):
        self.group, self.metadata = group, metadata
        params=group.header.userParameters
        ticks=[p.value for p in params.userParameterLong if p.name=='REDEEM_MRD1_timestamp_tick_ns'] if params else []
        if len(ticks)>1 or ticks and (not isinstance(ticks[0],int) or ticks[0]<=0):
            raise ValueError('Invalid MRD1 timestamp-unit declaration')
        self.tick_ns=ticks[0] if ticks else None
        if self.tick_ns:metadata['timestamp_policy']='Nanosecond tick multiplier explicitly declared in XML: '+str(self.tick_ns)
        exact=[p.value for p in params.userParameterString if p.name=='REDEEM_MRD2_exact_timestamps'] if params else []
        self.exact=None
        if exact:
            if exact!=['redeem_provenance/timestamps_ns'] or not self.tick_ns:
                raise ValueError('Invalid exact MRD2 timestamp declaration')
            self.exact=group._contents[exact[0]]
            if self.exact.shape!=(len(group.acquisitions),4) or self.exact.dtype!=np.uint64:
                raise ValueError('Exact MRD2 timestamp array does not match acquisition records')
            metadata['timestamp_policy']='Standard clock rounded; exact MRD2 ns restored from auxiliary provenance array'

    def read_header(self):
        from mrd.tools.ismrmrd_to_mrd import convert_header
        return convert_header(self.group.header)

    def read_data(self):
        import mrd
        for index,record in enumerate(self.group.acquisitions):
            if 'mrd1_first_acquisition_header' not in self.metadata:
                self.metadata['mrd1_first_acquisition_header'] = record.getHead()
            mapped=_acquisition(record,self.tick_ns)
            if self.exact is not None:
                times=[int(t) for t in self.exact[index]]
                native=[record.acquisition_time_stamp,*record.physiology_time_stamp]
                if native!=[(t+self.tick_ns//2)//self.tick_ns for t in times]:
                    raise ValueError('MRD1 standard clock fields disagree with exact timestamp provenance')
                mapped.head.acquisition_time_stamp_ns=times[0]
                mapped.head.physiology_time_stamp_ns=times[1:]
            yield mrd.StreamItem.Acquisition(mapped)


@contextmanager
def open_mrd_source(path: Path, *, dataset: str | None = None):
    """Yield (reader, provenance) without rewriting input or guessing dataset choice."""
    kind = mrd_format(path)
    if kind == 'MRD2':
        index = _mrd2_set_index(dataset)
        import mrd
        with mrd.BinaryMrdReader(str(path), skip_completed_check=True) as reader:
            selected = _Mrd2SetReader(reader, index) if index is not None else reader
            yield selected, {'source_format': 'MRD2', 'source_dataset': dataset, 'source_array': dataset}
    elif kind == 'MRD1':
        import ismrmrd
        names = mrd1_datasets(path)
        if dataset is None:
            if len(names) != 1:
                raise ValueError('Select an MRD1 dataset: ' + ', '.join(names))
            dataset = names[0]
        dataset = dataset.strip('/')
        if dataset not in names:
            raise ValueError('Unknown MRD1 acquisition dataset: ' + dataset)
        with ismrmrd.File(str(path), mode='r') as source:
            group = source[dataset]
            xml = group._contents['xml'][0]
            metadata = {'source_format': 'MRD1', 'source_dataset': dataset,
                        'source_array': dataset,
                        'mrd1_header_xml': xml.decode('utf-8') if isinstance(xml, bytes) else str(xml),
                        'timestamp_policy': 'Native MRD1 clock ticks retained in source; physical units not inferred',
                        'dwell_conversion': 'float32 microseconds rounded to nearest integer nanosecond'}
            yield _Mrd1Reader(group, metadata), metadata
    else:
        raise ValueError('Expected MRD2 binary or MRD1 ISMRMRD HDF5 input')
