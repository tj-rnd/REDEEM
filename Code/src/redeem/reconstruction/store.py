"""Bounded in-memory reuse and verified saved reconstruction snapshots."""

from collections import OrderedDict
from collections.abc import Callable
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import tempfile

import numpy as np

from .._rename_compat import canonical_source_hashes
from ..result_paths import result_directory, result_label, write_result_identity, _readable_directory, ResultPathTooLong
from .._storage_paths import io_path
from ..contracts import CartesianKSpace, ImageGeometry, ImageVolume, ProcessingResult


def _array_hash(array: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast('B')).hexdigest()


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _implementation_identity() -> dict:
    folder = Path(__file__).parent
    files = [p for p in folder.glob('*.py') if p.name != 'store.py'] + [folder.parent/'contracts.py']
    packages = {'numpy': np.__version__}
    try:
        packages['scipy'] = version('scipy')
    except PackageNotFoundError:
        pass
    return {'source': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},
            'packages': packages}


class SavedReconstructionUnavailable(LookupError):
    """No compatible saved result; a saved-only request never calls compute."""


# Exact pre/post source pairs: default wavelet math/commands and FFT/POCS are unchanged.
_PICS_LEGACY_SOURCES = {'bart.py': ['0509e18a455e82789b08c926308217099ed4a23162046bb92d1644eda4cec523', '0fe830ee24292774ff29d866d81f503cfd406311fa176b487b20d021a613c414'], '__init__.py': ['ffeb85f42159350b3e877a69e8b9634518dfefb330601737de2612923a8bd27b', '13ebe64e9fc0fcca5b4c7b7900011c79889854e39877ea8ab312f30444ea70d9']}


# Current and released dev39 sources. The transition changes reconstruction only
# for inputs declaring an MRD2 lattice; compare centered legacy requests exactly.
_MRD2_LEGACY_SOURCES = {
    'bart.py': (
        'fa1cedf69be9e32dc00105ca8c0b505bddbfbc39ec1170065a411e4f359a7756',
        '0509e18a455e82789b08c926308217099ed4a23162046bb92d1644eda4cec523',
    ),
    'fft.py': (
        'a0d666034a77232c957c1a752a1810c9046e15009f11a5b959d40fd96c4586b6',
        '98bfc6b976aab9df7f912cd8b8d2042eac19146f0f318afe3b212706e1347a71',
    ),
    'pocs.py': (
        'f88493e37f7e7a4bb86abd5e6a9118dab4ff36229e8880e54f97e29309ca5ce7',
        '2098e9f82c337db55e5da1d2d182e381445010832b87adc17f82d8da8910e79b',
    ),
}

def _numerical_request(request):
    """Persistence code is not a numerical dependency; compare old cache keys."""
    # JSON round-trip retains the exact scientific values with normalized tuples.
    value=json.loads(_json(request))
    implementation=value.get('implementation',{})
    sources = implementation.get('source') if isinstance(implementation, dict) else None
    if isinstance(sources, dict):
        sources.pop('store.py', None)
        identity = value.get('input')
        if (isinstance(identity, dict) and 'mrd2_cartesian_lattice' not in identity
                and value.get('method') in ('fft', 'pocs', 'cs_bart')):
            if all(sources.get(name) == current for name, (current, _) in _MRD2_LEGACY_SOURCES.items()):
                sources.update({name: previous for name, (_, previous) in _MRD2_LEGACY_SOURCES.items()})
            for name, (current, previous) in _PICS_LEGACY_SOURCES.items():
                if sources.get(name) == current:
                    sources[name] = previous
    return canonical_source_hashes(value)


class ReconstructionStore:
    """Reuse completed reconstruction-only results without invoking a solver.

    Keys cover immutable input values/mask/dtype/shape/geometry/support origin,
    explicit method parameters, execution identity and numerical source/library
    identity. The caller must describe every compute setting accurately.
    File path, slice and display mode are not numerical inputs. Runtime identity
    is configured, not probed on hits; saved provenance describes the original run.

    root=None enables memory-only use. A root saves complex NPY image/mask and
    JSON provenance atomically, without pickling native MRD metadata. Reloads
    attach fresh input metadata and preserve saved output geometry/units. Failed
    calculations are never cached. Memory is bounded; disk results are retained.
    """

    def __init__(self, root: Path | None = None, *, max_memory_bytes: int = 512 * 1024**2):
        if type(max_memory_bytes) is not int or max_memory_bytes < 0:
            raise ValueError('max_memory_bytes must be a nonnegative integer')
        self.root = Path(root).resolve() if root is not None else None
        code = Path(__file__).resolve().parents[3]
        if self.root is not None and (self.root == code or code in self.root.parents):
            raise ValueError('Saved images must stay outside Code/')
        self.max_memory_bytes = max_memory_bytes
        self._memory = OrderedDict()
        self._memory_bytes = 0
        self._implementation = _implementation_identity()
        self._source = self._identity = None

    def _request(self, source, method, parameters, execution, *, remember_source=True):
        if not isinstance(source, CartesianKSpace):
            raise TypeError('ReconstructionStore requires CartesianKSpace')
        if method not in ('fft', 'pocs', 'cs_bart', 'pics_bart_tv', 'pics_bart_tgv'):
            raise ValueError('Unknown reconstruction method')
        identity = self._identity
        if source is not self._source:
            geometry = source.geometry
            identity = {
                'data_sha256': _array_hash(source.data), 'mask_sha256': _array_hash(source.measured_mask),
                'shape_zyx': source.data.shape, 'dtype': str(source.data.dtype),
                'geometry': None if geometry is None else {
                    'affine': geometry.affine_xyz_to_world_mm.tolist(), 'world_frame': geometry.world_frame},
                'support_source': source.metadata.get('support_source', 'provided_mask'),
                'support_policy': source.metadata.get('support_policy'),
                'source_array': source.metadata.get('source_array'),
            }
            if 'mrd2_cartesian_lattice' in source.metadata:
                identity['mrd2_cartesian_lattice'] = source.metadata['mrd2_cartesian_lattice']
            if remember_source:
                self._source, self._identity = source, identity
        return {'schema': 1, 'input': identity, 'method': method,
                'parameters': parameters, 'execution': execution, 'implementation': self._implementation}

    def request_key(self, source: CartesianKSpace, method: str, *, parameters: dict | None = None,
                    execution: dict | None = None) -> str:
        """Return the same numerical request key used by get_or_compute."""
        request = self._request(source, method, parameters or {}, execution or {}, remember_source=False)
        return self._request_key(request)

    @staticmethod
    def _request_key(request) -> str:
        return hashlib.sha256(_json(request).encode()).hexdigest()

    def _remember(self, key, result, path):
        size = result.non_denoised.data.nbytes + result.measured_mask.nbytes
        if size > self.max_memory_bytes:
            return
        if key in self._memory:
            _, _, old_size = self._memory.pop(key)
            self._memory_bytes -= old_size
        while self._memory and self._memory_bytes + size > self.max_memory_bytes:
            _, (_, _, old_size) = self._memory.popitem(last=False)
            self._memory_bytes -= old_size
        self._memory[key] = (result, path, size)
        self._memory_bytes += size

    def _load(self, path, source, key):
        if not path.exists():
            return None
        record = json.loads((path/'record.json').read_text(encoding='utf-8'))
        if hashlib.sha256(_json(record['request']).encode()).hexdigest() != key:
            raise ValueError('Saved reconstruction request identity mismatch')
        image = np.load(path/'image.npy', allow_pickle=False)
        mask = np.load(path/'measured_mask.npy', allow_pickle=False)
        if (image.shape != source.data.shape or str(image.dtype) != record['image_dtype'] or
                _array_hash(image) != record['image_sha256'] or
                _array_hash(mask) != record['mask_sha256'] or not np.array_equal(mask, source.measured_mask)):
            raise ValueError('Saved reconstruction image/mask identity mismatch')
        geometry = record['geometry']
        if geometry is not None:
            geometry = ImageGeometry(affine_xyz_to_world_mm=geometry['affine'], world_frame=geometry['world_frame'])
        provenance = record['provenance']
        recon = provenance.get('reconstruction', {})
        if recon.get('method') != record['request']['method']:
            raise ValueError('Saved reconstruction method identity mismatch')
        for name in ('axes_zyx', 'shape_zyx', 'wavelet_axes_xyz'):
            if name in recon:
                recon[name] = tuple(recon[name])
        # Normalization is image processing metadata, not acquisition metadata.
        # Existing cache records already retain it in reconstruction provenance.
        metadata = dict(source.metadata)
        if recon.get('normalization') is not None:
            metadata['normalization'] = dict(recon['normalization'])
        return ProcessingResult(non_denoised=ImageVolume(data=image, units=record['units'],
            representation=record['representation'], geometry=geometry, metadata=metadata),
            measured_mask=mask, provenance=provenance)

    def _save(self, path, source, request, result):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix='.' + path.name[:12] + '-', dir=path.parent))
        try:
            image = result.non_denoised
            np.save(temporary/'image.npy', image.data, allow_pickle=False)
            np.save(temporary/'measured_mask.npy', result.measured_mask, allow_pickle=False)
            geometry = image.geometry
            record = {'request': request, 'input_path_at_execution': source.metadata.get('source_path'),
                      'input_file_sha256': source.metadata.get('source_sha256'),
                      'image_dtype': str(image.data.dtype), 'image_sha256': _array_hash(image.data),
                      'mask_sha256': _array_hash(result.measured_mask), 'units': image.units,
                      'representation': image.representation,
                      'geometry': None if geometry is None else {
                          'affine': geometry.affine_xyz_to_world_mm.tolist(), 'world_frame': geometry.world_frame},
                      'provenance': dict(result.provenance)}
            (temporary/'record.json').write_text(_json(record) + '\n', encoding='utf-8')
            try:
                temporary.rename(path)
            except OSError:
                if not path.exists():
                    raise
                # Another process may have committed this same request first.
                if self._load(path, source, hashlib.sha256(_json(request).encode()).hexdigest()) is None:
                    raise
        finally:
            # Only remove this newly created staging directory's known files.
            if temporary.exists():
                for name in ('image.npy', 'measured_mask.npy', 'record.json'):
                    (temporary/name).unlink(missing_ok=True)
                temporary.rmdir()

    def get_or_compute(self, source: CartesianKSpace, method: str,
                       compute: Callable[[], ProcessingResult], *, parameters: dict | None = None,
                       execution: dict | None = None, saved_only: bool = False) -> tuple[ProcessingResult, dict]:
        """Return (result, reuse info); cache hits never call compute/network.

        New results are saved when root is configured. Mid-save failures return
        the valid in-memory result plus storage_error, so the GUI can display it
        and report the failure without repeating an expensive reconstruction.
        Corrupt saved entries are explicit errors, never silently overwritten.
        """
        same_source=source is self._source
        request = self._request(source, method, parameters or {}, execution or {})
        key = self._request_key(request)
        if key in self._memory:
            result, path, _ = self._memory[key]
            self._memory.move_to_end(key)
            if not same_source:
                image=result.non_denoised
                metadata=dict(source.metadata)
                normalization=result.provenance.get('reconstruction',{}).get('normalization')
                if normalization is not None:metadata['normalization']=dict(normalization)
                result=ProcessingResult(non_denoised=ImageVolume(data=image.data,units=image.units,
                    representation=image.representation,geometry=image.geometry,metadata=metadata),
                    measured_mask=result.measured_mask,provenance=result.provenance)
                self._remember(key,result,path)
            return result, {'origin': 'memory', 'path': str(path) if path else None, 'key': key}
        path = None
        path_error = None
        if self.root is not None:
            if not saved_only:
                io_path(self.root).mkdir(parents=True, exist_ok=True)  # fail before computing if storage is unavailable
            legacy=_readable_directory(self.root/request['input']['data_sha256'][:12]/method/key)
            label=result_label(source.metadata,method+('_SNR' if (parameters or {}).get('normalization') else ''))
            try:
                path=legacy if legacy.exists() else result_directory(self.root,key,label)
            except ResultPathTooLong as error:
                path_error=error
            result = self._load(path, source, key) if path is not None else None
            if result is None:
                # Older keys included store.py. Adopt only an otherwise exact
                # scientific request; still verify stored key, image and mask.
                for record_path in sorted(io_path(self.root).rglob('record.json')):
                    previous=json.loads(record_path.read_text(encoding='utf-8'))
                    if _numerical_request(previous['request'])==_numerical_request(request):
                        path=_readable_directory(record_path.parent)
                        result=self._load(path,source,hashlib.sha256(_json(previous['request']).encode()).hexdigest())
                        break
            if result is not None:
                self._remember(key, result, path)
                return result, {'origin': 'disk', 'path': str(path), 'key': key}
        if saved_only:
            raise SavedReconstructionUnavailable("No matching saved reconstruction/normalization")
        if path_error is not None:raise path_error
        result = compute()
        if (not isinstance(result, ProcessingResult) or result.denoising_pair is not None or result.qc or
                result.non_denoised.data.shape != source.data.shape or
                result.provenance.get('reconstruction', {}).get('method') != method or
                not np.array_equal(result.measured_mask, source.measured_mask)):
            raise ValueError('Only compatible reconstruction-only results can be stored')
        info = {'origin': 'computed', 'path': None, 'key': key}
        self._remember(key, result, None)
        if path is not None:
            try:
                self._save(path, source, request, result)
                write_result_identity(path,key)
                info['path'] = str(path)
                self._remember(key, result, path)
            except OSError as error:
                info['storage_error'] = str(error)
        return result, info
