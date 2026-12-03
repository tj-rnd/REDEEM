"""Verified project calibration and cached FFT/SNR comparison; no Tk widgets."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np

from .. import read_noise_mrd, calibrate_noise, reconstruct_snr_fft, reconstruct_fft
from .config import development_paths


class NoVerifiedNoiseError(ValueError):
    """Calibration setup is unavailable, not evidence of unsuitable noise data."""


def _missing_calibration_message(source):
    """Report detected data and missing setup without claiming failed noise QC."""
    count = source.metadata.get('noise_flagged_readouts', 0)
    detected = (f"{count} embedded noise {'readout' if count == 1 else 'readouts'} found. "
                if count else '')
    return detected + 'Normalization is not yet configured for this acquisition.'


@lru_cache(maxsize=4)
def calibrated_noise(noise):
    """Retain the small calibration bundle for GUI QC inspection and reuse."""
    return calibrate_noise(noise)


def _hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


@lru_cache(maxsize=4)
def _read_verified(path, sha, indices, noise_sha, evidence, size, mtime, dataset=None):
    noise = read_noise_mrd(Path(path), indices=indices, rf_off_evidence=evidence, **({"dataset":dataset} if dataset is not None else {}))
    if noise.metadata['source_sha256'] != sha or _hash(noise.readouts) != noise_sha:
        raise ValueError('Noise does not match its verified project calibration record')
    return noise


def verified_noise(source, verification_path: Path | None = None):
    """Use project-verified noise records, including exact derived MRD copies.

    Unknown/changed inputs fail explicitly; flagged records are not auto-approved.
    The shared registry contains evidence, hashes and record indices, no secrets.
    """
    if verification_path is None:
        inputs, _ = development_paths()
        if inputs is None:
            raise NoVerifiedNoiseError(_missing_calibration_message(source))
        verification_path = inputs.parent/'NOISE_VERIFICATIONS.json'
    if not verification_path.is_file():
        raise NoVerifiedNoiseError(_missing_calibration_message(source))
    manifest = json.loads(verification_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != 1:
        raise ValueError('Unsupported noise verification registry schema')
    sha = source.metadata.get('source_sha256')
    lineage = (source.metadata.get('retrospective_sampling') or {}).get('source_sha256')
    entry = next((row for row in manifest['verifications'] if row['acquisition_sha256'] in (sha, lineage) and row.get('source_dataset')==source.metadata.get('source_dataset')), None)
    if entry is None or not sha or not source.metadata.get('source_path'):
        raise NoVerifiedNoiseError(_missing_calibration_message(source))
    path = Path(source.metadata['source_path'])
    stamp = path.stat()
    if (stamp.st_size, stamp.st_mtime_ns) != (source.metadata['source_size_bytes'], source.metadata['source_mtime_ns']):
        raise ValueError('Input file changed; reopen it before normalization')
    return _read_verified(str(path.resolve()), sha, tuple(entry['indices_zero_based']),
                          entry['noise_array_sha256'], entry['evidence'], stamp.st_size, stamp.st_mtime_ns, source.metadata.get('source_dataset'))


def normalization_noise(source, verification_path=None):
    """Use input-associated prepared noise, otherwise verified embedded noise."""
    from .. import read_associated_noise_calibration
    associated=read_associated_noise_calibration(source)
    return verified_noise(source,verification_path) if associated is None else associated


def stored_snr_comparison(store, source, *, verification_path: Path | None = None):
    """Return normalized result and ordinary FFT comparison, fitting only on miss.

    Existing store implementation and FFT/POCS/CS keys are unchanged. The SNR
    request explicitly includes noise, provenance, fitter and normalization code
    identity, so changed calibration cannot return a stale normalized image.
    """
    noise = normalization_noise(source, verification_path)
    folder = Path(__file__).resolve().parents[1]/'normalization'
    identity = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob('*.py'))}
    identity['io/noise.py'] = hashlib.sha256((folder.parent/'io/noise.py').read_bytes()).hexdigest()
    parameters = {'output_units': 'SNR', 'normalization': 'noise_profile_snr_fft',
        'noise_array_sha256': _hash(noise.readouts), 'noise_provenance': dict(noise.metadata),
        'excluded_bins': [], 'filtering': None, 'normalization_implementation': identity}
    result, reuse = store.get_or_compute(source, 'fft',
        lambda: reconstruct_snr_fft(source, calibrate_noise(noise)), parameters=parameters)
    ordinary, ordinary_reuse = store.get_or_compute(source, 'fft', lambda: reconstruct_fft(source),
                                                   parameters={'output_units': 'brightness'})
    return source, result, {**reuse, 'comparison': ordinary, 'comparison_reuse': ordinary_reuse}


def comparison_views(source, result, comparison=None):
    """Return scientific volumes, labels and k-space flag without scaling arrays."""
    normalized = result is not None and result.non_denoised.units == 'SNR'
    if normalized:
        return ((source.data if source is not None else None,
                 comparison.non_denoised.data if comparison is not None else None,
                 result.non_denoised.data),
                ('k-space · log magnitude', 'Original FFT · brightness', 'Normalized magnitude · SNR units'), True)
    return ((source.data if source is not None else None,
             result.non_denoised.data if result is not None else None, None),
            ('k-space · log magnitude', 'Reconstructed image · brightness', 'Normalized magnitude · SNR units'), True)


def canvas_roi(start, end, bounds):
    """Map a canvas drag to exclusive image-index bounds, clamping to the image."""
    import math
    x,y,w,h,nx,ny=bounds
    def point(p):
        return max(0,min(nx,(p[0]-x)*nx/w)), max(0,min(ny,(p[1]-y)*ny/h))
    a,b=point(start),point(end)
    box=(math.floor(min(a[0],b[0])),math.floor(min(a[1],b[1])),
         math.ceil(max(a[0],b[0])),math.ceil(max(a[1],b[1])))
    if box[2]<=box[0] or box[3]<=box[1]:
        raise ValueError('Draw a nonempty background rectangle inside the normalized image')
    return box


def stored_image_normalization(store, source, original, roi=None, *, pool_volume=False, saved_only=False, noise=None):
    """Normalize FFT/POCS from measured noise, or completed PICS from an ROI.

    PICS uses an empirical scalar only; no reconstruction or noise-profile
    correction is performed and no nonlinear noise-propagation claim is made.
    """
    from .. import normalize_fft_image, reconstruct_snr_pocs, ProcessingResult, normalize_image
    method=original.provenance['reconstruction']['method']
    if method in ('cs_bart','pics_bart_tv','pics_bart_tgv'):
        if (original.non_denoised.metadata.get('normalization') or
                original.provenance['reconstruction'].get('normalization')):
            raise ValueError('Normalize requires the unnormalized original image')
        if original.non_denoised.data.shape != source.data.shape or not np.array_equal(original.measured_mask,source.measured_mask):
            raise ValueError('Normalize requires the original on the same measured grid')
        if roi is None:
            raise ValueError('Select a signal-free background ROI before normalizing BART PICS')
        folder=Path(__file__).resolve().parents[1]
        identity={name:hashlib.sha256((folder/name).read_bytes()).hexdigest()
                  for name in ('normalization/image.py','analysis/background.py')}
        parameters={'normalization':'pics_background_roi_v1',
            'original_image_sha256':_hash(original.non_denoised.data),
            'original_provenance':{k:v for k,v in original.provenance.items() if k!='requested_resource'},
            'roi':roi.record(),'pool_volume':pool_volume,'implementation':identity}
        def compute_roi():
            image=normalize_image(original.non_denoised,roi,pool_volume=pool_volume)
            reconstruction={**original.provenance['reconstruction'],
                            'normalization':dict(image.metadata['normalization'])}
            return ProcessingResult(non_denoised=image,measured_mask=original.measured_mask,
                provenance={**original.provenance,'reconstruction':reconstruction})
        return store.get_or_compute(source,method,compute_roi,parameters=parameters,saved_only=saved_only)
    if method not in ('fft','pocs'):
        raise ValueError('Normalization is not implemented for this reconstruction')
    if (original.non_denoised.data.shape != source.data.shape or
            not np.array_equal(original.measured_mask,source.measured_mask) or
            original.provenance['reconstruction'].get('normalization')):
        raise ValueError('Normalize requires the unnormalized original on the same measured grid')
    noise=normalization_noise(source) if noise is None else noise
    if noise.metadata.get('origin') not in ('dedicated_rf_off','supplied_exploratory'):
        raise ValueError('Normalize requires matched dedicated RF-off measurements')
    folder=Path(__file__).resolve().parents[1]/'normalization'
    identity={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob('*.py'))}
    for relative in ('analysis/background.py','io/noise.py','io/calibration.py'):
        identity[relative]=hashlib.sha256((folder.parent/relative).read_bytes()).hexdigest()
    parameters={'normalization':'rf_off_only_v1','original_image_sha256':_hash(original.non_denoised.data),
        'original_provenance':{k:v for k,v in original.provenance.items() if k!='requested_resource'},'implementation':identity,
        'mode':('supplied_exploratory_' + method if noise.metadata.get('origin')=='supplied_exploratory' else 'verified_' + method),
        'noise_array_sha256':_hash(noise.readouts),'noise_provenance':dict(noise.metadata)}
    def compute():
        calibration=calibrated_noise(noise)
        if method=='fft':
            image=normalize_fft_image(source,original,calibration)
            reconstruction=dict(original.provenance['reconstruction'])
        else:
            settings=original.provenance['reconstruction']['pocs']
            calibrated=reconstruct_snr_pocs(source,calibration,
                max_iterations=settings['max_iterations'],tolerance=settings['tolerance'])
            image=calibrated.non_denoised
            reconstruction={**original.provenance['reconstruction'],
                            'pocs':dict(calibrated.provenance['reconstruction']['pocs'])}
        reconstruction['normalization']=dict(image.metadata['normalization'])
        return ProcessingResult(non_denoised=image,measured_mask=original.measured_mask,
            provenance={**original.provenance,'reconstruction':reconstruction})
    return store.get_or_compute(source,method,compute,parameters=parameters,saved_only=saved_only)


def ready_image_views(source, original, normalized):
    """Three spaces with independent original and normalized image state."""
    from .labels import image_label
    return ((source.data if source is not None else None,
             original.non_denoised.data if original is not None else None,
             normalized.non_denoised.data if normalized is not None else None),
            ('Input k-space · no image normalization',image_label(original,'Original image'),
             image_label(normalized,'Normalized magnitude')))


def noise_summary(normalized,roi,*,pool_volume=False):
    """Visible ROI-only moments, never image intensity limits."""
    from .. import background_statistics
    reference=('Reference: mean 1.253 · SD 0.655' if normalized is None or normalized.non_denoised.units=='SNR'
               else 'Units: '+normalized.non_denoised.units)
    if normalized is None:
        return 'Background noise: mean — · SD — · '+reference+' · Click Normalize'
    if roi is None:
        return 'Background noise: mean — · SD — · '+reference+' · Select a background ROI'
    qc=background_statistics(normalized.non_denoised,roi,pool_volume=pool_volume)
    if qc.status!='available':return 'Background noise: '+qc.reason+' · '+reference
    v=qc.values
    scope='3D pooled' if pool_volume else f'slice {roi.slice_index}'
    origin='Auto candidate — inspect' if roi.origin=='automatic_candidate' else 'Manual ROI'
    record=normalized.provenance.get('reconstruction',{}).get('normalization') or {}
    used=(record.get('method')=='background_roi_component_sd' and record.get('roi')==roi.record()
          and record.get('pool_volume')==pool_volume)
    return (f'Background noise: mean {v["magnitude_mean"]:.3f} · SD {v["magnitude_sd"]:.3f} · '
            f'{reference} · {scope} · {origin}'+(' · ROI used to set scale' if used else ''))
