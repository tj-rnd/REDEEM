"""Portable desktop session storage for RE plus the independent DE branch."""

from dataclasses import asdict, fields, replace
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from redeem import ImageVolume

from .denoising import (
    MEASURED_NOISE_MODES, DenoisingSettings, _array_hash, _key, _pair_record, _publish, _read,
    _restored_output, resolve_normalization,
)
from .em import EMState, em_image, em_input_identity, load_setup, restore_output
from .em_hdf5 import HDF5Setup, load_hdf5_setup
from .gradient_em import GradientEMOutput, read_gradient_output
from .image_source import ImageChoice, QuantitativeImage, open_image
from .viewer_display import ViewOrientation
from .workspace import RetainedEMImage, View, _file_digest, load_session, save_session


SNR_CORRECTION_AMPLITUDE = "SNR-scaled amplitude"


def denoising_image(workspace, source):
    if source == 're':
        return workspace.result.non_denoised if workspace and workspace.result else None
    return source.image if source and not isinstance(source.image, QuantitativeImage) else None


def correction_units(image):
    return SNR_CORRECTION_AMPLITUDE if image.units.upper() == "SNR" else image.units


def correction_image(image):
    """Pass the same complex pixels to EM as amplitudes on their existing scale."""
    units = correction_units(image)
    return replace(image, units=units) if units != image.units else image


def saved_correction_image(selection, workspace, de_source, denoising, units):
    """Recover the actual input to a saved correction, including older runs."""
    image = em_image(selection, workspace, denoising)
    if image is None:
        return None
    if correction_units(image) == units or selection != "de" or image.units.upper() != "SNR":
        return correction_image(image)
    # Earlier sessions can contain a correction that restored FFT brightness.
    record = denoising.provenance.get("normalization") or {}
    if (de_source != "re" or workspace is None or workspace.settings is None
            or workspace.settings.method != "fft" or record.get("method") != "noise_profile_snr_fft"
            or not record.get("applied_to_existing_image") or record.get("filtering") is not None):
        raise ValueError("The saved correction uses an unavailable input scale.")

    original = denoising_image(workspace, de_source)
    power = np.asarray((record.get("profile_fit") or {}).get("power"), dtype=float)
    sigma = record.get("sigma_image")
    if (original is None or original.units.upper() == "SNR" or original.data.shape != image.data.shape
            or power.shape != (image.data.shape[-1],) or not np.isfinite(power).all() or np.any(power <= 0)
            or type(sigma) not in (float, int) or not np.isfinite(sigma) or sigma <= 0):
        raise ValueError("The older correction is missing its recorded FFT normalization scale.")
    amplitude = np.sqrt(power / 2)
    scale = sigma * (amplitude / amplitude.mean())
    # Check the inverse against the actual saved pair and its original FFT.
    peak = np.abs(original.data).max()
    if not np.allclose(denoising.pair.input_image.data * scale, original.data,
                       rtol=5e-6, atol=peak * 5e-8):
        raise ValueError("The older correction's stored normalization does not match its original FFT.")
    return ImageVolume(data=image.data * scale, units=original.units,
                       geometry=image.geometry, metadata=image.metadata)


def volume_for(name, workspace, source, output, em=None):
    if name == 'K-space' and workspace:
        return workspace.source.data
    if name == 'Image' and workspace and workspace.result:
        return workspace.result.non_denoised.data
    if name == 'DE input':
        if source and source != 're' and isinstance(source.image, QuantitativeImage):
            return source.image.data
        image = output.pair.input_image if output else denoising_image(workspace, source)
        return image.data if image else None
    if name == 'Denoised' and output:
        return output.pair.output_image.data
    if em is not None:
        if name == 'EM input':
            image = em_image(em.source, workspace, output)
            return image.data if image else None
        if em.output is not None:
            if name == 'Corrected':
                return em.output.corrected
            if name == 'Field map':
                return em.output.field_hz
    return None


def _validate_views(views, workspace, source, output, em=None):
    for view in views:
        volume = (view.retained.pixels if view.retained is not None
                  else volume_for(view.object_name, workspace, source, output, em))
        if (volume is None or type(view.index) is not int or not 0 <= view.index < volume.shape[0]
                or type(view.linked) is not bool):
            raise ValueError("A saved tile has an unavailable object, invalid slice or invalid link setting.")


def _save_views(folder, views):
    rows, keys, identifiers = [], [], {}
    for view in views:
        row = {item.name: getattr(view, item.name) for item in fields(View) if item.name != "retained"}
        image = view.retained
        if image is not None:
            if image not in identifiers:
                identifier = identifiers[image] = len(keys)
                details = {"index": identifier, "grid": image.grid,
                           "mode": image.mode, "setup_name": image.setup_name}
                key = _key(details)
                mask = image.outside_fov if image.outside_fov is not None else np.empty(0, dtype=bool)
                _publish(folder / str(identifier), {"key": key, **details}, pixels=image.pixels, outside_fov=mask)
                keys.append(key)
            row["retained"] = identifiers[image]
        rows.append(row)
    return rows, keys


def _load_views(folder, rows, retained_keys):
    if not isinstance(rows, list) or not isinstance(retained_keys, list):
        raise ValueError("Invalid saved Viewer tiles or retained EM views.")
    images = {}
    views = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid saved Viewer tile.")
        if "retained" not in row:
            views.append(View(**row))
            continue
        values = dict(row)
        identifier = values.pop("retained")
        if type(identifier) is not int or not 0 <= identifier < len(retained_keys):
            raise ValueError("A saved Viewer tile references a missing EM view.")
        if identifier not in images:
            try:
                details, (pixels, mask) = _read(folder / str(identifier), retained_keys[identifier],
                                                ("pixels", "outside_fov"))
                images[identifier] = RetainedEMImage(
                    pixels, tuple(details["grid"]), details["mode"], details["setup_name"],
                    None if mask.shape == (0,) and mask.dtype == np.bool_ else mask,
                )
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise ValueError("The saved retained EM view could not be read.") from error
        views.append(View(**values, retained=images[identifier]))
    return tuple(views)


def _legacy_views(views, linked):
    if type(linked) is not bool:
        raise ValueError("The saved link setting is invalid.")
    return tuple(replace(view, linked=linked) for view in views if view.object_name is not None)


def _copy_checked(source, copy, digest):
    shutil.copyfile(source, copy)
    if _file_digest(copy) != digest:
        raise ValueError("A source file has changed. Reopen it before saving.")


def _copy_association(workspace, target):
    # The original relative association remains usable next to the copied RE input.
    path = workspace.path.with_suffix('.noise.json')
    if not path.is_file():
        return
    raw = path.read_bytes()
    record = json.loads(raw)
    name = record.get('noise_file')
    if (not isinstance(name, str) or name in ('', '.', '..')
            or any(char in name for char in ('/', chr(92), ':'))
            or name.lower() in ('input.h5', 'input.mrd', 'image.npy', 'session.json', 'input.noise.json')):
        raise ValueError("Invalid associated noise file name.")
    _copy_checked(path.parent / name, target / name, record['noise_sha256'])
    (target / 'input.noise.json').write_bytes(raw)


def _save_image_source(folder, source):
    if source is None or isinstance(source, str):
        return source
    name = 'source.h5' if source.path.suffix.lower() in ('.h5', '.hdf5') else 'source.mrd'
    _copy_checked(source.path, folder / name, source.sha256)
    return {'file': name, 'name': source.name, 'sha256': source.sha256, 'choice': asdict(source.choice)}


def _load_image_source(folder, source, roles):
    if isinstance(source, dict):
        if source['file'] not in ('source.h5', 'source.mrd'):
            raise ValueError("Unexpected saved MRD image file name.")
        choice = source['choice']
        image_source = open_image(folder / source['file'], ImageChoice(
            choice['series'], choice['index'], tuple(choice['shape']), choice.get('description'),
        ))
        if image_source.sha256 != source['sha256']:
            raise ValueError("The saved MRD image file has changed.")
        return replace(image_source, name=source['name'])
    if source is not None and source not in roles:
        raise ValueError("Unknown image source in this session.")
    return source


def _save_em(folder, em, de_source):
    folder.mkdir()
    shared_mrd = em.source is de_source and de_source is not None and not isinstance(de_source, str)
    selection = 'shared_de_input' if shared_mrd else _save_image_source(folder, em.source)
    record = {'source': selection, 'setup': None, 'key': None}
    setup = em.setup
    if isinstance(setup, HDF5Setup):
        _copy_checked(setup.path, folder / 'setup.h5', setup.sha256)
        record['setup'] = {'hdf5_sha256': setup.sha256}
    elif setup is not None:
        _copy_checked(setup.field_path, folder / 'field.npz', setup.field_sha256)
        _copy_checked(setup.details_path, folder / 'details.json', setup.details_sha256)
        record['setup'] = [setup.field_sha256, setup.details_sha256]
    if em.output:
        result = em.output
        key = _key(result.qc)
        arrays = (result.arrays() if isinstance(result, GradientEMOutput) else
                  {"corrected": result.corrected, "field_hz": result.field_hz, "valid": result.valid})
        _publish(folder / 'result', {'key': key, 'qc': result.qc}, **arrays)
        record['key'] = key
    return record


def _load_em(folder, record, workspace, source, denoising):
    if record['source'] == 'shared_de_input':
        if source is None or isinstance(source, str):
            raise ValueError("The saved EM input refers to a missing MRD image.")
        selection = source
    else:
        selection = _load_image_source(folder, record['source'], ('re', 'de'))
    setup = None
    saved_setup = record['setup']
    if isinstance(saved_setup, dict):
        setup = load_hdf5_setup(folder / 'setup.h5')
        if {'hdf5_sha256': setup.sha256} != saved_setup:
            raise ValueError("The saved distortion correction setup has changed.")
    elif saved_setup is not None:
        setup = load_setup(folder / 'field.npz', folder / 'details.json')
        if [setup.field_sha256, setup.details_sha256] != saved_setup:
            raise ValueError("The saved distortion correction setup has changed.")
    output = None
    if (key := record['key']) is not None:
        if setup is None:
            raise ValueError("The saved correction is missing its input or setup.")
        path = folder / 'result'
        if isinstance(setup, HDF5Setup) and setup.gradient is not None:
            output = read_gradient_output(path, key, combined=setup.field is not None)
        else:
            result, arrays = _read(path, key, ('corrected', 'field_hz', 'valid'))
            output = restore_output(path, result, arrays)
        qc = output.qc
        request = qc['request']
        image = saved_correction_image(selection, workspace, source, denoising, request['units'])
        if image is None:
            raise ValueError("The saved correction is missing its input.")
        if (_key(qc) != key or request['input'] != em_input_identity(selection, workspace, source)
                or request['field'] != setup.field_sha256 or request['details'] != setup.details_sha256
                or request['units'] != image.units or request['image'] != _array_hash(image.data)
                or image.data.shape != output.corrected.shape):
            raise ValueError("Saved distortion correction data do not match their input and setup.")
    return EMState(selection, setup, output)


def save_product_session(folder, workspace, views, source, settings, output, em=None, *,
                         orientation=ViewOrientation()):
    _validate_views(views, workspace, source, output, em)
    if folder.exists():
        raise FileExistsError("Choose a new session folder name.")
    with tempfile.TemporaryDirectory(prefix='.rd-', dir=folder.parent) as staging:
        draft = Path(staging) / 'session'
        draft.mkdir()
        if workspace:
            save_session(draft / 're', workspace, (View(), View()), False)
            if source == 're' and settings:
                mode = resolve_normalization(settings, workspace).normalization
                if mode in MEASURED_NOISE_MODES:
                    _copy_association(workspace, draft / 're')
        rows, retained_keys = _save_views(draft / 'retained-em-views', views)
        record = {
            'schema': 6, 'has_re': workspace is not None, 'de_source': _save_image_source(draft, source),
            'de_settings': settings.record() if settings else None, 'views': rows,
            'de_key': None, 'orientation': asdict(orientation),
        }
        if em is not None and (em.source is not None or em.setup is not None):
            record['em'] = _save_em(draft / 'em', em, source)
            if isinstance(em.setup, HDF5Setup):
                record['schema'] = 7
        if retained_keys:
            record['schema'] = 8
            record['retained_em_views'] = retained_keys
        if output:
            payload = _pair_record(output)
            key = _key(payload)
            _publish(draft / 'de', {'key': key, **payload},
                     input=output.pair.input_image.data, output=output.pair.output_image.data)
            record['de_key'] = key
        (draft / 'session.json').write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
        if folder.exists():
            raise FileExistsError("Choose a new session folder name.")
        draft.rename(folder)


def load_product_session(folder, *, include_orientation=False, default_orientation=ViewOrientation()):
    """Open a session, optionally supplying a fallback for legacy display orientation."""
    record = json.loads((folder / 'session.json').read_text(encoding='utf-8'))
    schema = record.get('schema')
    if schema in (1, 2):
        workspace, views, linked = load_session(folder)
        base = (workspace, _legacy_views(views, linked), None, None, None)
        return (*base, None, default_orientation) if include_orientation else base
    if schema not in (3, 4, 5, 6, 7, 8):
        raise ValueError("This REDEEM desktop session format is unsupported.")
    orientation = default_orientation
    if 'orientation' in record:
        orientation_data = record['orientation']
        if not isinstance(orientation_data, dict) or orientation_data.keys() - {'turns', 'mirrored'}:
            raise ValueError("Invalid saved Viewer orientation.")
        orientation = ViewOrientation(**orientation_data)
    workspace = load_session(folder / 're')[0] if record['has_re'] else None
    source = _load_image_source(folder, record['de_source'], ('re',))
    saved_settings = record['de_settings']
    # Older sessions omitted this setting when edge correction was enabled.
    settings = DenoisingSettings(**{'include_edge_rolloff': True, **saved_settings}) if saved_settings else None
    final = None
    if (key := record['de_key']) is not None:
        image = denoising_image(workspace, source)
        if image is None or settings is None:
            raise ValueError("The saved DE result is missing its input or settings.")
        payload, arrays = _read(folder / 'de', key, ('input', 'output'))
        effective = settings
        if settings.normalization == 'auto':
            mode = payload['normalization_qc']['mode']
            if mode not in ('readouts', 'roi', 'off'):
                raise ValueError("Invalid saved normalization mode.")
            effective = replace(settings, normalization=mode)
        if (payload['provenance']['settings'] != effective.record(processing=True)
                or _key({name: payload[name] for name in ('units', 'normalization_qc', 'denoising_qc', 'provenance')}) != key):
            raise ValueError("Saved DE settings or QC do not match their identity.")
        final = _restored_output(payload, arrays, image, folder / 'de', reused=True)
    views = _load_views(folder / 'retained-em-views', record['views'],
                        record.get('retained_em_views', []) if schema == 8 else [])
    if schema == 3:
        views = _legacy_views(views, record['linked'])
    em = None
    if schema in (5, 7) or (schema in (6, 8) and 'em' in record):
        em = _load_em(folder / 'em', record['em'], workspace, source, final)
    _validate_views(views, workspace, source, final, em)
    base = (workspace, views, source, settings, final)
    if include_orientation:
        return (*base, em, orientation)
    return (*base, em) if em is not None else base

