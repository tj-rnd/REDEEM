"""Reuse and persist exact distortion correction results in Desktop."""

from contextlib import ExitStack
from dataclasses import replace
from zipfile import BadZipFile

import numpy as np

from .denoising import _claim_run, _key, _publish, _read
from .image_export import read_automatic_image, write_automatic_image


_READ_ERRORS = (AttributeError, BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError)


def _restore_matching(path, record, arrays, key, request, shape, restore):
    qc = record["qc"]
    if (record["key"] != key or _key(qc["request"]) != key
            or qc["method"] != request.get("mode", "B0 conjugate phase preview")
            or any(array.shape != shape for array in arrays)):
        raise ValueError("The saved correction differs from the current input and setup.")
    output = restore(path, record, arrays, reused=True)
    if (qc["coverage"] != float(output.valid.mean())
            or not np.array_equal(qc["coverage_by_slice"], output.valid.mean(axis=(1, 2)))):
        raise ValueError("The saved correction coverage disagrees with its validity mask.")
    return output


def _restore_adjacent(acquisition, path, key, request, shape, diagnostics, restore):
    try:
        saved = read_automatic_image(acquisition, "EM", key, fields=diagnostics)
        if saved is not None:
            saved_path, record, pixels, arrays = saved
            values = (pixels, *(arrays[name] for name in diagnostics))
            output = _restore_matching(path, record, values, key, request, shape, restore)
            if output.valid.any():
                return replace(output, adjacent_path=saved_path)
    except _READ_ERRORS:
        pass  # Keep a valid private result or compute a new one.
    return None


def _working_result(path, key, request, shape, fields, calculate, restore, *,
                    legacy, allow_cache_failure, remember):
    cache_error = None
    with ExitStack() as claim:
        try:
            claim.enter_context(_claim_run(path))
        except OSError as error:
            if not allow_cache_failure:
                raise
            cache_error = str(error)

        if cache_error is None and path.is_dir():
            try:
                record, arrays = _read(path, key, fields)
                return _restore_matching(path, record, arrays, key, request, shape, restore), None
            except _READ_ERRORS as error:
                if not allow_cache_failure:
                    raise
                # Preserve the failed artifact. A fresh adjacent image can still be saved.
                cache_error = str(error)

        if legacy is not None:
            legacy_path, legacy_key, legacy_request = legacy
            if legacy_path.is_dir():
                try:
                    record, arrays = _read(legacy_path, legacy_key, fields)
                    return _restore_matching(legacy_path, record, arrays, legacy_key,
                                             legacy_request, shape, restore), None
                except _READ_ERRORS:
                    pass  # A damaged legacy artifact cannot supply a new result.

        qc, arrays = calculate()
        record = {"key": key, "qc": qc}
        output = restore(path, record, arrays, reused=False)
        if cache_error is None:
            try:
                _publish(path, record, **dict(zip(fields, arrays, strict=True)))
            except OSError as error:
                if not allow_cache_failure:
                    raise
                cache_error = str(error)
            else:
                remember(path)
        return output, cache_error


def stored_em_result(cache, request, shape, geometry, fields, calculate, restore, *,
                     automatic_acquisition, allow_uncached=False, progress, remember, legacy_request=None):
    """Reuse an intact result for the current or verified legacy request."""
    key = _key(request)
    path = cache / "em" / key[:24]
    diagnostics = fields[1:]
    legacy = None
    if legacy_request is not None:
        legacy_key = _key(legacy_request)
        legacy = (cache / "em" / legacy_key[:24], legacy_key, legacy_request)

    if automatic_acquisition is not None:
        output = _restore_adjacent(automatic_acquisition, path, key, request, shape, diagnostics, restore)
        if output is not None:
            return output
        if legacy is not None:
            output = _restore_adjacent(automatic_acquisition, *legacy, shape, diagnostics, restore)
            if output is not None:
                return output

    output, cache_error = _working_result(
        path, key, request, shape, fields, calculate, restore, legacy=legacy,
        allow_cache_failure=automatic_acquisition is not None or allow_uncached, remember=remember,
    )
    if automatic_acquisition is None or not output.valid.any():
        return output

    progress("Saving corrected image beside the scan…")
    arrays = output.arrays()
    # Preserve the verified historical request when promoting an old private result.
    key = _key(output.qc["request"])
    try:
        adjacent = write_automatic_image(
            automatic_acquisition, "EM", key, pixels=output.corrected, units=request["units"],
            geometry=geometry, metadata={}, record={"key": key, "qc": output.qc},
            arrays={name: arrays[name] for name in diagnostics},
        )
        if adjacent is not None:
            return replace(output, adjacent_path=adjacent)
        error = "Could not locate the original scan for saving."
    except (OSError, ValueError) as failure:
        error = str(failure)
    if cache_error is not None:
        raise OSError(f"Could not save the correction in the working cache or beside the scan.\n{cache_error}\n{error}")
    return replace(output, adjacent_error=error)

