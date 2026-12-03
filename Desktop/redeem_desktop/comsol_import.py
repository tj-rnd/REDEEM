"""Convert COMSOL volume text exports into portable scanner gradient profiles."""

import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError

from .gradient_setup import read_profile
from .workspace import _file_digest


COMSOL_AXIS_CHOICES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
LENGTH_TO_MM = {"m": 1000., "cm": 10., "mm": 1., "um": .001}
FIELD_TO_T = {"T": 1., "mT": .001, "uT": 1e-6}


def _scanner_to_map(axes):
    if len(axes) != 3 or any(axis not in COMSOL_AXIS_CHOICES for axis in axes):
        raise ValueError("Choose the signed COMSOL direction of each scanner axis.")
    if len({axis[1] for axis in axes}) != 3:
        raise ValueError("Map scanner X, Y and Z to three different COMSOL axes.")
    transform = np.eye(4)
    transform[:3, :3] = 0.
    for scanner_axis, direction in enumerate(axes):
        transform["XYZ".index(direction[1]), scanner_axis] = -1. if direction[0] == "-" else 1.
    return transform


def _read_comsol(source, component):
    metadata = {}
    with source.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            if not line.lstrip().startswith("%"):
                break
            header = line.lstrip()[1:].strip()
            if header.startswith("x ") or header.startswith("x\t"):
                columns = re.findall(r"(?:[\w.]+)(?:\s+\([^)]+\))?", header)
                metadata["columns"] = columns
            elif ":" in header:
                name, value = header.split(":", 1)
                metadata[name.strip()] = value.strip()
    columns = metadata.get("columns", ())
    expression = re.compile(rf"(?:[\w.]+\.)?{component}\s+\(([^)]+)\)")
    hits = [(i, match.group(1).replace("µ", "u").replace("μ", "u")) for i, column in enumerate(columns)
            if (match := expression.fullmatch(column))]
    if tuple(columns[:3]) != ("x", "y", "z") or len(hits) != 1:
        raise ValueError(f"Export COMSOL volume coordinates x, y, z and a single {component} field column with units.")
    length = metadata.get("Length unit", "").replace("µ", "u").replace("μ", "u")
    column, field = hits[0]
    if length not in LENGTH_TO_MM or field not in FIELD_TO_T:
        raise ValueError("The COMSOL header must declare spatial units and magnetic flux density units.")
    table = np.loadtxt(source, comments="%", usecols=(0, 1, 2, column), ndmin=2, encoding="utf-8-sig")
    if len(table) < 4 or not np.isfinite(table[:, :3]).all() or np.isinf(table[:, 3]).any():
        raise ValueError("Export finite COMSOL coordinates and real field values or NaN.")
    points = table[:, :3] * LENGTH_TO_MM[length]
    values = table[:, 3] * FIELD_TO_T[field]
    return points, values, {**metadata, "length_unit": length, "field_unit": field}


def _raster(points, values, spacing_mm, progress):
    vectors = tuple(np.unique(points[:, dim]) for dim in range(3))
    if (min(map(len, vectors)) >= 2 and math.prod(map(len, vectors)) <= 2 * len(points)
            and all(np.allclose(np.diff(vector), np.diff(vector)[0], rtol=1e-7, atol=1e-8) for vector in vectors)):
        indices = tuple(np.searchsorted(vector, points[:, i]) for i, vector in enumerate(vectors))
        profile = np.full(tuple(len(vector) for vector in vectors[::-1]), np.nan)
        profile[indices[::-1]] = values
        return vectors, profile, "Native regular grid with missing samples retained"

    lower = np.floor(points.min(axis=0) / spacing_mm) * spacing_mm
    upper = np.ceil(points.max(axis=0) / spacing_mm) * spacing_mm
    counts = np.rint((upper - lower) / spacing_mm).astype(int) + 1
    if min(counts) < 2:
        raise ValueError("The field export must cover a three-dimensional volume.")
    vectors = tuple(lo + spacing_mm * np.arange(n) for lo, n in zip(lower, counts, strict=True))
    progress("Interpolating the COMSOL field onto a regular map grid…")
    try:
        field = LinearNDInterpolator(points, values)
    except QhullError as error:
        raise ValueError("Could not interpolate the COMSOL mesh. Export the field on a regular 3D grid.") from error
    x, y = np.meshgrid(vectors[0], vectors[1])
    profile = np.empty(tuple(counts[::-1]), dtype=float)
    for i, z in enumerate(vectors[2]):
        profile[i] = field(x, y, z)
    return vectors, profile, "Linear tetrahedral interpolation within the sampled points' convex hull"


def import_comsol_profile(source, destination, *, axis, component, scanner_axes_in_comsol,
                          spacing_mm=2., fit_radius_mm=40., progress=lambda _: None):
    """Publish a validated scanner-map NPZ from one COMSOL coil solution."""
    source, destination = Path(source), Path(destination)
    if axis not in (0, 1, 2) or component not in ("Bx", "By", "Bz"):
        raise ValueError("Choose the driven scanner coil and the COMSOL field component parallel to B0.")
    if not np.isfinite([spacing_mm, fit_radius_mm]).all() or min(spacing_mm, fit_radius_mm) <= 0:
        raise ValueError("Grid spacing and reference fit radius must be positive millimetre values.")
    if destination.suffix.lower() != ".npz":
        raise ValueError("Save the scanner map with a .npz extension.")
    if destination.exists():
        raise FileExistsError(f"{destination.name} already exists. Choose a new filename or scanner folder.")
    transform = _scanner_to_map(scanner_axes_in_comsol)
    progress("Reading COMSOL field and fitting its signed reference gradient…")
    digest = _file_digest(source)
    points, values, header = _read_comsol(source, component)
    if _file_digest(source) != digest:
        raise ValueError("The COMSOL source changed while it was being read.")
    unique, index, inverse = np.unique(points, axis=0, return_index=True, return_inverse=True)
    if not np.allclose(values, values[index][inverse], rtol=1e-8, atol=1e-12, equal_nan=True):
        raise ValueError("The COMSOL export gives conflicting field values at the same point. Export one coil solution.")
    points, values = unique, values[index]
    center = (np.linalg.norm(points, axis=1) <= fit_radius_mm) & np.isfinite(values)
    design = np.column_stack((points[center] * .001, np.ones(center.sum())))
    fit, _, rank, _ = np.linalg.lstsq(design, values[center], rcond=None)
    slope = float(fit[:3] @ transform[:3, axis])
    if rank != 4 or abs(slope) <= np.finfo(float).eps:
        raise ValueError("The chosen central region does not determine a signed reference slope for this scanner axis.")
    vectors, profile, interpolation = _raster(points, values, spacing_mm, progress)
    affine = np.diag([*(vector[1] - vector[0] for vector in vectors), 1.])
    affine[:3, 3] = [vector[0] for vector in vectors]
    valid = np.isfinite(profile)
    record = {
        "source_name": source.name, "source_sha256": digest, "model": header.get("Model", ""),
        "component": component, "source_length_unit": header["length_unit"], "source_field_unit": header["field_unit"],
        "scanner_axes_in_comsol": list(scanner_axes_in_comsol), "fit_radius_mm": float(fit_radius_mm),
        "fit_nodes": int(center.sum()), "fit_comsol_t_per_m": fit[:3].tolist(),
        "signed_slope_t_per_m": slope, "reference_t": float(fit[3]),
        "interpolation": interpolation, "valid_fraction": float(valid.mean()),
    }
    progress("Saving and checking the reusable scanner map…")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rd-", dir=destination.parent) as temp:
        draft = Path(temp) / "map.npz"
        np.savez_compressed(draft, schema=1, channel="XYZ"[axis], profile=profile, valid_mask=valid,
                            affine_xyz_to_map_mm=affine, scanner_to_map_mm=transform, units="T",
                            signed_slope_t_per_m=slope, reference_t=fit[3],
                            source_provenance=json.dumps(record, allow_nan=False))
        read_profile(draft, axis, 1., (0., 0., 0.))
        if os.name == "nt":
            draft.rename(destination)
        else:
            os.link(draft, destination)
    return record
