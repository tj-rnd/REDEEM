"""Predict the preimage of the acquired Fourier box on scanner-space cuts."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from redeem.em import map_gradient_coordinates

from .gradient_em import gradient_channels


@dataclass(frozen=True)
class BoundaryPlane:
    cut_axis: int
    slice_number: int
    position_mm: float
    x_axis: int
    y_axis: int
    x_mm: np.ndarray
    y_mm: np.ndarray
    margins_mm: dict
    regions: np.ndarray
    b0_shift_mm: np.ndarray | None = None


@dataclass(frozen=True)
class BoundaryPoint:
    """FoV predictions and map diagnostics at one physical lab point.

    An inside status of None means the model is unconfigured or unavailable.
    The B0-only readout slope is a local estimate independent of the gradient
    determinant. Neither is a combined-map Jacobian.
    """

    position_xyz_mm: tuple[float, float, float]
    nominal_inside: bool
    b0_inside: bool | None
    gradient_inside: bool | None
    combined_inside: bool | None
    coverage_limit: str
    b0_map_missing: bool
    gradient_map_missing: bool
    gradient_jacobian_nonpositive: bool
    b0_shift_mm: float | None
    gradient_determinant: float | None
    b0_readout_slope: float | None
    b0_clearance_change_mm: float | None


@dataclass(frozen=True)
class BoundaryPlot:
    planes: tuple
    models: tuple
    reference: str
    compared: str
    readout: str
    pe1: str
    pe2: str
    shape_zyx: tuple
    affine: np.ndarray
    frame: str
    native_positions_xyz: tuple
    nominal_bounds_xyz_mm: np.ndarray
    _inspect_point: Callable[[Sequence[float]], BoundaryPoint] = field(repr=False, compare=False)
    b0_source: str | None = None
    b0_shift_limit_mm: float | None = None
    b0_shift_default_limit_mm: float | None = None

    @property
    def slice_numbers_xyz(self):
        return tuple(plane.slice_number for plane in self.planes)

    def inspect_point(self, position_xyz_mm: Sequence[float]) -> BoundaryPoint:
        """Evaluate the plot's maps at an exact finite lab XYZ position in mm."""
        return self._inspect_point(position_xyz_mm)


def _grid_sampler(values, affine, support=None):
    axes = tuple(np.arange(length) for length in values.shape)
    known = np.where(support, values, 0) if support is not None else values
    sample = RegularGridInterpolator(axes, known, bounds_error=False, fill_value=np.nan)
    covered = (RegularGridInterpolator(axes, support.astype(float), bounds_error=False, fill_value=0)
               if support is not None else None)

    def at(points):
        index = np.linalg.solve(affine[:3, :3], (points - affine[:3, 3]).T)[::-1].T
        result = sample(index)
        if covered is not None:
            result[covered(index) < 1 - 1e-12] = np.nan
        return result

    return at


def sample_outline(plot, mask):
    """Sample a registered native-grid mask on the same cuts as the plot."""
    sample = _grid_sampler(mask, plot.affine)
    return tuple(
        sample(_plane_points(p.cut_axis, p.position_mm, p.x_axis, p.y_axis, p.x_mm, p.y_mm))
        .reshape(p.regions.shape)
        for p in plot.planes
    )


def _plane_points(cut, position, x_axis, y_axis, x_mm, y_mm):
    points = np.empty((len(y_mm), len(x_mm), 3))
    points[..., cut] = position
    points[..., x_axis] = x_mm
    points[..., y_axis] = y_mm[:, None]
    return points.reshape(-1, 3)


def _box(query_mm, lengths_mm, directions, support):
    oriented = query_mm * directions
    half = lengths_mm / 2
    margin = np.min(half - np.abs(query_mm), axis=-1)
    inside = support & ((oriented >= -half) & (oriented < half)).all(axis=-1)
    # Preserve which zero-margin edge is included for contouring a slice on a face.
    margin = np.where((margin == 0) & ~inside, -0.0, margin)
    return np.where(support, margin, np.nan), inside


def _coverage_limit(nominal_inside, active_inside, b0_inside, gradient_inside):
    if active_inside is None:
        return "unknown"
    if active_inside:
        return "recovered_by_b0" if gradient_inside is False else "inside"
    if not nominal_inside:
        return "outside_nominal"
    if b0_inside is False and gradient_inside is False:
        return "both_independent"
    if b0_inside is False:
        return "b0"
    if gradient_inside is False:
        return "gradient"
    return "both_required"


def predict_fov_boundaries(setup, shape_zyx=None, *, slice_numbers_xyz=None, previous=None):
    """Predict one FoV boundary cut per scanner axis for the given setup.

    Slice numbers are one-based in native order. Pass a previous prediction
    for the same setup and grid to reuse cuts whose slice numbers match.
    """
    return prepare_fov_prediction(setup, shape_zyx)(slice_numbers_xyz, previous=previous)


def prepare_fov_prediction(setup, shape_zyx=None):
    """Prepare map samplers for repeated cuts of one Cartesian acquisition.

    Positive margin is inside the encoded box. Region codes are unchanged,
    reference only, comparison only and undefined. Coordinates are scanner mm.
    The combined prediction adds the B0 readout displacement to the gradient
    coordinate at the same physical location. Sample original SPDS nodes when
    available, using the acquisition grid only for the box and slice positions.
    The B0 overlay uses the same signed displacement as the B0 contour.
    Its full and automatic display limits come from the supported field values.
    Each returned plot also evaluates exact lab points with these same samplers.
    """
    details = setup.details
    affine = np.asarray(details["affine_xyz_to_world_mm"], dtype=float)
    basis = affine[:3, :3]
    native_axes_xyz = np.argmax(np.abs(basis), axis=0)
    cols = np.arange(3)
    pitches = basis[native_axes_xyz, cols]
    aligned = np.zeros((3, 3))
    aligned[native_axes_xyz, cols] = pitches
    if (len(set(native_axes_xyz)) != 3 or not np.allclose(aligned, basis, atol=1e-7, rtol=0)
            or not np.all(pitches)):
        raise ValueError("FoV boundary plots need a Cartesian grid aligned with scanner XYZ.")

    gradient = getattr(setup, "gradient", None)
    shape = gradient.shape_zyx if gradient is not None else shape_zyx
    if shape is None or len(shape) != 3 or min(shape) < 2:
        raise ValueError("Select the matching 3D EM input image or acquisition to define the FoV.")
    shape = tuple(shape)
    if shape_zyx is not None and tuple(shape_zyx) != shape:
        raise ValueError("The EM input shape differs from the registered Fourier grid.")
    size = np.empty(3, dtype=int)
    size[native_axes_xyz] = shape[::-1]
    signed_step_cpm = np.empty(3)
    if gradient is not None:
        for axis, modes in zip(gradient.scanner_axes_zyx, gradient.modes_cpm_zyx, strict=True):
            signed_step_cpm[axis] = (modes[-1] - modes[0]) / (len(modes) - 1)
        shift = gradient.shift_xyz_mm
        channels = gradient_channels(gradient)
    else:
        signed_step_cpm[native_axes_xyz] = 1000 / (np.asarray(shape[::-1]) * pitches)
        shift = -(basis @ (np.asarray(shape[::-1]) // 2) + affine[:3, 3])
        channels = ()
    lengths = 1000 / np.abs(signed_step_cpm)
    nominal_bounds = -shift[:, None] + lengths[:, None] * np.array([-.5, .5])
    directions = np.sign(signed_step_cpm)
    # Native xyz columns are readout, phase encoding and partition encoding.
    readout_axis = native_axes_xyz[0]
    readout, pe1, pe2 = (
        f"{'+' if directions[axis] > 0 else '−'}{'XYZ'[axis]}" for axis in native_axes_xyz
    )

    native_spds = getattr(setup, "native_spds", None)
    field = native_spds if native_spds is not None else setup.field
    b0_source = None
    b0_shift_limit_mm = None
    b0_shift_default_limit_mm = None
    readout_probe = None
    if field is not None:
        b0_source = "Original SPDS grid" if native_spds is not None else "Saved setup grid"
        if field.geometry.world_frame != details["world_frame"]:
            raise ValueError("The B0 map must share the acquisition coordinate frame.")
        clock = np.asarray(details["effective_readout_times_s"], dtype=float)
        dwell = np.diff(clock)
        origin = np.asarray(details["fourier_origin_world_mm"], dtype=float)
        if not np.allclose(origin, -shift, rtol=0, atol=1e-6):
            raise ValueError("The B0 Fourier origin differs from the acquisition grid origin.")
        if (len(clock) != shape[-1] or not np.all(dwell > 0)
                or not np.allclose(dwell, dwell.mean(), atol=1e-12, rtol=1e-6)):
            raise ValueError("B0 boundary prediction needs uniform increasing readout times for the selected grid.")
        mm_per_hz = 1000 * dwell.mean() / signed_step_cpm[readout_axis]
        readout_vector = np.eye(3)[readout_axis]
        grid_direction = np.linalg.solve(field.geometry.affine_xyz_to_world_mm[:3, :3], readout_vector)
        # A small fraction of the source grid spacing keeps the estimate local.
        readout_probe = readout_vector * (0.001 / np.max(np.abs(grid_direction)))
        absolute_hz = np.abs(field.values[field.valid_mask])
        maximum_hz = float(absolute_hz.max())
        automatic_hz = float(np.percentile(absolute_hz, 95)) or maximum_hz
        b0_shift_limit_mm = float(maximum_hz * abs(mm_per_hz))
        b0_shift_default_limit_mm = float(automatic_hz * abs(mm_per_hz))
    if gradient is not None and field is not None:
        models, reference, compared = ("b0", "gradient", "combined"), "gradient", "combined"
    elif gradient is not None:
        models, reference, compared = ("gradient",), "ideal", "gradient"
    elif field is not None:
        models, reference, compared = ("b0",), "ideal", "b0"
    else:
        raise ValueError("Open an EM setup with a B0 map or gradient profiles.")

    order = np.argsort(native_axes_xyz)
    native_positions = tuple(affine[axis, 3] + pitches[order[axis]] * np.arange(n)
                             for axis, n in enumerate(size))
    sample_field = (_grid_sampler(field.values, field.geometry.affine_xyz_to_world_mm, field.valid_mask)
                    if field is not None else None)
    padded = lengths / 2 + np.minimum(24, lengths / 5)
    coordinates = [
        np.linspace(-shift[axis] - padded[axis], -shift[axis] + padded[axis],
                    int(np.clip(np.ceil(padded[axis]) + 1, 81, 221)))
        for axis in range(3)
    ]

    def evaluate(points, *, include_nominal=False):
        ideal = points + shift
        gradient_supported = determinant = None
        if gradient is not None:
            deformed, determinant, gradient_supported = map_gradient_coordinates(points, channels)
            gradient_ok = gradient_supported & (determinant > 0)
            deformed += shift
        b0_shift = None
        if sample_field is not None:
            field_hz = sample_field(points)
            b0_ok = np.isfinite(field_hz)
            b0_shift = field_hz * mm_per_hz
            displacement = np.zeros_like(points)
            displacement[:, readout_axis] = b0_shift

        results = {}
        if include_nominal or reference == "ideal":
            results["ideal"] = _box(ideal, lengths, directions, np.ones(len(points), dtype=bool))
        if sample_field is not None:
            results["b0"] = _box(ideal + displacement, lengths, directions, b0_ok)
        if gradient is not None:
            results["gradient"] = _box(deformed, lengths, directions, gradient_ok)
        if "combined" in models:
            results["combined"] = _box(deformed + displacement, lengths, directions, gradient_ok & b0_ok)
        return results, b0_shift, gradient_supported, determinant

    def inspect_point(position_xyz_mm):
        point = np.asarray(position_xyz_mm, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("Provide one finite lab XYZ position in millimetres.")
        results, b0_shift, gradient_supported, determinant = evaluate(point[None, :], include_nominal=True)
        inside = {name: bool(status[0]) if np.isfinite(margin[0]) else None
                  for name, (margin, status) in results.items()}
        nominal_inside = inside["ideal"]
        b0_inside = inside.get("b0")
        gradient_inside = inside.get("gradient")
        combined_inside = inside.get("combined")
        gradient_missing = gradient_supported is not None and not gradient_supported[0]
        gradient_det = float(determinant[0]) if determinant is not None and not gradient_missing else None
        b0_missing = b0_shift is not None and not np.isfinite(b0_shift[0])
        b0_value = float(b0_shift[0]) if b0_shift is not None and not b0_missing else None

        b0_slope = None
        if b0_value is not None:
            before, after = sample_field(np.array([point - readout_probe, point + readout_probe]))
            if np.isfinite([before, after]).all():
                b0_slope = float(1 + mm_per_hz * (after - before) / (2 * readout_probe[readout_axis]))
        b0_clearance_change = None
        if combined_inside is not None and gradient_inside is not None:
            b0_clearance_change = float(results["combined"][0][0] - results["gradient"][0][0])
        return BoundaryPoint(
            position_xyz_mm=(float(point[0]), float(point[1]), float(point[2])),
            nominal_inside=nominal_inside,
            b0_inside=b0_inside,
            gradient_inside=gradient_inside,
            combined_inside=combined_inside,
            coverage_limit=_coverage_limit(nominal_inside, inside[compared], b0_inside, gradient_inside),
            b0_map_missing=bool(b0_missing),
            gradient_map_missing=bool(gradient_missing),
            gradient_jacobian_nonpositive=gradient_det is not None and gradient_det <= 0,
            b0_shift_mm=b0_value,
            gradient_determinant=gradient_det,
            b0_readout_slope=b0_slope,
            b0_clearance_change_mm=b0_clearance_change,
        )

    def predict(slice_numbers_xyz=None, *, previous=None):
        if slice_numbers_xyz is None:
            slice_numbers_xyz = tuple(n // 2 + 1 for n in size)
        if len(slice_numbers_xyz) != 3 or any(
                int(i) != i or not 1 <= i <= n for i, n in zip(slice_numbers_xyz, size, strict=True)):
            raise ValueError("Choose one in-range native slice number per scanner axis.")
        planes = []
        for cut, number in enumerate(map(int, slice_numbers_xyz)):
            if previous is not None and previous.planes[cut].slice_number == number:
                planes.append(previous.planes[cut])
                continue
            y_axis, x_axis = (axis for axis in range(3) if axis != cut)
            x_mm, y_mm = coordinates[x_axis], coordinates[y_axis]
            position = native_positions[cut][number - 1]
            points = _plane_points(cut, position, x_axis, y_axis, x_mm, y_mm)
            results, b0_shift, _, _ = evaluate(points)
            ref, ref_inside = results[reference]
            cmp, cmp_inside = results[compared]
            regions = np.where(~np.isfinite(ref) | ~np.isfinite(cmp), 3,
                               np.where(ref_inside & ~cmp_inside, 1, np.where(cmp_inside & ~ref_inside, 2, 0)))
            dims = len(y_mm), len(x_mm)
            margins = {model: results[model][0].reshape(dims) for model in models}
            planes.append(BoundaryPlane(cut, int(number), float(position), x_axis, y_axis, x_mm, y_mm,
                                        margins, regions.reshape(dims),
                                        b0_shift.reshape(dims) if b0_shift is not None else None))
        return BoundaryPlot(tuple(planes), models, reference, compared, readout, pe1, pe2, shape, affine,
                            details["world_frame"], native_positions, nominal_bounds, inspect_point, b0_source,
                            b0_shift_limit_mm, b0_shift_default_limit_mm)

    return predict
