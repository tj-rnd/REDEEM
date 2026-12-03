"""Display-only Fourier previews and pixel mapping for the desktop Viewer."""

from dataclasses import dataclass

import numpy as np

from redeem import centered_transform


DOMAINS = {"image": "Image", "kspace": "k-space"}
COMPONENTS = {"real": "Real", "imaginary": "Imaginary", "magnitude": "Magnitude", "phase": "Phase"}
SCALES = {"linear": "Linear", "log": "Log"}


@dataclass(frozen=True)
class ViewOrientation:
    """Clockwise quarter-turns after an optional left-right reflection."""

    turns: int = 0
    mirrored: bool = False

    def __post_init__(self):
        if type(self.turns) is not int or not 0 <= self.turns < 4 or type(self.mirrored) is not bool:
            raise ValueError("Invalid saved Viewer orientation.")

    def rotate(self, turns):
        return ViewOrientation((self.turns + turns) % 4, self.mirrored)

    def flip_horizontal(self):
        return ViewOrientation(-self.turns % 4, not self.mirrored)

    def flip_vertical(self):
        return ViewOrientation((2 - self.turns) % 4, not self.mirrored)

    def inverse(self):
        return self if self.mirrored else ViewOrientation(-self.turns % 4)

    def map_box(self, box, *, width, height):
        """Transform half-open x and y edges using the input raster dimensions."""
        x0, y0, x1, y1 = box
        if self.mirrored:
            x0, x1 = width - x1, width - x0
        for _ in range(self.turns):
            x0, y0, x1, y1 = height - y1, x0, height - y0, x1
            width, height = height, width
        return x0, y0, x1, y1

    def apply(self, pixels):
        """Apply the screen orientation to a grayscale or RGB raster."""
        if self.mirrored:
            pixels = np.fliplr(pixels)
        if self.turns:
            pixels = np.rot90(pixels, -self.turns, axes=(0, 1))
        return np.ascontiguousarray(pixels)


def transformed_volume(volume, *, inverse):
    """Use the full working grid, with missing voxels zero-filled for display."""
    finite = np.isfinite(volume)
    source = volume if finite.all() else np.where(finite, volume, 0)
    transformed = centered_transform(source, inverse=inverse)
    magnitude = np.abs(transformed)
    peak = magnitude.max()
    if not inverse:
        # A forward FFT of a zero-filled reconstruction can leave tiny values
        # in empty planes. Do not auto-window floating-point roundoff as signal.
        roundoff = 8 * np.finfo(np.float64).eps * peak
        transformed[magnitude <= roundoff] = 0
    if volume.dtype in (np.dtype("complex64"), np.dtype("float32")) and peak <= np.finfo(np.float32).max:
        return transformed.astype(np.complex64)
    return transformed


def _component_values(source, component):
    if component == "magnitude":
        return np.abs(source)
    if component == "real":
        return source.real
    if component == "imaginary":
        return source.imag
    return np.angle(source)


def _amplitude_limit(amplitude, valid):
    finite = amplitude[valid]
    if not finite.size:
        return 1.0
    high = float(np.percentile(finite, 99.5, overwrite_input=True))
    return high or float(finite.max()) or 1.0


def viewer_limit(volume, view):
    """Return one display limit for all finite slices of the selected component."""
    component = view.display_component
    if component == "phase":
        return np.pi
    values = _component_values(volume, component)
    amplitude = values if component == "magnitude" else np.abs(values)
    return _amplitude_limit(amplitude, np.isfinite(volume) & np.isfinite(values))


def viewer_pixels(plane, view, *, color_field=False, limit=None):
    """Map one complex slice to display pixels using an optional shared limit."""
    component = view.display_component
    values = _component_values(plane, component)
    valid = np.isfinite(plane) & np.isfinite(values)
    amplitude = values if component == "magnitude" else np.abs(values)
    high = limit
    if high is None:
        high = np.pi if component == "phase" else _amplitude_limit(amplitude, valid)

    # Clip before division to avoid overflow for large outliers.
    normalized = np.minimum(np.where(valid, amplitude, 0), high) / high
    if view.display_scale == "log":
        normalized = np.log1p(99 * normalized) / np.log(100)
    if color_field:
        positive = np.where(values > 0, 0, normalized)
        negative = np.where(values < 0, 0, normalized)
        pixels = np.stack((1 - positive, 1 - normalized, 1 - negative), axis=-1)
    else:
        pixels = normalized if component == "magnitude" else (1 + np.sign(np.where(valid, values, 0)) * normalized) / 2

    gain = 2 ** (view.contrast / 50)
    pixels = np.clip(0.5 + (pixels - 0.5) * gain + view.brightness / 200, 0, 1)
    if not valid.all():
        if pixels.ndim == 2:
            pixels = np.broadcast_to(pixels[..., None], (*pixels.shape, 3)).copy()
        pixels[~valid] = (0.25, 0.32, 0.37)
    return np.ascontiguousarray(pixels * 255, dtype=np.uint8)
