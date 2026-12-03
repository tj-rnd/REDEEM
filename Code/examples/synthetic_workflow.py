"""Check the headless installed CORE on generated arrays."""

import numpy as np

from redeem import CartesianKSpace, ImageGeometry, centered_transform, reconstruct_fft
from redeem.em import (
    CartesianEMEncoding,
    EMInput,
    GradientEncoding,
    OffResonanceMap,
    correct_b0_distortion,
    correct_gradient_distortion,
)


def main():
    shape = (4, 6, 8)
    z, y, x = np.indices(shape)
    truth = (1 + x + 2 * y + z) * np.exp(.12j * (x - y))
    spacing = np.array([4., 3., 2.])
    affine = np.diag([*spacing, 1.])
    affine[:3, 3] = -spacing * (np.array(shape[::-1]) // 2)
    geometry = ImageGeometry(affine_xyz_to_world_mm=affine, world_frame="synthetic_xyz")
    support = np.ones(shape[:2], dtype=bool)
    kspace = CartesianKSpace(
        data=centered_transform(truth),
        measured_mask=support,
        geometry=geometry,
    )
    result = reconstruct_fft(kspace)
    image = result.non_denoised
    np.testing.assert_allclose(image.data, truth, atol=1e-12)

    modes = tuple(
        (np.arange(count) - count // 2) * 1000 / (count * step)
        for count, step in zip(shape, spacing[::-1])
    )
    field = OffResonanceMap(
        values=np.zeros(shape),
        valid_mask=np.ones(shape, bool),
        geometry=geometry,
        units="Hz",
        reference_frame_id="synthetic reference",
        frequency_reference_id="synthetic carrier",
        source_id="generated zero field",
    )
    encoding = CartesianEMEncoding(
        k_axes_cycles_per_m=modes,
        effective_readout_times_s=(np.arange(shape[-1]) - shape[-1] // 2) * 20e-6,
        readout_direction_world=np.array([1., 0., 0.]),
        fourier_origin_world_mm=np.zeros(3),
        reference_frame_id=field.reference_frame_id,
        frequency_reference_id=field.frequency_reference_id,
        source_id="generated Cartesian encoding",
    )
    b0 = correct_b0_distortion(EMInput(
        image=image,
        field_map=field,
        encoding=encoding,
        image_source_id="generated FFT image",
        image_reference_frame_id=field.reference_frame_id,
        image_frequency_reference_id=field.frequency_reference_id,
        registration_evidence="Synthetic map and image share the declared grid.",
        intensity_domain="signal",
        correction_state="uncorrected",
        measured_mask_zy=support,
        support_source="explicit synthetic acquisition mask",
    ))
    assert b0.valid_mask.all()
    np.testing.assert_allclose(b0.corrected, truth, atol=1e-12)

    gradient = correct_gradient_distortion(
        image.data,
        GradientEncoding(
            shape_zyx=shape,
            modes_cycles_per_m=modes,
            scanner_axis_for_native=(2, 1, 0),
            image_to_scanner_mm=affine,
            scanner_to_encoded_shift_mm=np.zeros(3),
            fully_sampled=True,
        ),
        (),
        fourier_backend="direct",
    )
    assert gradient.valid_mask.all()
    np.testing.assert_allclose(gradient.corrected, truth, atol=1e-12)
    print("Centered FFT, zero-field B0 and direct gradient identity passed.")


if __name__ == "__main__":
    main()

