"""Generate all preview inputs from a seeded mathematical phantom and toy maps."""
import argparse
import json
from pathlib import Path

import ismrmrd
from ismrmrd import xsd
import numpy as np

from redeem import ImageGeometry, centered_transform
from redeem.em import EM_CONVENTION, OffResonanceMap
from redeem_desktop.em import em_input_identity
from redeem_desktop.em_hdf5 import combine_setup, save_hdf5_setup
from redeem_desktop.gradient_setup import prepare_gradient_setup
from redeem_desktop.workspace import open_mrd1
from test_mrd2_workspace import SHAPE as MRD2_SHAPE, _write_acquisition
from test_prepare_data import save_source, save_spds


SHAPE_XYZ = (24, 20, 12)
FOV_XYZ_MM = (160, 120, 80)
DWELL_US = 20


def write_scan(path, *, first_partition=0):
    nx, ny, nz = SHAPE_XYZ
    z, y, x = np.meshgrid(*(np.linspace(-1, 1, n) for n in (nz, ny, nx)), indexing="ij")
    body = (x / .65) ** 2 + (y / .72) ** 2 + (z / .67) ** 2 < 1
    insert = ((x - .25) / .16) ** 2 + ((y + .24) / .19) ** 2 + (z / .38) ** 2 < 1
    rng = np.random.default_rng(20261201)

    def noise(shape):
        return .035 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))

    image = (.8 * body + .67 * insert) * np.exp(.22j * (x - y)) + noise(body.shape)
    kspace = centered_transform(image)
    space = xsd.encodingSpaceType(
        matrixSize=xsd.matrixSizeType(x=nx, y=ny, z=nz),
        fieldOfView_mm=xsd.fieldOfViewMm(x=FOV_XYZ_MM[0], y=FOV_XYZ_MM[1], z=FOV_XYZ_MM[2]),
    )
    header = xsd.ismrmrdHeader(
        experimentalConditions=xsd.experimentalConditionsType(H1resonanceFrequency_Hz=2_000_000),
        encoding=[xsd.encodingType(encodedSpace=space, reconSpace=space,
                                   encodingLimits=xsd.encodingLimitsType(),
                                   trajectory=xsd.trajectoryType.CARTESIAN)],
    )
    with ismrmrd.Dataset(str(path), "dataset", create_if_needed=True) as dataset:
        dataset.write_xml_header(xsd.ToXML(header))
        for _ in range(24):
            record = ismrmrd.Acquisition.from_array(noise((1, nx)).astype(np.complex64))
            record.setFlag(ismrmrd.ACQ_IS_NOISE_MEASUREMENT)
            record.center_sample = nx // 2
            record.sample_time_us = DWELL_US
            dataset.append_acquisition(record)
        for z_index in range(first_partition, nz):
            for y_index in range(ny):
                samples = kspace[z_index, y_index][None].astype(np.complex64)
                record = ismrmrd.Acquisition.from_array(samples)
                record.idx.kspace_encode_step_1 = y_index
                record.idx.kspace_encode_step_2 = z_index
                record.center_sample = nx // 2
                record.sample_time_us = DWELL_US
                record.read_dir = (1, 0, 0)
                record.phase_dir = (0, 1, 0)
                record.slice_dir = (0, 0, 1)
                dataset.append_acquisition(record)


def write_setups(folder, scan):
    source = open_mrd1(scan)
    identity = em_input_identity("re", source, None)
    shape = source.source.data.shape
    affine = np.diag([*(extent / n for extent, n in zip(FOV_XYZ_MM, SHAPE_XYZ)), 1.])
    affine[:3, 3] = -affine[:3, :3] @ (np.array(SHAPE_XYZ) // 2)
    modes = [
        ((np.arange(n) - n // 2) * 1000 / extent).tolist()
        for n, extent in zip(shape, FOV_XYZ_MM[::-1])
    ]
    grid = folder / "Fourier_grid.json"
    grid.write_text(json.dumps({
        "schema": 1, "input": identity, "image_fourier_basis": "centered_fft",
        "shape_zyx": shape, "scanner_axes_zyx": [2, 1, 0],
        "affine_xyz_to_world_mm": affine.tolist(), "scanner_to_encoded_shift_xyz_mm": [0, 0, 0],
        "modes_cpm_zyx": modes, "registration_evidence": "Analytic synthetic phantom grid.",
    }, indent=2) + "\n", encoding="utf-8")
    profile_path = folder / "Synthetic_X.npz"
    profile_affine = np.diag([20., 20., 20., 1.])
    profile_affine[:3, 3] = [-160, -160, -160]
    x_mm = np.indices((17, 17, 17))[2] * 20. - 160.
    np.savez_compressed(
        profile_path, schema=1, channel="X", profile=x_mm, valid_mask=np.ones(x_mm.shape, bool),
        affine_xyz_to_map_mm=profile_affine, scanner_to_map_mm=np.eye(4),
        units="mm", signed_slope_t_per_m=.001, reference_t=0.,
    )
    gradient_details, gradient = prepare_gradient_setup(scan, grid, [(0, profile_path, 1.03, (0, 0, 0))])
    save_hdf5_setup(None, gradient_details, folder / "Gradient_setup.h5", gradient=gradient)
    field = OffResonanceMap(
        values=190 + 8. * np.indices(shape)[2], valid_mask=np.ones(shape, bool),
        geometry=ImageGeometry(affine_xyz_to_world_mm=affine, world_frame="scanner_xyz"),
        units="Hz", reference_frame_id="synthetic frame", frequency_reference_id="synthetic carrier",
        source_id="analytic pilot field",
    )
    b0_details = {
        "schema": 1, "convention": EM_CONVENTION, "input": identity,
        "affine_xyz_to_world_mm": affine.tolist(), "world_frame": "scanner_xyz",
        "reference_frame_id": field.reference_frame_id, "frequency_reference_id": field.frequency_reference_id,
        "registration_evidence": "Analytic synthetic field on the declared grid.",
        "effective_readout_times_s": ((np.arange(shape[-1]) - shape[-1] // 2) * DWELL_US * 1e-6).tolist(),
        "fourier_origin_world_mm": [0., 0., 0.],
        "intensity_domain": "signal", "correction_state": "uncorrected",
    }
    b0_path = folder / "B0_setup.h5"
    save_hdf5_setup(field, b0_details, b0_path)
    combined_field, combined_details, gradient = combine_setup(b0_path, gradient_details, gradient)
    save_hdf5_setup(combined_field, combined_details, folder / "B0_gradient_setup.h5", gradient=gradient)


def write_native_mrd2(path):
    adc = np.linspace(.0006, .0009, np.prod(MRD2_SHAPE), dtype=np.float32).reshape(MRD2_SHAPE)
    adc[0, 0, 0] = np.nan
    _write_acquisition(path, (0, 1), adc=adc)


def generate(folder):
    folder.mkdir(parents=True, exist_ok=False)
    full = folder / "Full"
    full.mkdir()
    scan = full / "scan.h5"
    write_scan(scan)
    write_setups(full, scan)
    pf = folder / "Partial-Fourier"
    pf.mkdir()
    write_scan(pf / "scan.h5", first_partition=3)
    marge = folder / "MaRGE-SPDS"
    marge.mkdir()
    save_source(marge / "Synthetic_STIRLLR.mat", fully_sampled=True)
    save_spds(marge / "Synthetic_SPDS.mat")
    native = folder / "Native-MRD2"
    native.mkdir()
    write_native_mrd2(native / "synthetic_sets.mrd")
    print(f"Generated synthetic data at {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new folder for the generated data")
    generate(parser.parse_args().destination)


if __name__ == "__main__":
    main()

