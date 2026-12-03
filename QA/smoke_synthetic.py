"""Check the exact bundled synthetic files without changing the extracted ZIP."""
from importlib.util import find_spec
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from redeem_desktop import denoising, em, workspace
from redeem_desktop.em_hdf5 import load_hdf5_setup
from redeem_desktop.gradient_em import correct_gradient_em
from redeem_desktop.image_source import QuantitativeImage, image_choices, open_image
from redeem_desktop.prepare_marge import convert_marge
from redeem_desktop.prepare_spds import prepare_spds_setup


def check_folder(root):
    scan = root / "Full/scan.h5"
    scan_digest = workspace._file_digest(scan)
    fresh = root / "first-cache"
    reused = root / "empty-cache"
    recon = workspace.fft(workspace.open_mrd1(scan), fresh, save_adjacent=True)
    again = workspace.fft(workspace.open_mrd1(scan), reused, save_adjacent=True)
    assert again.origin == "adjacent" and again.adjacent_path == scan.with_name("reconstructed.h5")
    image = recon.result.non_denoised
    np.testing.assert_array_equal(image.data, again.result.non_denoised.data)
    print("FFT and exact adjacent RE reuse passed.")

    if find_spec("bm4d") is not None:
        settings = denoising.DenoisingSettings(normalization="auto")
        args = {"workspace": recon, "automatic_acquisition": recon}
        first_de = denoising.run_denoising(image, settings, fresh, **args)
        second_de = denoising.run_denoising(image, settings, reused, **args)
        assert not first_de.reused and second_de.reused
        assert second_de.adjacent_path == scan.with_name("denoised.h5")
        np.testing.assert_array_equal(first_de.pair.output_image.data, second_de.pair.output_image.data)
        assert np.isfinite(first_de.pair.output_image.data).all()
        assert not np.array_equal(first_de.pair.input_image.data, first_de.pair.output_image.data)
        print("Native BM4D, measured-noise preparation and exact adjacent DE reuse passed.")
    else:
        print("Optional BM4D absent. Skipping its native smoke check.")

    identity = em.em_input_identity("re", recon, None)
    for index, name in enumerate(("B0_setup.h5", "Gradient_setup.h5", "B0_gradient_setup.h5"), start=1):
        setup = load_hdf5_setup(scan.with_name(name))
        if setup.gradient is None:
            correct = em.correct_em
            args = {
                "mask": recon.source.measured_mask,
                "support_source": recon.source.metadata.get("support_source"),
            }
        else:
            correct = correct_gradient_em
            args = {"acquisition": recon.source, "acquisition_path": scan}
        args["automatic_acquisition"] = recon
        first = correct(image, identity, setup, fresh, **args)
        second = correct(image, identity, setup, reused, **args)
        file_name = "corrected.h5" if index == 1 else f"corrected_{index}.h5"
        assert not first.reused and second.reused
        assert second.adjacent_path == scan.with_name(file_name)
        np.testing.assert_array_equal(first.valid, second.valid)
        np.testing.assert_array_equal(first.corrected, second.corrected)
        assert first.qc == second.qc and first.valid.any()
        if setup.gradient is not None:
            assert first.qc["gradient"]["fourier"]["backend"] == "finufft"
        print(f"{setup.mode} and exact adjacent EM reuse passed. Valid coverage {first.valid.mean():.1%}.")

    partial = root / "Partial-Fourier/scan.h5"
    partial_digest = workspace._file_digest(partial)
    pf = workspace.open_mrd1(partial)
    assert pf.source.measured_mask.mean() == .75
    pocs = workspace.configure(pf, workspace.ReconstructionSettings("pocs", max_iterations=50, tolerance=1e-5))
    result = workspace.reconstruct(pocs, fresh, save_adjacent=True)
    assert np.isfinite(result.result.non_denoised.data).all()
    assert result.adjacent_path == partial.with_name("reconstructed.h5")
    assert workspace._file_digest(partial) == partial_digest
    assert workspace._file_digest(scan) == scan_digest
    print("PF + POCS and unchanged input acquisition hashes passed.")

    marge = root / "MaRGE-SPDS"
    converted = marge / "converted"
    receipt = convert_marge(marge / "Synthetic_STIRLLR.mat", converted, "stir")
    assert receipt["complex_fft_relative_l2"] < 1e-6
    field, details, native = prepare_spds_setup(marge / "Synthetic_SPDS.mat", converted / "scan.h5",
                                                include_native=True)
    assert field.valid_mask.any() and native.valid_mask.any() and details["input"]["sha256"]
    print("MaRGE conversion and matched SPDS preparation passed.")

    native = root / "Native-MRD2/synthetic_sets.mrd"
    native_digest = workspace._file_digest(native)
    scans = [workspace.open_acquisition(native, dataset) for dataset in ("set:0", "set:1")]
    assert [scan.dataset for scan in scans] == ["set:0", "set:1"]
    assert all(scan.source.measured_mask.all() for scan in scans)
    native_recon = workspace.fft(scans[1], fresh, save_adjacent=True)
    assert native_recon.adjacent_path == native.with_name("reconstructed.h5")
    wrapped = workspace.open_acquisition(native_recon.adjacent_path)
    assert wrapped.dataset == "set:1" and wrapped.acquisition_origin["sha256"] == native_digest
    np.testing.assert_array_equal(wrapped.source.data, scans[1].source.data)
    adc_choice = next(choice for choice in image_choices(native) if choice.label.startswith("ADC map"))
    adc = open_image(native, adc_choice).image
    assert isinstance(adc, QuantitativeImage) and adc.units == "mm2/s"
    assert np.isnan(adc.data[0, 0, 0]) and np.isfinite(adc.data).sum() == adc.data.size - 1
    assert workspace._file_digest(native) == native_digest
    print("Native MRD2 set selection, stored ADC units, portable HDF5 and unchanged input passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="redeem-synthetic-") as temp:
        data = Path(temp) / "Synthetic"
        root = Path(__file__).resolve().parents[1]
        bundled = root / "Synthetic"
        if (bundled / "Full/scan.h5").is_file():
            shutil.copytree(bundled, data)
        else:
            sys.path.insert(0, str(root / "Desktop/tests"))
            from generate_synthetic import generate

            generate(data)
        check_folder(data)

