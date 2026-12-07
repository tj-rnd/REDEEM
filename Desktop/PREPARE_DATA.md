# Prepare Data

See the [technical input requirements](INPUT_FORMATS.md) for scanner-independent requirements. The MAT workflows below describe currently supported exports.

REDEEM offers file preparation from **k-space** in RE and **EM setup** in EM. To prepare files separately, start **Open REDEEM Prepare Data.cmd** from the Desktop folder.

1. Click **k-space → Convert MaRGE MAT…** in RE, or use **Prepare k-space for RE** in the standalone app. Select **Choose acquisition MAT…** and open a supported 3D MaRGE Cartesian acquisition. The converter supports single-repeat STIRLLR, zero-filled RARE and RARE PyPulseq, and `RarePyPulseq_poisson` exports with an explicit sampling mask and matching saved ADC batches. The Poisson sequence name may include a numeric suffix.
2. Select **Convert to ISMRMRD** and choose a parent folder. The app creates a new folder named after the source file and saves `scan.h5` and `conversion.json`.
3. Conversion started from the **k-space** port opens `scan.h5` in RE. If you converted in the standalone app, use **k-space → Open ISMRMRD k-space…** to open the file.

The converter checks the measured mask, the Cartesian coordinate tables and the saved FoV phase shift. For the Poisson layout, it verifies the saved imaging average and signed FoV phase against the ADC batches. It writes the measured imaging lines in their saved sample order and preserves the native scanner coordinates, matrix, FoV, dwell and acquisition frequency.

Embedded noise is optional. If the imaging passes validation, conversion succeeds and the scan opens in RE even when the supplied noise is incompatible. Standalone Prepare Data shows the reason for omitting the noise. In RE, hover over **Acquisition opened without measured noise** to see it. The receipt also records it as `noise_omission_reason` in `conversion.json`. Choose a separate compatible noise calibration or use **Estimate from image background** in DE when a suitable background region is available.

The converter flags compatible measurements as noise in `scan.h5`. For averaged RARE PyPulseq, it matches the imaging crop and phase when available and divides noise amplitudes by the square root of the repeat count. For legacy exports with padded, flattened noise, it checks the saved noise, dummy and imaging readouts against each ADC batch and repeat. It then applies the unique imaging crop and its verified readout phase to the noise. Poisson noise also uses the imaging crop. Receive preprocessing for calibrated normalization and physical registration for correction require separate checks.

For partial-Fourier RARE imports, the measured partitions are identified from the stored acquisition readouts. Select **PF + POCS** in RE when its sampling requirements are met. For an irregular Poisson mask, use **FFT** for a zero-filled reconstruction or **BART PICS** with a configured BART binding. For B0 correction with an SPDS MAT export, use **Prepare SPDS setup** and the converted scan.

## Prepare a B0 setup from SPDS

1. From **EM setup → Prepare B0 setup…**, click **Prepare SPDS setup…** and select the SPDS MAT export. You can also use **Prepare SPDS setup…** in the standalone app.
2. Choose the same ISMRMRD scan you opened for RE. The tool uses the geometry and timing embedded by the MaRGE converter. A Poisson conversion must supply a verified FoV phase shift.
3. The tool checks the inputs and places the map on the scan grid before offering to save. Save **B0_setup.h5** beside the scan or choose another destination. A setup prepared from **EM setup** opens automatically. In the standalone app, use **Open saved EM setup…** in REDEEM to load the file.

The setup stores the signed B0 field on the scan grid for correction and on its original SPDS grid for the FoV plot. Each grid carries its valid support. It accepts SPDS exports with a voxel mask or a supported point table (`mapList`) that supplies the coordinates and valid field samples. For a supported center-referenced export, the tool checks the point table against the raw field and mask, verifies that `B0mapShifted` differs by one constant on the valid points, and keeps that supplied reference. The setup records this stored reference shift separately from the carrier adjustment. The same source map can be selected for another scan. Each output is tied to its selected ISMRMRD file and acquisition group. The setup records the map reference, the assumed common scanner frame, the available carrier values and a 0 Hz carrier adjustment. Map placement follows the supplied geometry. Shim and frequency alignment remain unverified.

For other scanners and exporters, use **Package a registered map** to combine a prepared B0 NPZ map with its acquisition-details JSON, or write the documented HDF5 setup directly. [Input requirements and setup format](EM_SETUP_FORMAT.md)

Click **NPZ / JSON format** in Prepare Data to read the file requirements.

[Getting started](INPUTS.md)

## Prepare a gradient setup

Click **EM setup → Prepare gradient setup…** or **EM setup → Prepare B0 + gradient setup…**. Import a COMSOL volume export or select previously saved scanner maps, choose the acquisition and enter the gains and offsets. You can also save reusable scanner profiles separately with **Import COMSOL text…** in the standalone app. [Gradient inputs and formats](GRADIENT_SETUP.md)
