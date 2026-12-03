# REDEEM-CORE API guide

Import the API from `redeem` and its feature namespaces. See the [public reference](REFERENCE.md) for installed signatures and docstrings. The programmer supplies arrays or files, declares their acquisition and geometry, and chooses independent processing stages. Retain the original acquisition and its associated calibration and record all inputs and settings with outputs.

## Install the features you call

| Extra | Feature and dependencies |
| --- | --- |
| Base | NumPy only. Contracts, centered FFT, sampling, ROI and residual analysis, and same-grid B0 or small direct gradient correction. |
| `mrd` | MRD1 HDF5, MRD2 binary I/O and associated noise via mrd-python, ismrmrd and h5py. Pillow is a transitive format-library dependency. |
| `pocs` | Partial Fourier completion with SciPy. |
| `normalization` | RF-off readout profile fit via SciPy. |
| `b0` | Registered B0 correction across different field and image grids via SciPy. |
| `gradient` | FINUFFT type-2 synthesis for larger gradient workloads. |
| `bm4d` | Optional BM4D 4.2.5 and PyWavelets. Install for an eligible use only after reading [Tampere University’s terms](https://webpages.tuni.fi/foi/GCF-BM3D/legal_notice.html). |
| `test` | Pytest for the included headless tests. |

The setup and verification for this source build target Windows x64 with CPython 3.12. Native extras require upstream wheels for your interpreter and operating system. External BART and SNRAware tools use separately installed runtimes and their respective licenses.

## Data contracts

| Contract | Inputs and guarantees |
| --- | --- |
| `CartesianKSpace` | One finite complex array `(z, y, x)` for a single coil, encoding and volume. Explicit boolean `measured_mask` shape `(z, y)`. Unacquired readouts must contain zeros. Acquired all-zero readouts are valid. |
| `ImageVolume` | One finite volume `(z, y, x)`. Preserve complex data if phase matters. Real and magnitude are declared representations with real dtype. Magnitude must be nonnegative and has no recoverable phase. `units` defaults to `brightness`. |
| `ImageGeometry` | A finite real 4×4 affine maps homogeneous `(x, y, z, 1)` indices to world mm. Set `world_frame`, for example `LPS`. Unknown geometry should be `None`. |
| `NoiseMeasurements` | Finite complex RF-off readouts `(measurement, x)`, explicit source ID and preprocessing/matching provenance. |
| `ProcessingResult` | Reconstructed or original `non_denoised` image, optional `denoising_pair`, measured mask, provenance and named QC records where available. |
| `DenoisingPair` | Exact finite input and output on the same shape, grid, representation and units. |
| `QCRecord` | Describes an available, unavailable or undefined diagnostic according to its API. Inspect `status` and any `reason` alongside values. |

The constructors copy and protect arrays. Metadata mappings are shallow copies. Treat nested metadata as read-only. Array validation raises `TypeError` or `ValueError` for unsupported type, value, geometry, mask or combinations. Optional dependencies may raise an import error when you call their feature. I/O may fail for invalid files or access, and external executors can fail according to runtime availability and status. Handle the original exception and keep the input intact.

## Reconstruction and MRD

```python
from pathlib import Path
from redeem import read_mrd, reconstruct_fft, reconstruct_pocs

raw = read_mrd(Path("scan.h5"), dataset="dataset", support_policy="records")
fft = reconstruct_fft(raw)
image = fft.non_denoised
# Use only for an acquisition meeting the partition-axis PF contract.
pf = reconstruct_pocs(raw, max_iterations=20, tolerance=0.001)
```

The MRD1 HDF5 group is user-selected when ambiguous. For native MRD2 binary acquisitions with explicit imaging sets, inspect the available set numbers and pass the same selection when reading imaging and noise records.

```python
from pathlib import Path
from redeem import read_mrd, read_noise_mrd, reconstruct_fft
from redeem.io import mrd2_acquisition_sets

path = Path("scan.mrd")
available_sets = mrd2_acquisition_sets(path)
set_number = 1  # Choose a set number present in this acquisition.
if set_number not in available_sets:
    raise ValueError(f"Choose one of {available_sets}.")
selection = f"set:{set_number}"
raw = read_mrd(path, dataset=selection, support_policy="records")
noise = read_noise_mrd(path, dataset=selection)
result = reconstruct_fft(raw)
```

An unnamed single MRD2 volume uses the default selection. Multiple explicit sets require a `set:N` selection for each volume. When an MRD2 acquisition omits readout centers, the reader verifies the signed uniform Cartesian trajectory and records its step and offset. FFT and calibrated FFT use that lattice and preserve phase. POCS and BART currently require centered lattices with standard axis signs. Missing orientation vectors leave lab-frame geometry unspecified. To use the result for EM, supply appropriate geometry and calibration evidence.

`records` preserves every valid imaging record, including acquired zeros. `nonzero_lines` uses the explicit legacy convention and keeps the original acquisition mask in metadata. `auto` uses verified retrospective support where available and otherwise uses that legacy convention. The reader does no oversampling removal, coil combination, correction or calibration. Unsupported multi-coil or non-Cartesian data require a separate supported preparation.

`centered_transform` applies shift, unitary FFT or IFFT and shift with caller-selected axes. `reconstruct_fft` is zero-filled Cartesian IFFT. `complete_pocs` returns completed k-space and convergence diagnostics for supported one-sided contiguous PF in z with symmetric central phase support. `reconstruct_pocs` returns a structured reconstruction retaining the original measured support. `cartesian_mask` and `undersample` support retrospective experimentation. Retain the exact source mask, generated mask and seed. `write_undersampled_mrd` generates a separate artifact and its provenance where supported.

`BartRuntime` calls a separately installed BART command. `SshBartRuntime` needs an authorized external SSH host and compatible BART/GPU configuration. `reconstruct_pics` exposes supported regularizers. `reconstruct_cs` is the supported wavelet CS route. The runtime and acquisition must satisfy the function contracts. Declare the runtime explicitly and inspect the returned provenance. `ReconstructionStore` preserves exact compatible cache identities and acquired-support records. Configure a writable output store outside the input tree.

## Calibration and noise units

`read_noise_mrd` reads supported noise records; `read_noise_calibration` and `read_associated_noise_calibration` resolve supported separate calibration. Verify receive channel, dwell, readout length, gain and preprocessing match before using the data as matched RF-off measurements. Record exact source identity. See `NoiseMeasurements` and the individual reader contracts for association semantics.

- `calibrate_noise` fits the readout mean-power profile and estimates the per-component raw noise scale. `include_edge_rolloff=False` uses the fitted Lorentzian and floor without the applied edge taper.
- `reconstruct_snr_fft` and `reconstruct_snr_pocs` use the calibration and their method-specific propagation assumptions. Unit component scale does not guarantee independent voxel noise.
- `normalize_fft_image` applies the calibration to an existing plain, unnormalized FFT `ProcessingResult` on the same measured grid. It returns an SNR `ImageVolume` without another FFT.
- `redeem.normalization.fft_reference_noise` gives the zero-filled FFT reference component RMS from matched acquired noise. `redeem.normalization.normalize_fft_reference_profile` applies the calibrated FFT profile and scale to an existing native brightness image and returns **FFT-reference units**. The caller explicitly assumes those noise properties transfer. This does not establish nonlinear reconstruction noise propagation.
- `normalize_image` uses a defined `BackgroundROI` for exploratory image-space scaling. `background_statistics` and `background_histograms` report the ROI estimates. ROI estimates depend on valid noise-only background and are distinct from acquisition-based calibration.

## Denoising and QC

`denoise_bm4d` uses separate real/imaginary component scales in the image’s units and returns the complex pair. Supply defensible scale estimates, verify the upstream BM4D terms and preserve the original complex input. `residual_qc` computes supported diagnostics on an exact paired input and output. Use the specified masks and convention appropriate to the stage.

`denoise_snraware` and `denoise_snraware_ssh` require an explicitly configured compatible Tyger or SSH model runtime, matching normalization and authorized data use. Supply the intended resource and model identities. `snraware_request_identity` and `load_snraware_result` support the documented request/collection workflow. `redeem.resources` provides programmatic catalogues, validation, explicit access checks and runtime resolution. Model weights, credentials and compute deployments are supplied separately.

## B0 distortion

From `redeem.em`, build an `EMInput` with a complex, uncorrected native signal-amplitude image, `OffResonanceMap` and `CartesianEMEncoding`. Declare matching spatial/frequency references, registration evidence, and origin and timing. A prepared field map contains signed local offset in Hz relative to the declared acquisition carrier plus its valid map nodes. Supply centered full working-grid modes in cycles/m with signed uniformly increasing echo-relative times in seconds. `fourier_origin_world_mm` is the center defined by the declared affine and indices. A supplied acquisition mask distinguishes real acquisition support from the full reconstructed image. `validate_em_input` reports issues, and `register_b0_field` samples the field on the image grid without applying correction.

`correct_b0_distortion` returns `B0CorrectionResult` with complex128 corrected pixels, field in Hz, valid coverage, displacement in metres, geometry, units, QC and provenance. Unsupported field samples are masked NaN. Coverage describes the registered field support. It is not a scanner-geometry or reconstruction-quality claim. Inspect `b0_processing_identity()` for algorithm/runtime provenance. The synthetic example builds the complete declaration on a known, same-grid zero-offset field.

## Gradient distortion

From `redeem.em`, use `GradientEncoding` to describe native ZYX shape, signed uniformly spaced cycles/m values, the array-axis permutation into scanner XYZ, the affine in mm and scanner-to-encoded shift in mm. For an undersampled source, declare `fully_sampled=False` and `reconstructed_on_native_grid=True` when justified. `GradientProfile` stores a registered normalized encoded-coordinate field in mm, not the raw Tesla field. Include its validity, map affine, registration transform and source identity. `GradientChannel` selects scanner axis, scale and XYZ center in mm.

`correct_gradient_distortion` accepts a native complex array, encoding and channels, with optional prior stage validity. `map_gradient_coordinates` evaluates the coordinate mapping separately. Correction returns complex128 samples with explicit validity, mapped coordinates, Jacobian determinant and diagnostic masks. Keep invalid samples masked and preserve native geometry. The direct Fourier method is for small workloads. Larger workloads benefit from the gradient extra. B0-plus-gradient sequencing and prior-mask policy are caller decisions. Keep acquisition support, B0 coverage and gradient validity distinct.

## Provenance and diagnostics

Record the package version and source identity manifest, Python and numerical runtime versions, input hashes, selection, geometry, axes and units, parameter choices, calibration/mask identities and QC. Avoid deriving geometry from only array shape. Store generated artifacts separately from originals. The source package contains this guide, the [public reference](REFERENCE.md), the source hash manifest and the runnable synthetic exercise. The included MRD2 tests generate their own input streams. The reviewed reconstruction store can reject a compatible private legacy result if old and current requests receive the same timestamp-derived directory name. Current adjacent RE outputs use the current request fingerprint. A prior adjacent result may require recomputation and a new save when no usable private cache entry is available.

