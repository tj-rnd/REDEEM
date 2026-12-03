# Public Python API reference

Signatures and docstrings from the packaged source. Import from any documented namespace listed with the callable. See [the API guide](API.md) for units, installation extras and a runnable workflow.

The public constants `EM_CONVENTION`, `FOURIER_CONVENTION`, `B0_PROCESSING_IDENTITY` and `B0_LEGACY_DESKTOP_IDENTITIES` are available in `redeem.em`.

## `redeem.SshSnrawareRuntime`

Also available as `redeem.denoising.SshSnrawareRuntime`.

```python
SshSnrawareRuntime(*, host: str, launcher: str, source: str, source_commit: str, model: str, model_sha256: str, remote_root: str, model_name: str, gpu_device: int = 1, timeout_seconds: float = 1800, identity_file: str | None = None) -> None
```

Explicit SSH/model paths; no secrets, discovery, or implicit CPU fallback.

## `redeem.denoise_snraware_ssh`

Also available as `redeem.denoising.denoise_snraware_ssh`.

```python
denoise_snraware_ssh(image: redeem.contracts.ImageVolume, *, runtime: redeem.denoising.ssh_snraware.SshSnrawareRuntime, allow_unverified_input: bool = False, cancel=None, progress=None) -> redeem.contracts.ProcessingResult
```

Denoise a complex image, preserving its exact cast pair and supplied units.

Calibration outside the reference route requires allow_unverified_input=True;
the resulting warning is recorded, and no automatic rescaling is applied.

Uses direct running_inference to propagate public inference errors.
Transfer/check hashes and validate returned input, output and model identity.
Temporary local/remote files are isolated; credentials use SSH key/agent.

## `redeem.residual_qc`

Also available as `redeem.analysis.residual_qc`.

```python
residual_qc(pair: redeem.contracts.DenoisingPair, *, measured_mask=None) -> redeem.contracts.QCRecord
```

Full and optional measured-support QC on every z slice (no ROI).

R=input-output. Correlation averages absolute real/imag Pearson values;
undefined components stay None. Signed Moran's I uses magnitude R and
binary four-neighbor adjacency without wrap or row standardization.
Project the complex residual before magnitude for acquired-support metrics.

## `redeem.denoise_bm4d`

Also available as `redeem.denoising.denoise_bm4d`.

```python
denoise_bm4d(image: redeem.contracts.ImageVolume, *, sigma_real: float, sigma_imag: float, threads: int = 4, progress=None) -> redeem.contracts.ProcessingResult
```

Filter signed real/imag independently using bm4d 4.2.5 LC, both stages.

Explicit sigmas use input brightness/SNR units; zero skips that component.
Internal positive amplitude scaling is reversed. No resampling or clipping.

## `redeem.TygerRuntime`

Also available as `redeem.execution.TygerRuntime`.

```python
TygerRuntime(*, server_url: str, image: str, model_sha256: str, model_path: str = '/app/models/denoising/model_329m_2700.pts', runtime_python: str = '/app/.venv/bin/python', executable: str = 'tyger', node_pool: str | None = None, cpu: int = 4, timeout_seconds: int = 2700, poll_seconds: float = 10) -> None
```

Use the operator's existing CLI login; all runtime choices are explicit.

No login files, tokens or credentials belong in this object. Reusing a run
directory resumes only an identical payload, worker, service and settings.

## `redeem.denoise_snraware`

Also available as `redeem.denoising.denoise_snraware`.

```python
denoise_snraware(image: redeem.contracts.ImageVolume, *, runtime: redeem.execution.tyger.TygerRuntime, run_directory: pathlib.Path, allow_unverified_input: bool = False, cancel=None, progress=None) -> redeem.contracts.ProcessingResult
```

Denoise a complex image; unverified noise scaling requires explicit opt-in.

Strict reference calibration is the default. Explicit allow_unverified_input
accepts other calibrations/brightness units and records a model-scale warning.
Preserve the supplied complex image; cast its exact inference copy to complex64.
No additional profile correction, filtering or amplitude normalization occurs.
Reusing run_directory verifies/resumes the same payload and backend identity.

## `redeem.load_snraware_result`

Also available as `redeem.denoising.load_snraware_result`.

```python
load_snraware_result(image: redeem.contracts.ImageVolume, *, runtime: redeem.execution.tyger.TygerRuntime, run_directory: pathlib.Path, allow_unverified_input: bool = False) -> redeem.contracts.ProcessingResult
```

Load/revalidate an identical successful saved pair, entirely offline.

Verify service/config/worker/payload/output identities and exact numerical pair.
Never logs in, polls, submits, uploads, writes files or calls inference.

## `redeem.snraware_request_identity`

Also available as `redeem.denoising.snraware_request_identity`.

```python
snraware_request_identity(image: redeem.contracts.ImageVolume, runtime: redeem.execution.tyger.TygerRuntime, *, allow_unverified_input: bool = False) -> dict
```

Return GUI-independent numerical/model identity without network or writes.

## `redeem.NoiseCalibration`

Also available as `redeem.normalization.NoiseCalibration`.

```python
NoiseCalibration(raw_readouts: numpy.ndarray, readout_images: numpy.ndarray, mean_magnitude: numpy.ndarray, observed_power: numpy.ndarray, fitted_power: numpy.ndarray, relative_profile: numpy.ndarray, sigma: float, fit: collections.abc.Mapping, provenance: collections.abc.Mapping) -> None
```

Read-only calibration arrays in readout-image coordinates and raw units.

sigma is the component RMS after profile division, not a background-fitted
SD. The image component scale is sigma * sqrt(acquired fraction), under
the stated FFT/noise assumptions. For POCS it is only the historical
measured-support estimate; nonlinear propagation is not validated. It is
not a general CS propagation model.

## `redeem.calibrate_noise`

Also available as `redeem.normalization.calibrate_noise`.

```python
calibrate_noise(noise: redeem.contracts.NoiseMeasurements, *, excluded_bins: tuple[int, ...] = (), include_edge_rolloff: bool = True) -> redeem.normalization.core.NoiseCalibration
```

Fit the transferred broad power profile and calculate unfiltered scaling.

Requires dedicated RF-off evidence, an identified peripheral proxy or explicitly
supplied exploratory calibration with preprocessing confirmation.
Excluded bins affect only the fit. With include_edge_rolloff=False, use
the fitted Lorentzian and floor without the sigmoid taper when calculating the
correction and component scale. All measured samples remain in the scale
estimate. No EMI subtraction, demeaning, Gaussian weights or ROI scaling.

## `redeem.peripheral_noise`

Also available as `redeem.normalization.peripheral_noise`.

```python
peripheral_noise(kspace: redeem.contracts.CartesianKSpace, *, fraction: float = 0.1) -> redeem.contracts.NoiseMeasurements
```

Approximate noise with the outermost measured (z,y) readouts by radius.

Matches the historical brain selection: normalized encoding-index radius,
upper-quantile selection (including ties), alternating calibration/held-out
coordinates. Signal contamination is possible; held-out agreement cannot
prove its absence. Full x readouts are retained; absent lines are excluded.

## `redeem.reconstruct_snr_fft`

Also available as `redeem.normalization.reconstruct_snr_fft`.

```python
reconstruct_snr_fft(kspace: redeem.contracts.CartesianKSpace, calibration: redeem.normalization.core.NoiseCalibration) -> redeem.contracts.ProcessingResult
```

Correct profile then reconstruct full/zero-filled Cartesian data in SNR units.

Input arrays/geometry/mask are preserved. Output is complex128; inference
preparation may explicitly cast later. No Gaussian filtering is available.

## `redeem.reconstruct_snr_pocs`

Also available as `redeem.normalization.reconstruct_snr_pocs`.

```python
reconstruct_snr_pocs(kspace: redeem.contracts.CartesianKSpace, calibration: redeem.normalization.core.NoiseCalibration, *, max_iterations: int = 20, tolerance: float = 0.001) -> redeem.contracts.ProcessingResult
```

Reconstruct profile-corrected PF data using matched or explicit supplied calibration.

Correct the readout-image profile BEFORE POCS, restore absent readouts to
zero and retain the original measured mask. Divide by the historical
unfiltered sigma_readout * sqrt(measured fraction) estimate. Unlike plain
FFT, this scale does not validate nonlinear noise propagation, spatially
uniform component SD or Rayleigh magnitude statistics. No ROI determines
calibration. No Gaussian filter is applied. Input arrays remain unchanged.

## `redeem.snraware_noise`

Also available as `redeem.normalization.snraware_noise`.

```python
snraware_noise(kspace: redeem.contracts.CartesianKSpace, noise: redeem.contracts.NoiseMeasurements | None = None) -> redeem.contracts.NoiseMeasurements
```

Use supplied calibration; otherwise use the user-authorized peripheral proxy.

This is a preparation policy, not SNRAware inference. Invalid supplied noise
is not silently replaced; calibrate_noise will reject unsupported provenance.

## `redeem.read_noise_mrd`

```python
read_noise_mrd(path: pathlib.Path, *, indices: tuple[int, ...] | None = None, rf_off_evidence: str | None = None, dataset: str | None = None) -> redeem.contracts.NoiseMeasurements
```

Read single-channel noise records, validating timing against imaging.

indices are zero-based within the selected volume's noise records. RF-off evidence must
identify the acquisition/source verification; a flag alone is insufficient.
Missing receiver gain/preprocessing evidence remains the caller's concern.

## `redeem.read_noise_calibration`

```python
read_noise_calibration(path: pathlib.Path, imaging: redeem.contracts.CartesianKSpace, *, dataset: str | None = None, preprocessing_confirmation: str) -> redeem.contracts.NoiseMeasurements
```

Read an explicitly supplied noise-only MRD without asserting RF-off proof.

Samples must already have the imaging crop, phase/receiver processing and
averaging scale. This function never crops, scales or phase-corrects them.
The caller confirms preprocessing; encoded timing/channel/layout and known
conversion declarations are checked. Unknown hardware gain remains exploratory.

## `redeem.read_associated_noise_calibration`

```python
read_associated_noise_calibration(imaging: redeem.contracts.CartesianKSpace) -> redeem.contracts.NoiseMeasurements | None
```

Use a portable, content-bound noise association beside the input, if present.

An association identifies prepared input data, not RF-off/gain certification.
Explicitly selected calibration can override it. Malformed, changed or
mismatched associations fail rather than silently selecting other noise.

## `redeem.BackgroundROI`

Also available as `redeem.analysis.BackgroundROI`.

```python
BackgroundROI(slice_index: int, xyxy: tuple[int, int, int, int], origin: str = 'manual') -> None
```

Rectangle [x0,y0,x1,y1], exclusive upper bounds, zero-based slice.

Automatic regions are candidates, not certified signal-free background.

## `redeem.background_statistics`

Also available as `redeem.analysis.background_statistics`.

```python
background_statistics(image: redeem.contracts.ImageVolume, roi: redeem.analysis.background.BackgroundROI, *, pool_volume: bool = False) -> redeem.contracts.QCRecord
```

Compute moments from the exact ROI voxels; sample SD uses ddof=1.

pool_volume uses the same rectangle across all slices. No mean subtraction
or rescaling of scientific data is performed. Reference Rayleigh values
apply only to signal-free magnitude of circular complex unit-component noise.

## `redeem.select_background_roi`

Also available as `redeem.analysis.select_background_roi`.

```python
select_background_roi(image: redeem.contracts.ImageVolume, slice_index: int) -> redeem.analysis.background.BackgroundROI
```

Propose the lowest-median border patch, independently of reference moments.

Tests a fixed grid of eight perimeter patches, size about 1/8 per dimension
(at least 8 pixels). No target mean/SD, noise scale, smoothing or image change
enters selection. Low-signal selection may bias noise statistics; inspection
is required and candidates can contain anatomy, aliases or other artifacts.

## `redeem.normalize_image`

Also available as `redeem.normalization.normalize_image`.

```python
normalize_image(image: redeem.contracts.ImageVolume, roi: redeem.analysis.background.BackgroundROI, *, pool_volume: bool = False) -> redeem.contracts.ImageVolume
```

Divide by pooled real/imag background component SD; preserve image means.

This is an ROI-derived scalar, not validated propagation through a nonlinear
reconstruction or a spatial noise map. The calibration ROI is not an
independent check. No profile correction, Gaussian filter or demeaning.

## `redeem.normalize_fft_image`

Also available as `redeem.normalization.normalize_fft_image`.

```python
normalize_fft_image(kspace: redeem.contracts.CartesianKSpace, original: redeem.contracts.ProcessingResult, calibration: redeem.normalization.core.NoiseCalibration) -> redeem.contracts.ImageVolume
```

Calibrate an existing plain FFT image, without running another transform.

Readout profile division commutes with the y/z inverse transforms, so
IFFT(k)/q equals IFFT of readout-profile-corrected k-space. POCS/CS images
are rejected; their nonlinear propagation is not established by this identity.

## `redeem.background_histograms`

Also available as `redeem.analysis.background_histograms`.

```python
background_histograms(image: redeem.contracts.ImageVolume, roi: redeem.analysis.background.BackgroundROI, *, pool_volume: bool = False, bins: int = 64, include_unit_noise_reference: bool = False) -> redeem.contracts.QCRecord
```

Numeric ROI histograms for scripts/export/any GUI; no plotting dependency.

Counts, bin edges, moments and optional unit-noise expected bin counts use
exactly the same selected voxels. Expected counts use the reference PDF at
bin centres. For complex images in reference-scaled units, set
include_unit_noise_reference=True to request the same ideal comparison
as for SNR units. The curves are a diagnostic overlay.

## `redeem.CartesianKSpace`

```python
CartesianKSpace(*, data: 'NDArray', measured_mask: 'NDArray', geometry: 'ImageGeometry | None' = None, metadata: 'Mapping[str, object]' = <factory>) -> None
```

Single-coil, single-encoding, single-volume Cartesian k-space.

Data have shape ``(z, y, x)``; measured support is an explicit boolean
``(z, y)`` mask. An acquired line can contain only zero values. Unacquired
lines must contain zeros, never unknown values disguised as acquisitions.

## `redeem.DenoisingPair`

```python
DenoisingPair(*, input_image: 'ImageVolume', output_image: 'ImageVolume') -> None
```

Exact prepared input and output, in matching units on the same grid.

ImageVolume snapshots protect the saved input from accidental mutation.
This contract cannot verify a remote worker's returned-input identity;
the standalone SNRAware adapter performs that check before constructing it.

## `redeem.ImageGeometry`

```python
ImageGeometry(*, affine_xyz_to_world_mm: 'NDArray', world_frame: 'str') -> None
```

Regular volume geometry, with distances in millimeters.

``affine_xyz_to_world_mm`` maps voxel indices ``[x, y, z, 1]`` to world
coordinates, although image arrays are stored in ``(z, y, x)`` order.
``world_frame`` must identify the convention, e.g. ``LPS`` or ``RAS``.
Use ``None`` geometry when unknown; never insert an identity as a guess.
Irregular slice geometry needs a future, explicit representation.

## `redeem.ImageVolume`

```python
ImageVolume(*, data: 'NDArray', units: 'str' = 'brightness', representation: "Literal['complex', 'real', 'magnitude'] | None" = None, geometry: 'ImageGeometry | None' = None, metadata: 'Mapping[str, object]' = <factory>) -> None
```

One finite image in ``(z, y, x)``, retaining its brightness scale.

Representation defaults to ``complex`` or ``real`` according to dtype.
Declare ``magnitude`` explicitly to preserve that origin. Magnitude input
is real and nonnegative; it has no recovered imaginary signal or phase.
The contract preserves dtype and does not convert inputs to SNR units.

## `redeem.InputData`

```python
InputData(*, acquisition: 'CartesianKSpace | Path | None' = None, image: 'ImageVolume | None' = None, noise: 'NoiseMeasurements | None' = None) -> None
```

Sources available to a workflow, without loading files.

Acquisition is either validated Cartesian arrays or an MRD path for a
future reader. File format is not inferred from its extension here.

## `redeem.MethodSettings`

```python
MethodSettings(*, method: 'str', parameters: 'Mapping[str, object]' = <factory>) -> None
```

Named method and its own parameter bundle, not a capability claim.

Method-specific names and parameters are checked by the future method
implementation. Constructing a request does not run or install a method.

## `redeem.NoiseMeasurements`

```python
NoiseMeasurements(*, readouts: 'NDArray', source_id: 'str', metadata: 'Mapping[str, object]' = <factory>) -> None
```

Raw complex readouts ``(measurement, x)`` with source identity.

Presence of this bundle does not establish matched RF-off provenance;
calibration must check the acquisition metadata and explicit selection.

## `redeem.ProcessingRequest`

```python
ProcessingRequest(*, source: 'InputData', image_source: "Literal['provided', 'reconstructed'] | None" = None, reconstruct: 'bool | None' = None, reconstruction: 'MethodSettings' = <factory>, denoising: 'MethodSettings | None' = None, normalization: 'MethodSettings | None' = None) -> None
```

Initial source selection and method contracts; no processing occurs.

``reconstruct=None`` resolves from the selected source. Acquisition-only
requests reconstruct by default; image-only requests use that image.
Both sources require an explicit ``image_source``. This initial request
describes one image path, not two independently processed branches.

Denoising/normalization are disabled when their settings are ``None``.
QC, execution, and export bundles will acquire typed contracts when those
blocks are implemented; they are not generic unvalidated dictionaries here.

## `redeem.ProcessingResult`

```python
ProcessingResult(*, non_denoised: 'ImageVolume', denoising_pair: 'DenoisingPair | None' = None, qc: 'Mapping[str, QCRecord]' = <factory>, provenance: 'Mapping[str, object]' = <factory>, measured_mask: 'NDArray | None' = None) -> None
```

Completed image products, with an optional inference pair and QC.

Non-denoised brightness units may differ from the normalized inference
pair, but their spatial grid must match. No QC is computed by construction.
Execution/failure and export records will be specified with those blocks.

## `redeem.QCRecord`

```python
QCRecord(*, status: "Literal['available', 'unavailable', 'undefined']", values: 'Mapping[str, object]' = <factory>, reason: 'str | None' = None) -> None
```

Availability of a QC product; detailed metric schemas come later.

## `redeem.centered_transform`

Also available as `redeem.reconstruction.centered_transform`.

```python
centered_transform(array: 'ArrayLike', axes: 'tuple[int, ...] | None' = None, *, inverse: 'bool' = False) -> 'NDArray[np.complex128]'
```

Transform selected axes with their zero-frequency bins at the center.

Forward: ``fftshift(fftn(ifftshift(a), norm='ortho'))``; inverse uses
``ifftn`` with the same shifts and scaling. This is the November reference
convention. ``axes=None`` means all axes; negative axes are supported.

Calculation and output use complex128, retaining complex64 input precision
without an implicit downcast. This adds no SNR normalization, filtering,
amplitude correction, or spatial reorientation. The input is never modified.

## `redeem.reconstruct_fft`

Also available as `redeem.reconstruction.reconstruct_fft`.

```python
reconstruct_fft(kspace: 'CartesianKSpace', *, output_units: 'str' = 'brightness') -> 'ProcessingResult'
```

Reconstruct Cartesian ``(z, y, x)`` data using zero-filled unitary FFT.

The input contract already requires unacquired readouts to be zero. They
remain zero; no completion, density compensation, or recovery of missing
information is performed. The original measured mask is retained in the
result, including acquired zeros. Geometry and source metadata are retained.
Verified native MRD2 signed lattices use their measured transform sign and
constant Fourier origin without resampling the acquired array.

``output_units`` labels the unitary image amplitudes; it does not rescale
them. A saved image using NumPy's default inverse scaling differs by
``sqrt(z*y*x)``. That comparison conversion is deliberately not applied here.

## `redeem.complete_pocs`

Also available as `redeem.reconstruction.complete_pocs`.

```python
complete_pocs(kspace: redeem.contracts.CartesianKSpace, *, max_iterations: int = 20, tolerance: float = 0.001) -> tuple[numpy.ndarray, dict]
```

Return completed k-space and diagnostics, preserving measured samples.

Implements the transferred ``local-pocs-acquired-mask-v1`` method: fixed
phase from Hann-tapered symmetric acquired overlap, magnitude projection,
exact measured-data restoration, and zero outside measured | reflected
support. Requires partial Fourier along z, with a symmetric central band.
Selecting this method declares PF intent; support alone cannot prove it.

complex64 follows the reference precision; complex128 stays complex128.
No profile correction, Gaussian filtering, or normalization is performed.
The returned filled array is NOT a new measured acquisition. Retain the
original measured_mask when using it downstream. Requires the [pocs] extra.

## `redeem.reconstruct_pocs`

Also available as `redeem.reconstruction.reconstruct_pocs`.

```python
reconstruct_pocs(kspace: redeem.contracts.CartesianKSpace, *, output_units: str = 'brightness', max_iterations: int = 20, tolerance: float = 0.001) -> redeem.contracts.ProcessingResult
```

Complete z partial Fourier, then return a centered unitary complex image.

Result measured_mask is the original support, including its recorded or
inferred provenance; estimated samples never become measured samples.
Output image is complex128, as in reconstruct_fft. Unit labels do not scale.

## `redeem.BartRuntime`

Also available as `redeem.reconstruction.BartRuntime`.

```python
BartRuntime(*, executable: str = <factory>, wsl_distribution: str | None = <factory>, temporary_root: pathlib.Path = <factory>, timeout_seconds: float = 600, threads: int = 2) -> None
```

External command configuration; no install or process on construction.

Windows defaults to Ubuntu/WSL, other systems to native bart. Override via
fields or REDEEM_BART_EXECUTABLE / REDEEM_BART_WSL_DISTRIBUTION / REDEEM_LOCAL_ROOT.
All working files are temporary, outside the source and OneDrive trees.

## `redeem.reconstruct_cs`

Also available as `redeem.reconstruction.reconstruct_cs`.

```python
reconstruct_cs(kspace: redeem.contracts.CartesianKSpace, *, regularization: float = 0.01, max_iterations: int = 100, output_units: str = 'brightness', runtime: redeem.reconstruction.bart.BartRuntime | None = None) -> redeem.contracts.ProcessingResult
```

Compatible wavelet-PICS entry point; unchanged dau2/FISTA defaults.

## `redeem.reconstruct_pics`

Also available as `redeem.reconstruction.reconstruct_pics`.

```python
reconstruct_pics(kspace: redeem.contracts.CartesianKSpace, *, prior: str = 'wavelet', regularization: float = 0.01, max_iterations: int = 100, output_units: str = 'brightness', runtime: redeem.reconstruction.bart.BartRuntime | None = None) -> redeem.contracts.ProcessingResult
```

Single-coil 3D BART PICS with wavelet, TV or TGV and unity sensitivities.

wavelet uses unchanged dau2/FISTA defaults; TV/TGV use ADMM, four inner CG
iterations, rho 0.1 and dynamic adjustment. All use flags 7, joint flags 0.
Lambda 0.01 is a starting value, not a validated universal TV/TGV penalty.

Input is measured complex (z,y,x), never POCS-completed data. Explicit mask
is passed even for acquired zeros. Working files/solver use complex64;
output is complex128 in the original unitary brightness scale. Lambda is
relative to the zero-filled image RMS, NOT calibrated noise or SNR units.
BART's additional automatic scaling and random cycle spinning are disabled.
Data fidelity is penalized, not an exact acquired-coefficient constraint.

## `redeem.SshBartRuntime`

Also available as `redeem.reconstruction.SshBartRuntime`.

```python
SshBartRuntime(*, executable: str = <factory>, wsl_distribution: str | None = None, temporary_root: pathlib.Path = <factory>, timeout_seconds: float = 600, threads: int = 2, host: str, identity_file: pathlib.Path | None = None, remote_root: str = '/tmp/redeem', gpu_device: int | None = 0) -> None
```

Run PICS remotely using existing SSH-key/agent authentication.

Local staging stays outside OneDrive. Per-run remote directories contain
only derived CFL files; compressed transfer validates SHA-256 both ways.
gpu_device selects one CUDA-visible GPU; None selects remote CPU for checks.
No password/private-key contents are read or stored by REDEEM. No CPU fallback.

## `redeem.maraca_runtime`

Also available as `redeem.reconstruction.maraca_runtime`.

```python
maraca_runtime(config_path: pathlib.Path | None = None) -> redeem.reconstruction.ssh_bart.SshBartRuntime
```

Read machine-local JSON configuration; credentials stay in SSH/agent.

Default: REDEEM_MARACA_CONFIG, or REDEEM_LOCAL_ROOT/maraca.json, or Windows
LOCALAPPDATA/REDEEM/maraca.json (Linux ~/.config/redeem/maraca.json).
Missing/invalid configuration is an error, never a local CPU fallback.

## `redeem.maraca_config_path`

Also available as `redeem.reconstruction.maraca_config_path`.

```python
maraca_config_path() -> pathlib.Path
```

Return the machine-local configuration path without opening a connection.

## `redeem.ReconstructionStore`

Also available as `redeem.reconstruction.ReconstructionStore`.

```python
ReconstructionStore(root: pathlib.Path | None = None, *, max_memory_bytes: int = 536870912)
```

Reuse completed reconstruction-only results without invoking a solver.

Keys cover immutable input values/mask/dtype/shape/geometry/support origin,
explicit method parameters, execution identity and numerical source/library
identity. The caller must describe every compute setting accurately.
File path, slice and display mode are not numerical inputs. Runtime identity
is configured, not probed on hits; saved provenance describes the original run.

root=None enables memory-only use. A root saves complex NPY image/mask and
JSON provenance atomically, without pickling native MRD metadata. Reloads
attach fresh input metadata and preserve saved output geometry/units. Failed
calculations are never cached. Memory is bounded; disk results are retained.

## `redeem.read_mrd`

Also available as `redeem.io.read_mrd`.

```python
read_mrd(path: pathlib.Path, *, support_policy: str = 'records', dataset: str | None = None) -> redeem.contracts.CartesianKSpace
```

Read MRD1 HDF5 or MRD2 centered single-coil Cartesian data.

dataset selects an MRD1 group or an explicit MRD2 imaging set as
set:N. Multiple MRD2 sets require a separate selection for each volume.
For omitted MRD2 readout centers, validate the full reported trajectory
and preserve its signed lattice and origin for FFT reconstruction.

Uses the optional MRD 2.2.1 SDK. No cropping, oversampling removal, readout
reversal, coil combination, calibration, or phase correction is performed.
``records`` trusts acquisition records. ``nonzero_lines`` is an explicit
legacy-export heuristic: exclude exactly-zero readouts and label the mask
inferred, retaining the original record mask. Near-zero values are retained.
``auto`` uses records for a validated REDEEM retrospective subset marker,
otherwise the legacy nonzero-line policy. CORE still defaults to records.
Missing readouts remain zero. The records policy preserves acquired zeros;
the inference policy excludes them under its explicitly recorded assumption.
The native header and first imaging header are retained in metadata. No
affine is guessed from absent orientation vectors. Explicit trajectory
arrays do not override the header's Cartesian encoding and remain available
in the identified original source. Source bytes are never modified.

## `redeem.cartesian_mask`

```python
cartesian_mask(shape_zy: tuple[int, int], *, pattern: str = 'poisson', acceleration_zy: tuple[float, float] = (2, 2), calibration: int | tuple[int, int] = 8, seed: int = 0, variable_density: bool = True, runtime: redeem.reconstruction.bart.BartRuntime | None = None) -> tuple[numpy.ndarray, dict]
```

Generate a boolean (z,y) mask and reproducible settings/provenance.

Patterns: BART 2D Poisson-disc, fixed-count random, or centered regular grid.
Acceleration is requested separately for z/y; report actual acceleration,
including the fully sampled centre, rather than claiming the target.
calibration is a square width or explicit (z,y) widths. Existing integer
Poisson settings retain their BART-native behavior. Rectangles use BART's
contained minimum-width square, then retain the entire requested rectangle.
This changes phase-encode support only; all x samples of a line are kept.
Poisson distance is on the index grid, not calibrated physical k-space.

## `redeem.undersample`

```python
undersample(kspace: redeem.contracts.CartesianKSpace, mask_zy: numpy.ndarray, *, settings: dict | None = None) -> redeem.contracts.CartesianKSpace
```

Return a new zero-filled acquisition with explicitly retained readouts.

Never alter the source or add absent samples. A retained acquired zero stays
measured. Settings describe the generated mask; the actual mask is checked
and hashed independently so caller metadata cannot redefine its support.

## `redeem.write_undersampled_mrd`

Also available as `redeem.io.write_undersampled_mrd`.

```python
write_undersampled_mrd(source_path: pathlib.Path, output_path: pathlib.Path, mask_zy: numpy.ndarray, *, settings: dict | None = None, expected_source_sha256: str | None = None) -> dict
```

Write selected original records to a new MRD, with derived provenance.

First scope: fully sampled single-coil Cartesian acquisition-only streams
accepted by read_mrd. Preserve noise-labeled records without claiming RF-off
validity. Excluded imaging records are omitted, not zero placeholders. Native
geometry/encoding/record content and boundary flags are inherited; this is
an indexed retrospective fixture, not a new scanner protocol. Existing
outputs are rejected, and failed new files are removed.
expected_source_sha256 can bind a mask preview to the source bytes before
any output is created, preventing a changed input from being saved silently.

## `redeem.em.OffResonanceMap`

```python
OffResonanceMap(*, values: 'NDArray', valid_mask: 'NDArray', geometry: 'ImageGeometry', units: 'str', reference_frame_id: 'str', frequency_reference_id: 'str', source_id: 'str') -> None
```

Prepared signed offset field and explicit validity, with its own geometry.

Canonical units are Hz: local frequency minus the acquisition carrier under
the declared forward-model convention. Unsupported nodes may contain NaN;
valid nodes must be finite. An acquired zero-Hz value remains valid.

## `redeem.em.CartesianEMEncoding`

```python
CartesianEMEncoding(*, k_axes_cycles_per_m: 'tuple[NDArray, NDArray, NDArray]', effective_readout_times_s: 'NDArray', readout_direction_world: 'NDArray', fourier_origin_world_mm: 'NDArray', reference_frame_id: 'str', frequency_reference_id: 'str', source_id: 'str', convention: 'str' = 'redeem.em.cartesian_spin_echo.v1', fourier_convention: 'str' = 'centered_unitary_fft_v1', time_reference: 'str' = 'spin_echo_center') -> None
```

Full working-grid k axes (z,y,x) and effective times for the last axis.

k axes are cycles/m along the corresponding image-affine unit directions.
The first model has common, increasing, uniformly sampled signed times in
seconds, zero at the central readout sample (spin-echo centre). Positions
in the spatial exponential are relative to fourier_origin_world_mm.
Axes describe the full working grid, not a claim of measured support.

## `redeem.em.EMInput`

```python
EMInput(*, image: 'ImageVolume', field_map: 'OffResonanceMap', encoding: 'CartesianEMEncoding', image_source_id: 'str', image_reference_frame_id: 'str', image_frequency_reference_id: 'str', registration_evidence: 'str', intensity_domain: 'str', correction_state: 'str', measured_mask_zy: 'NDArray | None' = None, support_source: 'str' = 'not_provided', provenance: 'Mapping[str, object]' = <factory>) -> None
```

Image, prepared map and encoding, with explicit source associations.

The first validator accepts uncorrected complex images in declared signal
amplitude units. SNR/spatially normalized amplitudes need a later explicit
signal-domain policy. Provenance is shallow-copied; nested objects must be
treated as read-only, matching the existing CORE metadata contract.

## `redeem.em.EMValidationIssue`

```python
EMValidationIssue(code: 'str', field: 'str', message: 'str') -> None
```

EMValidationIssue(code: 'str', field: 'str', message: 'str')

## `redeem.em.EMValidationReport`

```python
EMValidationReport(errors: 'tuple[EMValidationIssue, ...]', warnings: 'tuple[EMValidationIssue, ...]', summary: 'Mapping[str, object]') -> None
```

Contract validity, not proof of registration or successful correction.

## `redeem.em.validate_em_input`

```python
validate_em_input(bundle: 'EMInput') -> 'EMValidationReport'
```

Check units, associations, regular geometry, full-grid k and echo timing.

No interpolation, extrapolation, FFT, signal correction or file I/O occurs.
Units/conventions are never guessed or silently converted. Reversed legacy
trajectories and offsets must first be converted by a documented importer.

## `redeem.em.GradientEncoding`

```python
GradientEncoding(*, shape_zyx: tuple[int, int, int], modes_cycles_per_m: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray], scanner_axis_for_native: tuple[int, int, int], image_to_scanner_mm: numpy.ndarray, scanner_to_encoded_shift_mm: numpy.ndarray, fully_sampled: bool, reconstructed_on_native_grid: bool = False) -> None
```

Native array order, actual signed uniform modes and scanner geometry.

affine maps index xyz=(readout,phase,partition) into scanner XYZ in mm.
Its signed spacings and encoded shift must match the centered native mode
lattice; initial scope excludes oblique/scanner-nonseparable encodings.
fully_sampled declares acquisition support. If False, the caller must
declare reconstructed_on_native_grid for a complete complex image in
the declared native Fourier basis. Neither flag is inferred from zeros.

## `redeem.em.GradientProfile`

```python
GradientProfile(*, encoded_coordinate_mm: numpy.ndarray, valid_mask: numpy.ndarray, grid_affine_mm: numpy.ndarray, scanner_to_map_mm: numpy.ndarray, source_id: str = 'caller_supplied', provenance: collections.abc.Mapping = <factory>) -> None
```

Normalized center-relative scalar coordinate f, in mm on a map ZYX grid.

scanner_to_map_mm is applied to scanner (r-center), NOT to absolute r.
Normalizing raw longitudinal fields by signed slope/intercept is caller work.
All eight nodes of the selected trilinear cell must be valid for value and
analytic derivative support. No extrapolation or invalid-to-zero substitution.

## `redeem.em.GradientChannel`

```python
GradientChannel(*, scanner_axis: int, profile: redeem.em.gradient.GradientProfile, scale: float = 1.0, center_mm: numpy.ndarray = <factory>) -> None
```

GradientChannel(*, scanner_axis: int, profile: redeem.em.gradient.GradientProfile, scale: float = 1.0, center_mm: numpy.ndarray = <factory>)

## `redeem.em.GradientCorrectionResult`

```python
GradientCorrectionResult(*, corrected: numpy.ndarray, valid_mask: numpy.ndarray, determinant: numpy.ndarray, prior_invalid_mask: numpy.ndarray, map_missing_mask: numpy.ndarray, nonpositive_jacobian_mask: numpy.ndarray, outside_fov_mask: numpy.ndarray, jacobian_floor_mask: numpy.ndarray, encoded_coordinates_mm: numpy.ndarray, provenance: collections.abc.Mapping) -> None
```

Scientific masked complex result; invalid values are NaN, never fallback.

Rejection masks can overlap; jacobian_floor_mask marks accepted stabilized
samples (not failures). Positive determinant is local, not global invertibility.

## `redeem.em.correct_gradient_distortion`

```python
correct_gradient_distortion(image: numpy.ndarray, encoding: redeem.em.gradient.GradientEncoding, channels: collections.abc.Iterable[redeem.em.gradient.GradientChannel], *, input_valid: numpy.ndarray | None = None, jacobian_floor: float = 0.2, progress: collections.abc.Callable[[str], None] | None = None, fourier_backend: str = 'auto', fourier_eps: float = 1e-12) -> redeem.em.gradient.GradientCorrectionResult
```

Pull back full native complex image by coupled gradient coordinates.

q_i=c_i+a_i*f_i(T_i(r-c_i)); disabled rows are identity. Evaluate the
finite native-mode Fourier series at q+shift, then multiply by max(det,floor)
for det>0. No intensity/phase fallback is filled at invalid samples.
Optional prior-stage validity is propagated through exact cardinal support;
invalid input values may be NaN but are never treated as known measurements.
progress, when supplied, is called with human-readable phase strings.

## `redeem.em.map_gradient_coordinates`

```python
map_gradient_coordinates(points_xyz_mm, channels)
```

Return encoded XYZ (mm), determinant and support for physical XYZ points.

Input points have shape (N, 3). The output coordinates include channel
gain and placement. Acquisition shifts and FoV tests are left to callers.
A supported point can have a nonpositive determinant.

## `redeem.em.B0CorrectionResult`

```python
B0CorrectionResult(*, corrected: numpy.ndarray, field_hz: numpy.ndarray, valid_mask: numpy.ndarray, displacement_m: numpy.ndarray, geometry: redeem.contracts.ImageGeometry, units: str, qc: collections.abc.Mapping, provenance: collections.abc.Mapping) -> None
```

Masked complex B0 result, preserving native geometry and amplitude units.

valid_mask describes registered field coverage, not acquired support, output
FoV membership or proven geometry. No Jacobian intensity compensation occurs.

## `redeem.em.correct_b0_distortion`

```python
correct_b0_distortion(bundle: redeem.em.contracts.EMInput, *, batch_lines: int = 16, progress: collections.abc.Callable[[str], None] | None = None) -> redeem.em.b0.B0CorrectionResult
```

Run the released separable Cartesian B0 CP calculation without Desktop.

Canonical EMInput validation remains mandatory. Preserve signed echo-relative
times/Hz, full working grid, complex phase/scale and original measured mask.
Missing field samples have zero displacement only during computation; the
scientific output is NaN there. Combined zero-offset extension is an explicit
caller policy, not silently returned as supported B0 correction.

## `redeem.em.register_b0_field`

```python
register_b0_field(bundle: redeem.em.contracts.EMInput) -> tuple[numpy.ndarray, numpy.ndarray]
```

Validate and sample the supplied map on the native image grid.

Return read-only Hz values (NaN at uncovered samples) and explicit coverage.
No extrapolation or invalid-to-zero scientific field is returned. Zero-Hz
measured nodes remain valid. Registration declarations are not physical proof.

## `redeem.em.b0_processing_identity`

```python
b0_processing_identity() -> dict
```

Current software/runtime identity, separate from semantic compatibility.

Legacy identities are eligibility evidence only; callers still verify every
source/setup/request/payload before adopting a pre-migration result.

## `redeem.normalization.fft_reference_noise`

```python
fft_reference_noise(kspace: redeem.contracts.CartesianKSpace, noise: redeem.contracts.NoiseMeasurements) -> float
```

Return the raw per-component RMS for a zero-filled unitary Cartesian IFFT.

The inputs are a native acquisition and matched noise readouts. Pool the
energy of the real and imaginary components and scale it by the measured
fraction, assuming independent encoded readouts and circular zero-mean
noise. The reference uses the uncorrected readout profile and original
brightness units. It does not estimate residual noise after reconstruction.

## `redeem.normalization.normalize_fft_reference_profile`

```python
normalize_fft_reference_profile(kspace: redeem.contracts.CartesianKSpace, image: redeem.contracts.ImageVolume, calibration: redeem.normalization.core.NoiseCalibration) -> redeem.contracts.ImageVolume
```

Apply an assumed FFT noise profile to an existing native complex image.

The caller assumes the measured readout profile applies along the native
x axis of the supplied brightness image. Each voxel is divided by that
profile and by the profile-adjusted component RMS times sqrt(measured
fraction). There is no reconstruction or axis permutation. The output
uses FFT-reference units. Nonlinear noise propagation is unvalidated.

## `redeem.resources.ProfileValidationError`

```python
ProfileValidationError(code: str, field: str)
```

Safe diagnostic with a stable code and field, never the rejected value.

## `redeem.resources.ProfileConflictError`

```python
ProfileConflictError()
```

A selected source changed or a cooperating writer owns its lock file.

## `redeem.resources.ProfileSnapshot`

```python
ProfileSnapshot(*, records: tuple[dict, ...], catalogue: tuple[dict, ...], token: str) -> None
```

Detached records and an opaque token identifying all selected source bytes.

records are the primary file; catalogue includes external shared definitions.
Editing these copied dictionaries never edits persisted data. Pass token to
save; do not use a mutable snapshot as proof of validated readiness.

## `redeem.resources.ProfileStore`

```python
ProfileStore(path: pathlib.Path | None = None, *, scope: str = 'local', external_paths: collections.abc.Iterable[pathlib.Path] = (), forbidden_roots: collections.abc.Iterable[pathlib.Path] = ())
```

One writable profile file plus optional read-only shared catalogues.

scope='local' accepts resources/bindings/auth and enforces an external local
path. scope='shared' accepts resource definitions only. external_paths must
already exist and contain resource-only v1 documents. Construction checks
path policy without reading profile contents or writing files. All selected
source identities participate in the token.
JSON is bounded to 1 MiB per file; no credentials or reports are accepted.

## `redeem.resources.default_profile_path`

```python
default_profile_path() -> pathlib.Path
```

Machine-local profiles path; no directory/file creation on inspection.

## `redeem.resources.validate_profile`

```python
validate_profile(record: dict, *, forbidden_roots: collections.abc.Iterable[pathlib.Path] = ()) -> dict
```

Return a validated independent copy of a v1 resource, binding or auth.

Checks structure and offline semantics only. Local paths must be absolute,
outside REDEEM/OneDrive and additional forbidden_roots. Does not inspect key
contents, import adapters, construct runtimes, connect or establish readiness.
Validation-report records are outside this profile-storage increment.

## `redeem.resources.validate_profiles`

```python
validate_profiles(records: collections.abc.Iterable[dict], *, forbidden_roots: collections.abc.Iterable[pathlib.Path] = ()) -> tuple[dict, ...]
```

Copy and validate a complete selected catalogue, including local bindings.

Duplicate (record_type, id), dangling references, backend/auth mismatch and
Tyger service mismatch are errors even for disabled entries. Resources and
authentication profiles may exist before any binding is configured.

## `redeem.resources.ConfiguredResource`

```python
ConfiguredResource(resource: dict, binding: dict, auth: dict, operation: str) -> None
```

Detached saved resource/binding/auth selection, not live-access evidence.

## `redeem.resources.configured_resources`

```python
configured_resources(records, operation)
```

Only enabled resources, bindings and auth declaring the operation.

Structure/compatibility is checked offline. Missing binding never resolves;
unsaved editor drafts and standalone maraca/tyger JSON settings are not read.

## `redeem.resources.configured_store`

```python
configured_store()
```

Same default local file as the Resource Manager; optional shared catalogues.

## `redeem.resources.AccessCheck`

```python
AccessCheck(id: str, status: str, reason: str) -> None
```

AccessCheck(id: str, status: str, reason: str)

## `redeem.resources.AccessReport`

```python
AccessReport(schema_version: int, report_id: str, resource_id: str, binding_id: str, auth_id: str, operation: str, revisions: tuple[int, int, int], configuration_sha256: str, context_sha256: str, probe_sha256: str, started_at: str, completed_at: str, expires_at: str, checks: tuple[redeem.resources.access.AccessCheck, ...], level: str = 'capability', connection_sha256: str = '') -> None
```

Safe evidence only: no commands, paths, raw output, hosts or credentials.

## `redeem.resources.AccessReportStore`

```python
AccessReportStore(path=None, *, forbidden_roots=())
```

Separate append-only local evidence; creating/reading store runs no probes.

Reports are diagnostic records, not a trusted security or readiness authority.
Concurrent completions use unique names; latest completion wins on inspection.

## `redeem.resources.check_access`

```python
check_access(choice: redeem.resources.resolution.ConfiguredResource, *, cancel=None, timeout_seconds=30, runner=<function run_probe at 0x000001A050EE99E0>, level='capability') -> redeem.resources.access.AccessReport
```

Explicit access/capability inspection of one detached saved selection.

Never login, upload, create workspaces, invoke inference, allocate GPUs or run
solvers. A five-minute report cannot make a processing operation available.
Inject runner(command, timeout=..., cancel=...) for isolated offline tests.

## `redeem.resources.check_connectivity`

```python
check_connectivity(choice: redeem.resources.resolution.ConfiguredResource, **kwargs) -> redeem.resources.access.AccessReport
```

Only account/endpoint connectivity; no remote Python, hash, GPU or tool probes.

## `redeem.resources.connection_choices`

```python
connection_choices(records) -> tuple[redeem.resources.resolution.ConfiguredResource, ...]
```

One enabled saved representative per target/account; no commands or writes.

## `redeem.resources.connection_fingerprint`

```python
connection_fingerprint(choice: redeem.resources.resolution.ConfiguredResource) -> str
```

Target/account identity shared across tools; excludes models/GPU settings.

Agent/key changes outside the profiles cannot be detected until a new probe.
Different Tyger executable paths may have different sessions and stay separate.

## `redeem.io.is_mrd_file`

```python
is_mrd_file(path: pathlib.Path) -> bool
```

Recognize MRD2 binary or an HDF5 container independently of filename.

## `redeem.io.mrd2_acquisition_sets`

```python
mrd2_acquisition_sets(path: pathlib.Path) -> tuple[int, ...]
```

List explicit MRD2 imaging set indices. An unindexed volume returns ().
