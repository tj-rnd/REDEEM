# Gradient correction setup

Click **EM setup → Prepare gradient setup…** or **EM setup → Prepare B0 + gradient setup…**. The first option opens a saved setup HDF5 for the current acquisition and loads it directly into EM.

In the combined wizard, **Combine saved B0 and gradient setups…** joins a saved gradient-only HDF5 and a saved B0-only HDF5. Choose the gradient setup first (usually `Gradient_setup.h5`), then the matching B0 setup (usually `B0_setup.h5`). Both files must use the same acquisition and image grid. The wizard suggests `B0_gradient_setup.h5` for the new file. The wizard uses the gradient maps, gains and offsets from the saved setup.

To prepare a setup from maps, continue through the three steps below.

1. **Choose gradient maps or a saved setup.** To prepare from gradient maps, load a scanner preset, load a scanner folder, choose individual gradient NPZ files, or import COMSOL text.
2. **Choose the acquisition.** Select the same ISMRMRD k-space acquisition you used in RE. Keep this file after reconstruction and denoising. REDEEM suggests the linked acquisition when available. Leave the Fourier grid on **Automatic from the acquisition** for a supported MaRGE conversion with verified encoding metadata. Use **Load Fourier-grid JSON…** when your exporter provides the grid separately.
3. **Set gains and offsets.** Enter the gain and scanner XYZ map center in millimetres for each enabled channel. Disabled channels keep their original encoding coordinates. For combined correction, choose one B0 setup for this acquisition and grid. Open a saved B0 setup (.h5) if you have one. To create one, choose **Package B0 NPZ and JSON…** for a registered field and matching acquisition details, or **Prepare B0 from SPDS…** for an SPDS MAT and its matching supported MaRGE acquisition. Once a B0 setup is selected, continue with **Save EM setup…**.

Click **Save EM setup…** to save and load the setup. Select a linked RE or DE image, or a REDEEM image export that carries its acquisition. Click **EM**. Gradient correction uses complex images reconstructed on the acquisition’s native Cartesian grid from fully sampled or undersampled scans.

## Reuse scanner settings

Choose **Gradient set** in step 3 to apply saved gains and scanner XYZ offsets to the channels included in the set. **Save gradient set…** stores the values of the enabled channels under a name on this computer. Choose maps and the acquisition in the earlier steps.

**Save EM setup…** writes the maps, gains and scanner XYZ centers into the acquisition’s HDF5. Choose a new filename each time.

In step 3, click **Save scanner preset…** to save the enabled channels, their map references, gains and scanner XYZ offsets as a JSON file. Save it alongside the scanner’s NPZ maps so you can move the files together. Name the preset for the scanner.

For another scan from that scanner, choose **Load scanner preset…** in step 1. The wizard restores the maps and values. You can also load a preset while editing in step 3. Choose the acquisition and any Fourier-grid or B0 setup for that scan, then click **Save EM setup…** to save its HDF5.

## Load maps you already have

In step 1, click **Load scanner folder…** to select a folder of reusable maps, or **Choose individual maps…** to select a profile by channel.

## Import a COMSOL map once per scanner

1. In step 1, click **Import COMSOL text…** and choose a COMSOL volume text export. The export includes x, y, z, the spatial units and the magnetic flux density columns with units. COMSOL's regular-grid spreadsheet text export retains the sample grid. The importer can also rasterize scattered points in a volume export.
2. Select the driven scanner coil and the COMSOL component parallel to B₀. Specify which signed COMSOL direction corresponds to each scanner axis. The model origin defines the reference coil center. The importer fits the signed field reference in a central sphere and retains the fitted slope, intercept, source model and source hash.
3. Save the map to a scanner folder. The wizard adds the imported map to its channel. Keep that scanner's **Gx.npz**, **Gy.npz** and **Gz.npz** together. A folder can contain any subset.
4. For future acquisitions from that scanner, select that folder using **Load scanner folder…**. You can also import files ahead of time using **Import COMSOL text…** in the standalone Prepare Data app.

The importer preserves an existing regular grid. For scattered samples it interpolates linearly inside the sampled point cloud's convex hull using the chosen grid spacing and leaves points outside support unavailable. Use a simulation export with coverage of the intended field of view. The central fit defines the shape normalization. Apply scanner calibration through the gain and offset fields when preparing an acquisition's EM setup.

## How to create the Fourier grid

Gradient correction evaluates your current complex image on the native encoding grid. The Fourier grid describes the spatial frequencies of the full native Cartesian matrix, the signed mapping of readout, phase and partition to scanner X, Y and Z, and the physical field-of-view position. Together these tell REDEEM how to apply the scanner's gradient maps to the acquisition. Keep the original Cartesian acquisition even after RE or DE. For undersampled scans, use the complex RE result on the native matrix or its denoised result. The gradient step evaluates the finite Fourier series of the selected complex image. An image-only HDF5 lacks the acquisition records. A REDEEM image export can also supply the acquisition if it carries a verified copy of those records.

### If you converted a MaRGE acquisition in REDEEM

Use the `scan.h5` created by **k-space → Convert MaRGE MAT…**, or the same acquisition already linked in RE. Supported conversions with verified encoding metadata store the Fourier grid inside that HDF5. Leave the grid source on **Automatic from the acquisition**. The companion `conversion.json` is the conversion receipt and records conversion metadata and readback checks.

### If your acquisition needs a separate JSON

Create a schema-1 JSON from your scanner's sequence metadata and ISMRMRD exporter. Use the native encoding for this acquisition, including the coordinates of any unacquired positions on the Cartesian grid. Coordinate or phase conventions that the exporter cannot establish need to be resolved from the scanner or its registration procedure.

1. Export the three ordered k-space vectors in cycles per metre. Keep the sign, ordering and any nonzero carrier. A documented uniform vector can be written as `k[i] = k[0] + i × dk` using its actual first mode and signed increment. The matrix and FoV give the spacing magnitude alone.
2. Record how readout, phase and partition map to scanner XYZ and where the acquisition is centered. Record the affine and any scanner-to-encoded FoV shift after preprocessing. Use the documented image Fourier basis for the complex image you will correct.
3. Bind the JSON to the ISMRMRD acquisition group and SHA-256 of its file. On Windows, `Get-FileHash -Algorithm SHA256 -LiteralPath "scan.h5"` gives the digest. Copy the hash in lowercase and use the group name written by your exporter, such as `dataset`.
4. Save the declaration as a `.json` and select it with **Load Fourier-grid JSON…** in step 2.

### JSON fields

| Key | Value |
| --- | --- |
| schema | Integer 1 |
| input | Object with the source ISMRMRD file's SHA-256 under sha256 and its acquisition group under dataset |
| shape_zyx | Array sizes in native partition, phase, readout order |
| scanner_axes_zyx | The scanner axis for each of those native directions. X, Y and Z are 0, 1 and 2. |
| modes_cpm_zyx | Three arrays of signed Fourier modes in cycles per metre, in stored sample order. Include actual nonzero carriers. |
| scanner_to_encoded_shift_xyz_mm | Scanner XYZ shift in mm, added to scanner position to obtain the encoded position. The centered FFT sample lies at the negative shift in scanner coordinates. |
| affine_xyz_to_world_mm | 4 × 4 affine from zero-based image indices in readout, phase, partition order to scanner XYZ in mm. Its signed columns must agree with the declared Fourier spacings. |
| image_fourier_basis | centered_fft for image pixels from the centered FFT of stored bins. native_modes for imagery already synthesized with the physical signed Fourier modes, including their carrier phase. |
| registration_evidence | A description of how scanner axes, FoV shift and profile registration were established |

For each mode vector, let n be the native axis length and dk its signed spacing in cycles/m. Its voxel pitch along the corresponding scanner axis is 1000/(n × dk) mm. The index n//2 has encoded coordinate zero. Supply the actual measured grid. For MaRGE acquisitions with embedded mode and frame metadata, Prepare Data checks the declaration against those values. For acquisitions without a verified embedded shift, use a declaration from your exporter or registration process.

### Worked JSON example

This synthetic example uses a 4 × 4 × 4 acquisition. Partition is scanner X, phase is scanner Y with reversed ordering, and readout is scanner Z with a +3 cycles/m carrier. Replace the example with your exporter’s values for the actual acquisition.

```json
{
  "schema": 1,
  "input": {"sha256": "replace_with_lowercase_sha256", "dataset": "dataset"},
  "shape_zyx": [4, 4, 4],
  "scanner_axes_zyx": [0, 1, 2],
  "modes_cpm_zyx": [
    [-20, -10, 0, 10],
    [20, 10, 0, -10],
    [-17, -7, 3, 13]
  ],
  "scanner_to_encoded_shift_xyz_mm": [5, -2, 0],
  "affine_xyz_to_world_mm": [
    [0, 0, 25, -55],
    [0, -25, 0, 52],
    [25, 0, 0, -50],
    [0, 0, 0, 1]
  ],
  "image_fourier_basis": "centered_fft",
  "registration_evidence": "Synthetic example. Replace with the scanner and exporter convention."
}
```

The centered index (2, 2, 2) maps to scanner (−5, +2, 0) mm, the negative of the declared shift. Each affine column maps one step in native readout, phase or partition to the corresponding signed scanner displacement.


## Per-channel registered profile NPZ

| Key | Value |
| --- | --- |
| schema | Scalar integer 1 |
| channel | Scalar string X, Y or Z for the driven scanner gradient |
| profile | Real 3D scalar array indexed map z, y, x |
| valid_mask | Boolean 3D mask with the same shape. Supported samples must be finite. |
| affine_xyz_to_map_mm | 4 × 4 affine from zero-based array indices in map x, y, z order to map-frame XYZ mm |
| scanner_to_map_mm | 4 × 4 rigid frame transform from scanner XYZ mm relative to the coil center to the map frame. Supply the axis signs/permutation or rotation used by the map exporter. |
| units | Scalar string T for the sampled longitudinal field, or mm for a normalized encoded coordinate |
| signed_slope_t_per_m | Signed, finite, nonzero reference gradient. Keep the normalization reference for pre-normalized maps as provenance. |
| reference_t | Finite field reference in Tesla |
| source_provenance | Optional JSON text with source name and SHA-256, coordinate convention, and fit details |

For Tesla profiles REDEEM computes the encoded coordinate as 1000 × (profile − reference_t) / signed_slope_t_per_m. This needs the longitudinal field for that driven channel. A map of the local gradient slope does not supply the encoded coordinate. For profiles already normalized to mm, REDEEM uses their coordinate values directly. Register the profiles and define the signed references before packaging them. Gains and coil centers come from the operator's scanner calibration.

## Correction and QC

The setup HDF5 keeps the source map names and SHA-256 hashes, profile arrays and masks, affines, normalization references, gains and centers. Version 2 adds the gradient group to the existing REDEEM setup format. It can carry the version 1 B0 field for the combined route. The embedded acquisition details retain the exact acquisition binding.

CORE samples the finite native Fourier series at the coordinates predicted by the enabled profiles. The full positive Jacobian determinant weights the complex amplitudes, with a weight floor of 0.2 for small positive values. Correction QC shows the input, any B0 stage and the corrected image. For an undersampled acquisition, Correction QC reports the acquired readouts and the total on the native grid. It labels the count when support was inferred from nonzero data. The selector above the right pane lists field maps first. For combined correction, **B0 field (Hz)** opens by default and shows the signed map on the correction grid. In gradient-only mode, the first enabled gradient appears by default. Choose **Gx shift (mm)**, **Gy shift (mm)** or **Gz shift (mm)** for the scanner axes enabled in the saved setup.

A gradient shift is the encoded position minus the physical scanner position along that axis, after applying the saved gain and coil center. Each channel is sampled independently on the current scan slice. Read the blue–white–red scale for that slice to interpret the values. White is zero for the field and shift maps. Slate marks unavailable values.

Select **Jacobian (volume factor)** to inspect the local change in encoded volume before the weight floor is applied. White is 1, where the mapping preserves local volume. A nonpositive value rejects the voxel. The other diagnostics show missing field or input support, nonpositive determinants, points outside the encoded FoV or where the floor was used. Selecting a mask highlights the marked voxels in magenta on the input image and reports slice and volume counts. The pane gives an explicit message when the slice has no matching voxels or no supported map values.

Combined correction uses zero off-resonance where the registered B0 map has gaps. Those locations keep their original complex voxel values in the B0 stage. The gradient step uses that full intermediate image. Correction QC shows the measured B0 map coverage and its gaps. Gradient map coverage is evaluated separately. Every enabled profile needs a valid interpolation cell at the requested position. If no corrected voxel is valid, REDEEM opens Correction QC to show the rejection reasons and the available B0 stage.

In the Viewer or Correction QC, enable the optional magenta overlay to identify points outside the exact half-open encoded FoV. Saved unsupported pixels are complex NaN. The export includes the support masks and provenance as separate HDF5 datasets under the image series in redeem_em_qc. Display colors are independent of the scientific image. Read masked exports with an ISMRMRD reader that accepts NaNs.

[Distortion correction](EM.md) · [Prepare Data](PREPARE_DATA.md)
