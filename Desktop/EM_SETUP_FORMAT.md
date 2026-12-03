# Registered B0 map and acquisition details

Use **Package a registered map** in **Prepare Data** when you have a registered B0 map (`.npz`) and acquisition details (`.json`). Both files describe the same scanner coordinate frame and frequency reference. Prepare Data combines them into one correction setup `.h5` for **EM setup** in REDEEM.

For gradient profiles and version 2 setups, see [Gradient correction setup](GRADIENT_SETUP.md).

## Registered B0 map (.npz)

| Entry | Contents |
| --- | --- |
| `offset_hz` | Real array in `(z, y, x)` order. Values are signed local frequency minus the imaging carrier, in Hz. |
| `valid_mask` | Boolean array of the same shape. `True` marks supported voxels and requires a finite offset. Zero Hz is a valid value. Use `NaN` for unsupported offsets. |
| `affine_xyz_to_world_mm` | A 4 × 4 affine from voxel-center indices `(x, y, z)` to the shared world coordinates, in mm. Supply the map's own origin, orientation, and spacing. |
| `world_frame` | Scalar string naming the world-coordinate convention. |
| `reference_frame_id` | Scalar string identifying the common spatial frame. |
| `frequency_reference_id` | Scalar string identifying the imaging carrier used for the offsets. |

Write these entries with NumPy using your field, mask, and map affine. Choose the three identifiers to match your acquisition JSON exactly.

```python
np.savez_compressed(
    "field.npz",
    offset_hz=offset_hz,
    valid_mask=valid_mask,
    affine_xyz_to_world_mm=map_affine,
    world_frame="scanner_xyz",
    reference_frame_id="scan_frame",
    frequency_reference_id="imaging_carrier",
)
```

## Acquisition details (.json)

For a reconstruction or denoised result linked to RE, identify the original acquisition with its SHA-256 and exact ISMRMRD group name. For a directly loaded image record, use `input.sha256`, `input.series`, and the zero-based `input.index`. The setup can be reused for reconstructed and denoised images from that source on the same grid.

The template below shows a four-sample readout at 20 µs per sample. Replace the input identity, geometry, registration evidence and timing with your values. The example Fourier origin is the world position of the centered index `(2, 1, 1)` in a 4 × 2 × 2 `(x, y, z)` image.

```json
{
  "schema": 1,
  "convention": "redeem.em.cartesian_spin_echo.v1",
  "input": {"sha256": "REPLACE_WITH_FILE_SHA256", "dataset": "REPLACE_WITH_GROUP_NAME"},
  "affine_xyz_to_world_mm": [[1.5, 0, 0, 0], [0, 2, 0, 0], [0, 0, 4, 0], [0, 0, 0, 1]],
  "world_frame": "scanner_xyz",
  "reference_frame_id": "scan_frame",
  "frequency_reference_id": "imaging_carrier",
  "registration_evidence": "REPLACE_WITH_HOW_THE_MAP_WAS_ALIGNED",
  "fourier_origin_world_mm": [3, 2, 4],
  "effective_readout_times_s": [-0.00004, -0.00002, 0, 0.00002],
  "intensity_domain": "signal",
  "correction_state": "uncorrected"
}
```

Use the image's voxel-center affine including any FoV shift already applied. Both grids must be regular and orthogonal. They can have different spacing and orientation in the shared frame. Supply one signed effective time per readout sample, in seconds, with zero at the centered spin echo. Record how the map was aligned and referenced to the scan.

## Direct HDF5 export

An exporter can write the setup directly. Set the HDF5 root attributes `format = redeem.em.setup` and `version = 1`. Put `offset_hz`, `valid_mask`, and `affine_xyz_to_world_mm` in the `field` group. Set the group's `units` attribute to `Hz` and set its `world_frame`, `reference_frame_id`, and `frequency_reference_id` attributes. Store the acquisition JSON as a scalar UTF-8 dataset named `acquisition_details` at the root.

A setup prepared from SPDS also stores the decoded source field in an optional `native_spds` root group. This applies to B0-only (version 1) and combined (version 2) setups. It uses the same datasets and attributes as `field`, plus `source_id` containing the original MAT SHA-256. Store the signed offsets and valid mask in ZYX on the original SPDS lattice, with its own voxel-center affine to scanner XYZ in millimetres. The native group shares the saved B0 map's world frame, registration reference and frequency reference. Desktop uses the native group for FoV prediction when present. EM correction uses `field`.

[Getting started](INPUTS.md) · [Prepare an EM setup](EM.md)
