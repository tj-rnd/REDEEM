# Synthetic Desktop exercise

From the repository or extracted ZIP, run `QA\Make-Synthetic-Data.cmd Synthetic-test` after installing the QA setup. Use the resulting folder for the exercise below.

These files were generated from a seeded mathematical phantom, analytic toy fields, and synthetic MAT fixtures. They contain no scans of people or measured scanner settings. Copy this folder before trying adjacent image saves.

1. In **RE**, open `Full/scan.h5` and run FFT. A small elliptical phantom with an insert should appear. **RE** saves `reconstructed.h5`. For **DE**, link the RE image, choose BM4D and **Automatic** normalization if you installed the optional dependency, then run DE and inspect both QC views. The phantom includes flagged synthetic noise readouts.
2. In **EM**, use the linked RE image. Open `Full/B0_setup.h5`, run EM and inspect **Correction QC**. Repeat with `Full/Gradient_setup.h5` and `Full/B0_gradient_setup.h5`. The two gradient routes exercise FINUFFT. View **EM setup → Plot FoV boundaries…** and click a point. `Full/Fourier_grid.json` and `Full/Synthetic_X.npz` also let you prepare the synthetic gradient setup anew using X gain 1.03 and XYZ offsets of 0 mm.
3. Reopen `Full/scan.h5` and repeat the same requests. The matching adjacent files should be reused. Save and reopen a session to check that images and settings restore. The same setup files should be rejected with `Partial-Fourier/scan.h5`, which is a separate acquisition.
4. Open `Partial-Fourier/scan.h5` in RE and apply **PF + POCS**. The first three partition planes were withheld. Inspect the reconstructed image and acquired support.
5. In **Prepare Data**, convert `MaRGE-SPDS/Synthetic_STIRLLR.mat` to a new ISMRMRD HDF5. Prepare a B0 setup from `MaRGE-SPDS/Synthetic_SPDS.mat` and the newly converted scan. This is a separate format and wizard exercise.

6. In **RE**, open `Native-MRD2/synthetic_sets.mrd` and select **Set 0** or **Set 1**. The two tiny sets have the same synthetic k-space values and separate acquisition identities. Select **Set 1** and run FFT. The saved `reconstructed.h5` carries the original native stream and set identity.
7. In **DE**, open the same `synthetic_sets.mrd` as an input image and select **ADC map**. It contains a stored synthetic gradient in mm²/s with one missing voxel. View the map in the input tile. REDEEM disables denoising for this quantitative image.

Compare the SHA-256 of each original scan before and after the exercise to verify its bytes were preserved. Outputs, validity and coverage exercise software behavior on synthetic data.
