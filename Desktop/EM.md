# Prepare an EM setup

The EM block runs B0 correction, gradient correction, or B0 followed by gradient correction. EM uses the selected complex image pixels as-is, including denoised images in SNR units. It retains their amplitude scale. Corrected noise statistics depend on the operation and need separate calibration for an SNR interpretation.

## Create the setup file

Click **EM setup** and choose the correction you want:

- **Prepare B0 setup…** offers **Open saved B0 setup…** for an existing REDEEM B0 HDF5, **Package a registered map…** for a B0 NPZ and matching acquisition-details JSON, and **Prepare SPDS setup…** for an SPDS MAT and a supported MaRGE ISMRMRD acquisition. The default filenames are `B0_setup.h5` for SPDS and `correction.h5` for a registered map. The setup opens and the EM setup port becomes active as soon as the file matches the selected EM input. A mismatch appears in the same dialog, where you can select another file. [B0 input formats](EM_SETUP_FORMAT.md)
- **Prepare gradient setup…** offers **Open saved gradient setup…** first, usually for `Gradient_setup.h5`. To create a setup, choose or import maps, select the original ISMRMRD k-space acquisition and set gains and offsets. [Gradient input formats](GRADIENT_SETUP.md)
- **Prepare B0 + gradient setup…** offers **Open saved B0 + gradient setup…** first. To join two existing HDF5 files, choose **Combine saved B0 and gradient setups…** in step 1. Select the gradient-only setup, usually `Gradient_setup.h5`, and then the B0-only setup, usually `B0_setup.h5`. They must match the same acquisition and image grid. The suggested combined filename is `B0_gradient_setup.h5`. It carries the saved gradient maps, gains and offsets. To prepare from maps, follow the gradient steps and select a matching B0 setup in step 3. [Acquisition and Fourier grid](GRADIENT_SETUP.md#how-to-create-the-fourier-grid)
- **Open saved EM setup…** opens a correction setup `.h5` you have already prepared.

When saving a new EM setup, choose an unused HDF5 filename. A gradient setup HDF5 includes the selected maps and their gains and scanner XYZ offsets.

## Run distortion correction

1. Click EM’s **Input image** and choose **Use RE image** or **Use DE image** from the available results. Choose **Open image file…** to open an existing ISMRMRD image (.h5/.hdf5) or MRD stream (.mrd). The file picker opens directly when the workspace has no RE or DE result. Drag and drop also works. Choose RE to run EM without denoising. For gradient correction after an undersampled Cartesian acquisition, use the linked complex reconstruction on the original grid or its denoised result.
2. Click **EM setup** and open or prepare the setup for this image. A B0 setup marked **Exploratory** carries its assumptions and is labeled in Correction QC.
3. Click **EM**. A result with valid voxels appears in the Viewer. At zero final coverage, REDEEM opens **Correction QC** with the rejection reasons and the available B0 stage. **Correction QC** follows the Viewer rotation and flips. Each image pane uses a fixed intensity range across its volume while you browse slices. For B0, it shows the input, the corrected image and the signed field, and reports coverage and modeled readout displacement. **Show maximum** jumps to the largest modeled displacement. Slate marks unsupported voxels. Drag the **EM setup** port after correction to show the registered B0 map in the Viewer. For gradient correction, the right pane lets you inspect the field maps, Jacobian and rejection masks on the current slice. An optional magenta overlay marks points outside the encoded FoV. [Read Gradient Correction QC](GRADIENT_SETUP.md#correction-and-qc)
4. Save a session to keep the source image, correction setup, corrected image, validity mask, QC and tile choices together.

For a result with valid voxels, Desktop saves `corrected.h5` beside the verified original acquisition when its folder is writable. If the name is occupied, Desktop uses the next available numbered filename. Press **EM** with the same input image and setup to reuse a matching saved correction, including its validity and Correction QC. An intact correction saved before the B0 migration can also be reused when its processing request matches. The status shows the filename after saving or reusing an adjacent result. If the original acquisition or its writable folder is unavailable, EM uses the local working cache. [Automatically saved images](README.md#automatically-saved-images)

The Viewer keeps earlier EM images and B0 map tiles when you change the input or setup. Run EM again to add the new result alongside them. Reusing the current result keeps its existing tile. Earlier tiles are labeled **Previous** and are included when you save the session. Use **Clear views** to empty the Viewer, or close an individual tile.

B0-only and combined correction use the same B0 conjugate-phase calculation. A B0-only result marks pixels outside the registered map's support as unsupported. In a combined run, pixels with no B0 map value keep their input values for the gradient step. In Correction QC, **B0 gaps (zero offset used)** shows where this assumption was applied. The gradient map, Jacobian and encoded FoV checks still determine final coverage.

## Plot predicted FoV boundaries

With the setup loaded, click **EM setup → Plot FoV boundaries…**. The plot uses the B0 and gradient maps in the setup, the gradient gains and centers, and the encoding of the selected acquisition. It opens three central cuts, one perpendicular to each lab-coordinate axis. Lab X, Lab Y and Lab Z label the setup’s physical scanner frame in millimetres. The subtitle in the window and exported PNG shows the signed lab directions of the acquisition’s readout (RO), first phase encoding (PE1) and partition encoding (PE2). Use the window’s **Maximize** button to enlarge the plots and **Restore** to return to the previous size.

Click or drag in a panel to move the linked crosshairs and update the other two cuts to the nearest acquisition slices. Use **Choose slices…** to enter the Lab X, Lab Y and Lab Z slice numbers directly. Use **Show → B0 only** to isolate the green curve.

### Inspect coverage at a point

The readout below the plots gives the coverage diagnosis at the dot in the selected cut. It uses the exact clicked Lab X, Y and Z coordinates, while the linked cuts snap to native slices. **Choose slices…** inspects the intersection of the chosen slices. The readout follows the point when you switch the curve or overlay display.

Compare the nominal, B0-only, gradients-only and combined FoV predictions. A model that has no map in the setup appears as **Not configured**. An inside-to-outside change when adding B0 means the mapped shift costs coverage. If both single-effect predictions are outside, either effect is sufficient on its own. If they are both inside and the combined prediction is outside, their combination costs coverage. When both the gradients-only and combined models put the point outside, the readout can show how B0 changes edge clearance. A negative value means B0 pushes the point farther outside.

An unknown prediction can come from an unavailable B0 or gradient map value, or from a nonpositive gradient-map Jacobian. The readout names the contributing reasons and shows the signed B0 readout shift and gradient determinant when available. The gradient determinant is the plot’s eligibility check for gradient encoding. When nearby B0 samples are available, **B0-only readout slope** estimates the local change in encoded position per millimetre of lab position with ideal gradients. Near zero indicates compression and a negative value indicates local reversal.

### Read the curves and overlays

The green curve connects lab positions that the measured B0 field and ideal gradients would encode at the edge of the acquisition. A small marker placed on the curve would appear at the image’s edge under this model. The curve can have gaps where the map lacks support.

Turn on **Nominal FoV** to draw a dotted rectangle for the scan’s prescribed FoV with ideal gradients and zero B0 offset. It starts off.

With a B0 setup, turn on **B0 shift (mm)** to color the three cuts by signed displacement along the lab readout axis. The overlay uses the same B0 grid as the green curve and replaces the comparison shading. It shows the green B0-only curve and dotted Nominal FoV rectangle alongside the selected contours. Turning off **B0 shift (mm)** restores your prior **Nominal FoV** setting.

The color bar below the plots applies to all three cuts. Move **Color range** left to increase contrast around zero, or all the way right to show the full shift range. **Auto** restores the range based on the 95th percentile of absolute shifts in the active B0 map. Values beyond the selected limits use the endpoint colors, marked **≤** and **≥** when the range is clipped.

The range stays fixed while browsing slices and when turning the overlay off and on. Loading another B0 source resets it to **Auto**. Blue shows shifts toward lower lab coordinates and red shows shifts toward higher coordinates along the readout axis. White is zero and slate marks unavailable values.

**Save PNG…** exports the displayed cuts with the selected curves and overlays.

The subtitle names the B0 source. **Original SPDS grid** means the plot samples the signed field on the SPDS map's own scanner grid. New setups prepared from SPDS include that grid. If an older setup identifies its original SPDS export, click **Load original SPDS…** in the plot and select that MAT file. Desktop verifies the file and uses it for the current plot. **Saved setup grid** means the plot uses the B0 map grid stored for correction. To keep the original SPDS grid in a setup, use **Prepare SPDS setup…** with the original MAT and matching scan.

A combined setup shows B0-only, gradient-only and combined boundaries. In the **All boundaries** comparison, blue **FoV coverage lost due to B0** marks lab positions that leave the predicted FoV when B0 is added to the gradient model. Orange **FoV coverage gained due to B0** marks positions that enter. B0-only compares with the nominal FoV. Gradient-only also compares with the nominal FoV and labels the loss and gain as due to gradients.

White means both predictions are defined and agree about whether the point is inside the FoV. The gray **Comparison unavailable** shading marks where the maps lack support or the gradient Jacobian is nonpositive. A gray-to-white edge can mark the end of map support inside the nominal FoV. B0 offsets are converted to a signed readout shift using the acquisition's effective readout times and Fourier spacing. The combined curve is a geometric prediction obtained by adding that shift to the gradient-encoded coordinates at each scanner point.

The plot needs a scanner-aligned Cartesian grid. B0-only setups also need the matching EM input image or loaded RE acquisition to supply the grid dimensions. The plot can open before running correction and describes predicted encoding coverage. Corrected-image validity is available in **Correction QC** after a run.

Anatomy is optional. **Load outline mask…** accepts an NPZ containing a boolean array `mask_zyx` on the matching native acquisition grid, `affine_xyz_to_world_mm` (4×4 in millimetres), and `world_frame` (scalar string). Use **Show outline** to toggle the overlay. New plot windows start with the overlay off.

[Getting started](INPUTS.md) · [Technical input requirements](INPUT_FORMATS.md)
