# Open MRI data in REDEEM

If your data comes from MaRGE, click **k-space → Convert MaRGE MAT…** in RE. Choose your supported `.mat` acquisition, including supported RARE PyPulseq Poisson exports, and click **Convert to ISMRMRD**. REDEEM saves `scan.h5` and opens it in RE.

For an existing ISMRMRD acquisition (.h5 or .hdf5) or MRD2 stream (.mrd), click **RE → k-space → Open acquisition k-space…**. If the file contains several acquisition groups or sets, choose the one to reconstruct. Choose **Method & params**, then click **RE**. For a signed or shifted MRD2 encoding grid, use **FFT**. It uses the recorded Cartesian trajectory and leaves missing readouts at zero.

Click **Input image** in **DE** to use the RE result or open a reconstructed image file. Choose **Method & params**, then click **DE** to denoise. When DE uses matched noise readouts, you can choose whether to correct their edge roll-off. [Noise calibration options](INPUT_FORMATS.md#image-denoising-and-optional-noise-calibration)

To view a stored ADC map from an MRD2 file, choose **DE → Input image → Open image file…** and select the **ADC map** record. The Viewer displays the stored units and shows missing values. The ADC map is view-only.

In **EM**, choose the input image. Click **EM setup** to open a saved setup or prepare one for **B0**, **gradient**, or **B0 + gradient** correction. Click **EM** to correct.

With a writable scan folder, RE, DE and EM save separate ISMRMRD images next to the acquisition. Run the same request again to reuse a matching saved image. For a linked MRD2 output, the saved HDF5 carries the original stream and the selected acquisition set, so RE can reopen it and DE can use compatible noise measurements from a saved reconstruction.

Double-click an image in the Viewer to open a numbered grid of all its slices. Image results use one display range across the slices of each volume.

## Guide pages

- [Compute resources](RESOURCES.md)
- [Connect to SNRAware on Tyger](RESOURCES.md#connect-to-tyger-on-a-fresh-windows-installation)
- [Prepare scanner data](PREPARE_DATA.md)
- [Prepare an EM setup](EM.md)
- [Registered B0 map and acquisition details](EM_SETUP_FORMAT.md)
- [Registered gradient profiles and acquisition Fourier grid](GRADIENT_SETUP.md)
- [Automatically saved images](README.md#automatically-saved-images)
- [Export an image](README.md#export-an-image)
- [Technical input requirements](INPUT_FORMATS.md)
- [Authors, contact and licensing](README.md#authors-contact-and-licensing)
