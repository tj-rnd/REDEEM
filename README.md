# REDEEM 1.0.0

REDEEM provides MRI reconstruction, denoising and electromagnetic field
correction for supported single-coil Cartesian acquisitions. Choose the
Windows Desktop application or use the headless REDEEM-CORE Python API.

## REDEEM Desktop on Windows x64

1. Extract the Windows source ZIP from the release. In the extracted folder,
   run `Setup-REDEEM-Desktop.cmd`.
2. Run `Open REDEEM Desktop.cmd`. To prepare input separately, run
   `Open REDEEM Prepare Data.cmd`.
3. Start with [Getting started](Desktop/INPUTS.md) and the [synthetic exercise](Synthetic/README.md).

Choose FFT or supported partial-Fourier POCS for local reconstruction. Native
MRD2 streams open by acquisition set, and stored ADC maps can be viewed in DE.
When using both denoising and correction, send the RE image to DE, then send
the denoised image to EM. You can also send the RE image directly to EM.

For optional local BM4D, read the [third-party terms](THIRD-PARTY.md) and run
`Setup-REDEEM-Desktop.cmd --with-bm4d`. BART and SNRAware use configured
[compute resources](Desktop/RESOURCES.md). The source archive includes generated
fixtures for local evaluation. In a source checkout, use
`QA\Make-Synthetic-Data.cmd Synthetic-test` after running the setup with `--qa`.
For offscreen tests and a synthetic smoke check, run `QA\Run-Desktop-Tests.cmd`.

To remove Desktop, close it and delete the extracted source folder and
`%LOCALAPPDATA%\REDEEM\desktop-pilot\v1.0.0`. Keep any working results or
sessions you stored in a folder before deleting it.

## REDEEM-CORE Python library

For the standalone source distribution, installation, and Python examples,
open the [CORE guide](Code/README.md). Call reconstruction, denoising or
correction independently through the [API guide](Code/docs/API.md) and
[reference](Code/docs/REFERENCE.md). From a repository checkout, use
`python -m pip install ./Code` in a Python 3.12 environment.

## Authors, contact and licensing

REDEEM was conceived and created by Joseba Alonso and Teresa Guallart-Naval.
Queries can be addressed to [joseba.alonso@i3m.upv.es](mailto:joseba.alonso@i3m.upv.es).

REDEEM source and documentation are available under the [MIT License](LICENSE).
See [third-party notices](THIRD-PARTY.md) and [release notes](RELEASE-NOTES.md).
