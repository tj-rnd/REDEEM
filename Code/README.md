# REDEEM-CORE

REDEEM-CORE is the headless REconstruction, DEnoising, and ElectroMagnetic field correction library. Install the `redeem-mri-core` distribution and import `redeem`. This release is `1.0.0` from the reviewed DEV-20261203-003 checkpoint. The package opens native MRD2 acquisition sets and supports signed Cartesian FFT.

## Install from source on Windows x64

Use CPython 3.12. In PowerShell, extract the archive and install it into a new environment.

```powershell
tar -xzf .\redeem_mri_core-1.0.0.tar.gz
Set-Location .\redeem_mri_core-1.0.0
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m redeem.examples.synthetic_workflow
```

If you use a managed Python 3.12 installation, call its `python.exe -m venv .venv` in place of `py -3.12 -m venv .venv`. The base runtime requires NumPy. The first setup needs access to a package index with the build and runtime dependencies. The synthetic workflow uses generated arrays and runs locally.

The [API guide](docs/API.md) describes the optional features, inputs, units and processing stages. The [public reference](docs/REFERENCE.md) lists signatures and docstrings from this exact source. To install the file adapters and numerical extras and run the supplied headless tests, use the same environment.

```powershell
.\.venv\Scripts\python.exe -m pip install ".[mrd,b0,pocs,normalization,gradient,test]"
.\.venv\Scripts\python.exe -m pytest
```

BM4D is a separately installed extra with [upstream terms](https://webpages.tuni.fi/foi/GCF-BM3D/legal_notice.html). BART and SNRAware need external runtimes configured by the caller. Remove this installation by closing its Python processes and deleting the extracted folder, including its `.venv`. Keep any working results you saved there.

REDEEM was conceived and created by Joseba Alonso and Teresa Guallart-Naval. Send queries to [joseba.alonso@i3m.upv.es](mailto:joseba.alonso@i3m.upv.es). The source is available under the [MIT License](LICENSE). Dependencies have their own terms in [THIRD-PARTY.md](THIRD-PARTY.md).
