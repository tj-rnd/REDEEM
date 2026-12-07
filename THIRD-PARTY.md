# Third-party dependencies

The Windows setup downloads the pinned Astral uv ZIP, Astral's CPython 3.12.16 distribution and the official PyPI wheels listed in the Windows requirements files. The source ZIP contains REDEEM source and synthetic fixture generators. Upstream code and binary notices travel with the respective downloads. Check the exact native component terms before proposing any frozen executable or mirror.

| Component | Upstream terms and notices |
| --- | --- |
| uv and managed CPython | [uv license files](https://github.com/astral-sh/uv/tree/0.13.10) and [Python distribution licenses](https://gregoryszorc.com/docs/python-build-standalone/main/licensing.html), including bundled libraries. |
| PySide6 Essentials and Shiboken6 | [Qt for Python package details](https://doc.qt.io/qtforpython-6/package_details.html) and [Qt LGPL/GPL obligations](https://www.qt.io/development/open-source-lgpl-obligations). The wheels include Qt DLLs and plugins. |
| FINUFFT 2.4.1 | [FINUFFT license](https://github.com/flatironinstitute/finufft/blob/v2.4.1/LICENSE) and [FFTW terms](https://www.fftw.org/faq/section1.html). The chosen Windows wheel includes FFTW and compiler runtime DLLs. |
| NumPy, SciPy, h5py and Pillow | [NumPy](https://pypi.org/project/numpy/1.26.4/), [SciPy](https://pypi.org/project/scipy/1.13.1/), [h5py](https://pypi.org/project/h5py/3.16.0/) and [Pillow](https://pypi.org/project/pillow/13.0.0/) wheels include native libraries. See each wheel's notices for bundled components. |
| Acquisition and support libraries | [ISMRMRD](https://pypi.org/project/ismrmrd/1.15.0/), [MRD Python](https://pypi.org/project/mrd-python/2.2.1/), [xsdata](https://pypi.org/project/xsdata/26.10/), [typing extensions](https://pypi.org/project/typing-extensions/4.16.0/) and [packaging](https://pypi.org/project/packaging/26.3/). QA wheels are pinned separately. |
| Optional BM4D and PyWavelets | [BM4D 4.2.5](https://pypi.org/project/bm4d/4.2.5/) uses [Tampere University's limited noncommercial terms](https://webpages.tuni.fi/foi/GCF-BM3D/legal_notice.html). Read the terms before opting in, retain the original notices, and credit the original authors in public results. Reposting requires prior consent. [PyWavelets 1.10.0](https://pypi.org/project/PyWavelets/1.10.0/) has MIT and BSD notices. |

Separate BART or SNRAware deployments carry their own terms, dependencies and authorization. The Windows release has an empty resource catalogue on first use and includes no model checkpoints or remote runtime.


The B0 correction was checked against the conjugate-phase reference in
[Tyger_MRIlab](https://github.com/mriLab-i3M/Tyger_MRIlab/blob/63f2cc66e112dd4c41cd783bd6dc15065b1a5aa4/RARE_recon/recon_scripts/stream_recon_RARE_CPU.py).
The stand-alone reference implementation is maintained upstream.

SNRAware deployments use their own installation and compatible weights. See the
[SNRAware software license](https://github.com/microsoft/SNRAware/blob/main/LICENSE)
and [model card](https://huggingface.co/microsoft/SNRAware) for the corresponding terms.
