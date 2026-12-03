# REDEEM 1.0.0

This release includes REDEEM Desktop for Windows x64 and the headless
REDEEM-CORE Python source distribution. It is based on DEV-20261203-003.

## Desktop workflow

- Open supported ISMRMRD HDF5 or native MRD2 Cartesian acquisition sets. Use
  local FFT or supported partial-Fourier POCS. BART PICS uses a configured
  runtime. Native MRD2 ADC maps can be opened as stored quantitative images.
- Use the reconstruction in DE with measured-noise normalization where
  eligible. Local BM4D is optional. SNRAware uses a configured SSH or Tyger
  deployment.
- Send the denoised image to EM when running both stages. Use B0, gradient,
  or combined correction with the matching calibration and geometry. Direct
  RE to EM is available. The source acquisition opens read-only.
- Viewer and workflow sizing adapt to available space. Desktop handles menu,
  tile and resource-form lifetimes on the Qt event loop. Earlier compatible B0
  correction files remain eligible for reuse after exact validation.

## CORE

Install the independent source package and use RE, DE or EM directly from
Python. The [API guide](Code/docs/API.md) describes input contracts, units,
processing routes and diagnostics. The [reference](Code/docs/REFERENCE.md)
lists the public signatures.

## Verification scope

This release was verified on Windows with generated data, offscreen Desktop
tests and isolated CORE installation. Live external inference, recipient
hardware, other desktop platforms and physical calibration are separate from
the source release checks. Older cached results can require a new save when
fingerprints differ. A known private CORE cache lookup issue can occur when
two compatible requests receive the same timestamp-derived directory name.

REDEEM-authored source and documentation are available under the
[MIT License](LICENSE). See [third-party notices](THIRD-PARTY.md).
