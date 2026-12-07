# REDEEM Desktop 1.0.1

This Windows x64 source patch updates REDEEM Desktop from DEV-20261207-003.

- Legacy RARE PyPulseq MaRGE conversion validates compatible measured noise
  against the ADC evidence and crops it to the verified imaging readout grid.
- When optional noise is missing or incompatible, Desktop saves validated
  imaging and opens it in RE. The omission reason appears in RE and is saved
  in both the conversion receipt and the ISMRMRD header, including for direct
  reopening from the HDF5 file.
- The [fresh-install Tyger guide](Desktop/RESOURCES.md#connect-to-tyger-on-a-fresh-windows-installation) includes setup from a
  fresh installation for a Tyger SNRAware binding using a compatible deployment.

Extract the Desktop source ZIP and run `Setup-REDEEM-Desktop.cmd`. To try
generated input, install QA support and follow [the synthetic exercise](Synthetic/README.md).
The separate REDEEM-CORE source distribution remains at version 1.0.0.

REDEEM-authored source and documentation are available under the
[MIT License](LICENSE). See [third-party notices](THIRD-PARTY.md).
