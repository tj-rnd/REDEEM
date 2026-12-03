"""REDEEM's independently usable MRI CORE API.

Includes data contracts, centered unitary transforms, and zero-filled Cartesian
FFT/PF + POCS/BART CS reconstruction, optional MRD input and retrospective
undersampling and unfiltered measured-support FFT SNR calibration. Standalone SNRAware denoising uses an external Tyger worker.
Reconstructed-image MRD export is not implemented.
"""

from .contracts import (
    CartesianKSpace,
    DenoisingPair,
    ImageGeometry,
    ImageVolume,
    InputData,
    MethodSettings,
    NoiseMeasurements,
    ProcessingRequest,
    ProcessingResult,
    QCRecord,
)

from .reconstruction import centered_transform, reconstruct_fft, complete_pocs, reconstruct_pocs, BartRuntime, reconstruct_cs, reconstruct_pics
from .reconstruction import SshBartRuntime, maraca_runtime, maraca_config_path
from .reconstruction import ReconstructionStore
from .io import read_mrd, write_undersampled_mrd
from .sampling import cartesian_mask, undersample
from .analysis import residual_qc, BackgroundROI, background_statistics, select_background_roi, background_histograms
from .io.noise import read_noise_mrd
from .io.calibration import read_noise_calibration, read_associated_noise_calibration
from .normalization import NoiseCalibration, calibrate_noise, peripheral_noise, reconstruct_snr_fft, reconstruct_snr_pocs, snraware_noise, normalize_image, normalize_fft_image

from .execution import TygerRuntime
from .denoising import SshSnrawareRuntime, denoise_snraware_ssh, denoise_bm4d, denoise_snraware, load_snraware_result, snraware_request_identity

__version__ = "1.0.0"

__all__ = [
    "SshSnrawareRuntime", "denoise_snraware_ssh", "residual_qc", "denoise_bm4d",
    "TygerRuntime", "denoise_snraware", "load_snraware_result", "snraware_request_identity",
    "NoiseCalibration", "calibrate_noise", "peripheral_noise", "reconstruct_snr_fft", "reconstruct_snr_pocs", "snraware_noise", "read_noise_mrd", "read_noise_calibration", "read_associated_noise_calibration",
    "BackgroundROI", "background_statistics", "select_background_roi",
    "normalize_image", "normalize_fft_image",
    "background_histograms",
    "CartesianKSpace",
    "DenoisingPair",
    "ImageGeometry",
    "ImageVolume",
    "InputData",
    "MethodSettings",
    "NoiseMeasurements",
    "ProcessingRequest",
    "ProcessingResult",
    "QCRecord",
    "centered_transform",
    "reconstruct_fft",
    "complete_pocs",
    "reconstruct_pocs",
    "BartRuntime",
    "reconstruct_cs", "reconstruct_pics",
    "SshBartRuntime",
    "maraca_runtime",
    "maraca_config_path",
    "ReconstructionStore",
    "read_mrd",
    "cartesian_mask",
    "undersample",
    "write_undersampled_mrd",
]

