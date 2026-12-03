"""Canonical B0 validation/correction and independent coupled gradient correction.

B0 processing uses the canonical EMInput contract; gradient encoding is separate.
"""
from .contracts import (
    EM_CONVENTION,
    FOURIER_CONVENTION,
    OffResonanceMap,
    CartesianEMEncoding,
    EMInput,
)
from .validation import EMValidationIssue, EMValidationReport, validate_em_input

__all__ = ["EM_CONVENTION", "FOURIER_CONVENTION", "OffResonanceMap", "CartesianEMEncoding",
           "EMInput", "EMValidationIssue", "EMValidationReport", "validate_em_input"]

from .gradient import (
    GradientEncoding, GradientProfile, GradientChannel, GradientCorrectionResult,
    correct_gradient_distortion, map_gradient_coordinates,
)

__all__ += ["GradientEncoding", "GradientProfile", "GradientChannel", "GradientCorrectionResult", "correct_gradient_distortion", "map_gradient_coordinates"]

from .b0 import (B0CorrectionResult, correct_b0_distortion, register_b0_field,
                 b0_processing_identity, B0_PROCESSING_IDENTITY, B0_LEGACY_DESKTOP_IDENTITIES)
__all__ += ["B0CorrectionResult", "correct_b0_distortion", "register_b0_field",
            "b0_processing_identity", "B0_PROCESSING_IDENTITY", "B0_LEGACY_DESKTOP_IDENTITIES"]
