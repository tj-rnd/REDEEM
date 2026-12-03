"""GUI-free resource profile storage and offline semantic validation.

Saved configured choices can explicitly construct existing CORE runtimes.
Importing/reading/selecting never connects or submits jobs. Explicit check_access
returns local diagnostics; execution-tested readiness remains separate.
"""

from .validation import ProfileValidationError, validate_profile, validate_profiles
from .storage import ProfileConflictError, ProfileSnapshot, ProfileStore, default_profile_path

__all__ = [
    'ProfileValidationError', 'ProfileConflictError', 'ProfileSnapshot',
    'ProfileStore', 'default_profile_path', 'validate_profile', 'validate_profiles',
]

from .resolution import ConfiguredResource, configured_resources, configured_store
__all__ += ["ConfiguredResource", "configured_resources", "configured_store"]

from .access import (
    AccessCheck, AccessReport, AccessReportStore, check_access, check_connectivity,
    connection_choices, connection_fingerprint,
)
__all__ += ['AccessCheck', 'AccessReport', 'AccessReportStore', 'check_access',
            'check_connectivity', 'connection_choices', 'connection_fingerprint']
