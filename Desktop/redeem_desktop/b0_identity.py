"""Fingerprint compatibility for the Desktop B0-to-CORE migration."""

from redeem.em import B0_LEGACY_DESKTOP_IDENTITIES

from .denoising import _key


# Bump the relevant revision when a Desktop adapter changes its numerical request
# semantics or result arrays. CORE identities separately track numerical processing.
B0_ADAPTER_IDENTITY = "redeem-desktop-b0-adapter-v1"
GRADIENT_ADAPTER_IDENTITY = "redeem-desktop-gradient-adapter-v1"

# DEV-20261201-001 release. The CORE allowlist must also recognize the B0 pair.
_LEGACY_GRADIENT_ADAPTER = "30475cfbb2b2beb7f238fd4ab930186e5e785ff6e8af2bd8c93530601e22938c"
_LEGACY_B0 = {
    "adapter_sha256": "98c90af204e6873d0e5f7729731ac3599260f6a3fc55e0b29df0a36b29b9306d",
    "engine_sha256": "9f74540181f6ea2fe44537dde6fa9cd1af93ca2a448f87f96a1a3f2022bb5ee4",
}

# Canonical CORE B0 identities verified against that release, including the source
# digests and NumPy 1.26.4 / SciPy 1.13.1. Recheck parity before extending this gate.
_VERIFIED_CORE_B0_KEYS = frozenset({
    "dc5658fafaeaf3e53ff4b3e6820e960c3e45541ccc4a5155323d1b89740d18b4",  # Reviewed DEV-20261201-002 B0 migration.
    "e36893a4d5337633b0678ecdc77101fb613696eefd131e47e8fa7def2de5bf31",  # DEV-20261201-011 MRD2 additions leave centered_transform unchanged.
})


def _has_released_b0_equivalent(identity):
    return (
        isinstance(identity, dict)
        and _key(identity) in _VERIFIED_CORE_B0_KEYS
        and _LEGACY_B0 in B0_LEGACY_DESKTOP_IDENTITIES
    )


def legacy_em_request(request):
    """Derive the exact DEV-20261201-001 request for the same scientific input."""
    adapter = request.get("adapter")
    mode = request.get("mode")
    if adapter == B0_ADAPTER_IDENTITY and "mode" not in request:
        if _has_released_b0_equivalent(request.get("engine")):
            return {**request, "adapter": _LEGACY_B0["adapter_sha256"], "engine": _LEGACY_B0["engine_sha256"]}
    elif adapter == GRADIENT_ADAPTER_IDENTITY:
        if mode == "Gradient":
            return {**request, "adapter": _LEGACY_GRADIENT_ADAPTER}
        if (mode == "B0 then gradient" and request.get("b0_gap_policy") == "zero_off_resonance"
                and _has_released_b0_equivalent(request.get("b0_engine"))):
            return {**request, "adapter": _LEGACY_GRADIENT_ADAPTER,
                    "b0_engine": [_LEGACY_B0["adapter_sha256"], _LEGACY_B0["engine_sha256"]]}
    return None

