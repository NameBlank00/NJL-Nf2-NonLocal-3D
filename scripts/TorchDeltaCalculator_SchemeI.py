"""Scheme I calculators: one non-local form factor per quark leg.

Compatibility module. The implementation lives in TorchDeltaCalculator, where
every calculator takes ``scheme=1`` or ``scheme=2``; the two schemes differ
only in the vertex weight used in ``_kinematics``:

    scheme 2:  F(|relative momentum|)^2
    scheme 1:  F(|leg 1|) F(|leg 2|)

The ``*_schemeI`` names below are those calculators with ``scheme=1`` fixed,
so existing imports keep working; constructor arguments are identical to the
scheme-2 classes (see the TorchDeltaCalculator module docstring), except that
any ``scheme=`` passed is overridden with 1. Library only (no CLI).

Provided names:
    TorchPionCalculator_schemeI, TorchSigmaCalculator_schemeI,
    TorchPionSigmaCalculator_schemeI, TorchDiquarkCalculator_NJL_schemeI,
    TorchDiquarkDiscontinuityCalculator_schemeI
plus re-exports of the scheme-2 classes and helpers (form_factor,
gauss_legendre, gauss_legendre_panels, fast_fft_len, n_complex,
GAMMA_LORENTZ, G_PRINCIPAL). Used by torch_thermo_diquark
(Pion/Sigma/diquark_pressure_schemeI, diquarkExact_pressure_schemeI).

    from TorchDeltaCalculator_SchemeI import TorchPionCalculator_schemeI
    calc = TorchPionCalculator_schemeI(device="cuda", **point)

The pre-consolidation version of this file (with its own copies of every
calculator, the experimental "Lorentz" pion variants and a plotting/main
script) was removed from the repository.
"""
from TorchDeltaCalculator import (  # noqa: F401  (re-exported)
    GAMMA_LORENTZ,
    G_PRINCIPAL,
    TorchDiquarkCalculator_NJL,
    TorchDiquarkDiscontinuityCalculator,
    TorchPionCalculator,
    TorchPionSigmaCalculator,
    TorchSigmaCalculator,
    fast_fft_len,
    form_factor,
    gauss_legendre,
    gauss_legendre_panels,
    n_complex,
)


def _scheme_one(base):
    """Subclass of ``base`` whose constructor always uses scheme=1."""

    class SchemeOne(base):
        def __init__(self, *args, **kwargs):
            kwargs["scheme"] = 1
            super().__init__(*args, **kwargs)

    name = f"{base.__name__}_schemeI"
    SchemeOne.__name__ = SchemeOne.__qualname__ = name
    SchemeOne.__doc__ = (f"{base.__name__} with scheme=1 "
                         "(one form factor per quark leg).")
    return SchemeOne


TorchPionCalculator_schemeI = _scheme_one(TorchPionCalculator)
TorchSigmaCalculator_schemeI = _scheme_one(TorchSigmaCalculator)
TorchPionSigmaCalculator_schemeI = _scheme_one(TorchPionSigmaCalculator)
TorchDiquarkCalculator_NJL_schemeI = _scheme_one(TorchDiquarkCalculator_NJL)
TorchDiquarkDiscontinuityCalculator_schemeI = _scheme_one(TorchDiquarkDiscontinuityCalculator)
