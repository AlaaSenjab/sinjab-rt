"""
raytrace: a ray-traced pseudophakic eye model for IOL power calculation.

Design rule: every numeric constant is declared in `constants.py` with provenance and an
`independently_measured` flag. Nothing here may be tuned to refractive outcomes. The exception is what the caller
supplies: the per-lens δ_IOL (outcome-derived by design; `formula.SinjabRT.calibrate` solves it) and any value
passed in place of a registered one (for example `SinjabRT(coeffs=...)` or `SinjabRT(optic=...)`), which the guard
does not check.

Modules
-------
constants : provenance-tracked physical constants + no-fitting guard
analytic  : closed-form thin-lens vergence reference (ground truth for the engine gate)
paraxial  : general step-along vergence engine (refract / transfer); reverse far-point Rx
eye_model : assemble an eye from biometry + population priors; solve IOL power / predict Rx
elp       : lens position from biometry (measured post-op lens-position regressions)
iol       : IOL optic designs (radii and thickness for a labelled power) and their surface powers
formula   : SinjabRT, the assembled formula, and its single per-lens calibration scalar δ_IOL
finite    : real-ray trace through conic surfaces (optional spherical-aberration term)
"""

from . import constants, analytic, paraxial  # noqa: F401

__all__ = ["constants", "analytic", "paraxial"]
