"""
raytrace: a ray-traced pseudophakic eye model for IOL power calculation.

Design rule: every numeric constant is declared in `constants.py` with provenance and an
`independently_measured` flag. Nothing here is tuned to refractive outcomes except the one lens-position
offset per lens model (δ_IOL, the A-constant equivalent), which `formula.SinjabRT.calibrate` solves.

Modules
-------
constants : provenance-tracked physical constants + no-fitting guard
analytic  : closed-form thin-lens vergence reference (ground truth for the engine gate)
paraxial  : general step-along vergence engine (refract / transfer); reverse far-point Rx
eye_model : assemble an eye from biometry + population priors; solve IOL power / predict Rx
elp       : lens position from biometry (measured post-op lens-position regressions)
formula   : SinjabRT, the assembled formula, and its single per-lens calibration scalar δ_IOL
finite    : real-ray trace through conic surfaces (optional spherical-aberration term)
"""

from . import constants, analytic, paraxial  # noqa: F401

__all__ = ["constants", "analytic", "paraxial"]
