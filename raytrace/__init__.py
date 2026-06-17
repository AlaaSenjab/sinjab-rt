"""
raytrace, a 100%-physics, ray-traced pseudophakic eye model for IOL power calculation.

Design rule: every numeric constant is declared in `constants.py` with provenance and an
`independently_measured` flag. Nothing here may be tuned to refractive outcomes.

Modules
-------
constants : provenance-tracked physical constants + no-fitting guard
analytic  : closed-form thin-lens vergence reference
paraxial  : general step-along vergence engine (refract / transfer)
eye_model : assemble an eye from biometry + population priors; solve IOL power / predict Rx
"""

from . import constants, analytic, paraxial  # noqa: F401

__all__ = ["constants", "analytic", "paraxial"]
