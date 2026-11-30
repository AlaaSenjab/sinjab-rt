"""
Lens position: where the IOL sits, from pre-operative biometry.

Canonical: mode "measured_centre". The optic centre of the thick IOL lies at

    ELP = b0 + b_ACD·ACD + b_LT·LT + b_AL·AL − δ_IOL

with (b0, b_ACD, b_LT, b_AL) = (0.58761, 0.65337, 0.32957, 0.03856), the ordinary least-squares fit of the
MEASURED post-operative optic-centre depth (CASIA2 anterior-surface depth plus half the central thickness) on
ACD, LT and AL in 87 eyes (Langenbucher, figshare 22736687). No refraction enters the fit; residual SD 0.1445 mm.
These slopes are measured anatomy (the Olsen/Norrby capsular-bag paradigm), not outcome-fitted, and not pure
first-principles geometry either: the ACD slope below 1 captures the bag contraction.

δ_IOL is one scalar per lens model, set so the median signed refraction error on a calibration set is zero
(formula.SinjabRT.calibrate). It is the only outcome-derived quantity in the formula, the A-constant
equivalent, and it is degenerate with b0.

Amended model A2: mode "measured_centre_a2" is the same regression with the manufacturer's Vivinex centre
thickness in the target (the 87 eyes carry that lens): (0.25612, 0.65586, 0.32538, 0.05088), residual SD 0.1453 mm.

Other modes are kept for sensitivity analyses:
- "measured_alp": the same regression on the IOL ANTERIOR-SURFACE depth (front placement; slopes 0.66272, 0.31880,
  0.06480, intercept −0.37449);
- "bag_mechanics": the Satou form c_bag·(ACD + f_eq·LT) + b_AL·(AL − AL_ref);
- "geometric": the equatorial plane from population lens radii (ACD + d_eq(LT)), slope 1 on ACD; reference only.
An unknown mode raises ValueError. Every mode needs AL except "geometric".
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq

from . import constants as C

RA = float(C.LENS_ANT_RADIUS)     # 10.0 mm
RP = float(C.LENS_POST_RADIUS)    # 5.35 mm

# Root-finding window for the equatorial semi-diameter (numerical method, not physics).
_R_MIN_MM = 0.1                   # smallest semi-diameter searched
_R_MAX_FRAC = 0.999               # largest, as a fraction of the smaller lens radius
_LT_MIN_MM = 0.2                  # lens thickness floor for the solve

MODES = ("measured_centre", "measured_centre_a2", "measured_alp", "bag_mechanics", "geometric")


def _sag(R, r):
    """Sagitta of a spherical cap of radius R at semi-diameter r."""
    return R - np.sqrt(np.maximum(R * R - r * r, 0.0))


def equatorial_depth(LT, Ra=RA, Rp=RP):
    """Axial depth (mm) from the anterior lens vertex to the lens equator, for measured LT.

    Solves sag(Ra, r_eq) + sag(Rp, r_eq) = LT for the equatorial semi-diameter, then d_eq = sag(Ra, r_eq).
    """
    LT = np.atleast_1d(np.asarray(LT, float))
    out = np.empty_like(LT)
    r_hi = _R_MAX_FRAC * min(Ra, Rp)
    lt_max = _sag(Ra, r_hi) + _sag(Rp, r_hi)
    for i, lt in enumerate(LT):
        lt_c = min(max(lt, _LT_MIN_MM), lt_max)
        f = lambda r: _sag(Ra, r) + _sag(Rp, r) - lt_c
        try:
            r_eq = brentq(f, _R_MIN_MM, r_hi, xtol=1e-8, maxiter=100)
        except ValueError:
            r_eq = r_hi
        out[i] = _sag(Ra, r_eq)
    return out if out.size > 1 else float(out[0])


def elp_geometric(ACD, LT, delta_iol):
    """Equatorial-plane ELP (mm): ACD + d_eq(LT) − δ_IOL (slope 1 on ACD). Reference only."""
    return np.asarray(ACD, float) + equatorial_depth(LT) - delta_iol


@dataclass(frozen=True)
class RegressionCoeffs:
    """A lens-position regression b0 + b_ACD·ACD + b_LT·LT + b_AL·AL (mm; b_AL = 0 for none), for use as
    SinjabRT(coeffs=...). Immutable and hashable; every value must be a finite number.

    The target depends on the mode: "measured_centre" predicts the optic-centre depth from the anterior corneal
    surface (the measured anterior-surface depth of the IOL plus half its central thickness, the engine's
    0.189 + 0.025·max(P, 0) mm); "measured_centre_a2" the same with half the lens model's own centre thickness
    (iol.IOLDesign.thickness_mm); "measured_alp" predicts the anterior-surface depth. ACD is measured from the
    corneal epithelium and AL is the biometer's displayed axial length. Fit it on MEASURED post-operative lens
    positions: a regression fitted to positions back-solved from refraction is outcome-fitted, and the
    no-outcome-fitting guard, which checks the registered constants only, cannot see it."""
    b0: float
    b_ACD: float
    b_LT: float
    b_AL: float

    def __post_init__(self):
        for name, v in (("b0", self.b0), ("b_ACD", self.b_ACD), ("b_LT", self.b_LT), ("b_AL", self.b_AL)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"RegressionCoeffs.{name} must be a finite number, got {v!r}")


def _coeffs(b0, ba, bl, bal, source):
    return {"b0": float(b0), "b_ACD": float(ba), "b_LT": float(bl), "b_AL": float(bal), "source": source}


# Every coefficient comes from the registry (constants.py); assert_regression_coeffs_registered checks it.
MEASURED_CENTRE_COEFFS = _coeffs(C.ELP_CENTRE_INTERCEPT, C.ELP_CENTRE_ACD_COEFF, C.ELP_CENTRE_LT_COEFF,
                                 C.ELP_CENTRE_AL_COEFF,
                                 "measured post-op optic-centre depth, Casia2 figshare 22736687 (n=87)")
MEASURED_ALP_COEFFS = _coeffs(C.ELP_FRONT_INTERCEPT, C.ELP_ACD_COEFF, C.ELP_LT_COEFF, C.ELP_AXIAL_COEFF,
                              "measured post-op anterior-surface depth, Casia2 figshare 22736687 (n=87)")
MEASURED_CENTRE_A2_COEFFS = _coeffs(C.ELP_CENTRE_A2_INTERCEPT, C.ELP_CENTRE_A2_ACD_COEFF, C.ELP_CENTRE_A2_LT_COEFF,
                                    C.ELP_CENTRE_A2_AL_COEFF,
                                    "measured post-op optic-centre depth with the manufacturer's Vivinex thickness, "
                                    "Casia2 figshare 22736687 (n=87)")
COEFFS = {"measured_centre": MEASURED_CENTRE_COEFFS, "measured_centre_a2": MEASURED_CENTRE_A2_COEFFS,
          "measured_alp": MEASURED_ALP_COEFFS}


def _need_al(AL, mode):
    if AL is None:
        raise ValueError(f"ELP mode {mode!r} needs AL")
    return np.asarray(AL, float)


_COEFF_KEYS = {"b0", "b_ACD", "b_LT", "b_AL"}


def as_regression_coeffs(coeffs):
    """A RegressionCoeffs from a RegressionCoeffs or from a mapping with exactly the keys b0, b_ACD, b_LT, b_AL
    (plus an optional "source"); the values are validated either way."""
    if isinstance(coeffs, RegressionCoeffs):
        return coeffs
    extra = set(coeffs) - _COEFF_KEYS - {"source"}
    if _COEFF_KEYS - set(coeffs) or extra:
        raise ValueError(f"coeffs needs keys {sorted(_COEFF_KEYS)}; missing {sorted(_COEFF_KEYS - set(coeffs))}, "
                         f"unsupported {sorted(extra)}")
    return RegressionCoeffs(coeffs["b0"], coeffs["b_ACD"], coeffs["b_LT"], coeffs["b_AL"])


def elp_regression(ACD, LT, AL, coeffs):
    """b0 + b_ACD·ACD + b_LT·LT + b_AL·AL (mm), before δ_IOL, for a RegressionCoeffs or a mapping with exactly
    these four numeric keys (plus an optional "source"); set b_AL to 0 for a regression without AL."""
    c = as_regression_coeffs(coeffs)
    return (c.b0 + c.b_ACD * np.asarray(ACD, float) + c.b_LT * np.asarray(LT, float)
            + c.b_AL * _need_al(AL, "regression"))


def elp_measured_alp(ACD, LT, AL=None, coeffs=None, delta_iol=0.0):
    """Front-placement ELP (mm): the anterior-surface regression minus δ_IOL."""
    return elp_regression(ACD, LT, _need_al(AL, "measured_alp"),
                          MEASURED_ALP_COEFFS if coeffs is None else coeffs) - delta_iol


def elp_bag_mechanics(ACD, LT, AL):
    """Satou capsular-bag form c_bag·(ACD + f_eq·LT) + b_AL·(AL − AL_ref), before δ_IOL (analysis only).

    Its multiplicative structure under-weights LT (0.178 vs the measured 0.32), leaving a lens-thickness bias.
    """
    f_eq = float(C.LENS_EQUATORIAL_FRACTION)
    c_bag = float(C.CAPSULAR_BAG_CONTRACTION)
    AL = _need_al(AL, "bag_mechanics")
    return (c_bag * (np.asarray(ACD, float) + f_eq * np.asarray(LT, float))
            + float(C.ELP_AXIAL_COEFF) * (AL - float(C.ELP_AL_REF)))


def elp_raw(ACD, LT, mode="measured_centre", coeffs=None, AL=None):
    """Uncalibrated ELP (mm) before the single δ_IOL offset. See the module docstring for the modes. `coeffs`
    (None = the registered constants) applies to the regression modes only and raises with any other mode."""
    if mode in COEFFS:
        return elp_regression(ACD, LT, _need_al(AL, mode), COEFFS[mode] if coeffs is None else coeffs)
    if coeffs is not None:
        raise ValueError(f"coeffs apply only to the regression modes {tuple(COEFFS)}, not {mode!r}")
    if mode == "bag_mechanics":
        return elp_bag_mechanics(ACD, LT, AL)
    if mode == "geometric":
        return np.asarray(ACD, float) + equatorial_depth(LT)
    raise ValueError(f"unknown ELP mode {mode!r}; expected one of {MODES}")


def calibrate_delta_iol(ACD, LT, elp_reference, mode="measured_centre", coeffs=None, AL=None):
    """δ_IOL (mm) that makes the mean model ELP equal the mean of a reference ELP set (for example ELPs
    back-solved from outcomes). Not the formula's calibration, which zeroes the median refraction error
    (formula.SinjabRT.calibrate)."""
    raw = elp_raw(ACD, LT, mode, coeffs, AL=AL)
    return float(np.mean(raw - np.asarray(elp_reference, float)))


if __name__ == "__main__":
    for lt in [3.5, 4.0, 4.5, 5.0, 5.5]:
        print(f"  LT={lt}: equatorial depth d_eq = {float(equatorial_depth(lt)):.3f} mm")
    for m in MODES:
        print(f"  {m:16s} ELP(ACD 3.2, LT 4.5, AL 23.5) = {float(elp_raw(3.2, 4.5, m, AL=23.5)):.4f} mm")
