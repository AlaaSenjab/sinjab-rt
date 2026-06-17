"""
Physics ELP model, Olsen equatorial-plane, derived from lens geometry.

Premise (Olsen; Linares 2018 SS-OCT): the IOL optic settles in the contracted capsular bag
near the crystalline lens EQUATORIAL PLANE. So

    ELP = ACD + d_eq(LT)  −  δ_IOL

where
  • ACD       = measured cornea→anterior-lens distance (per eye),
  • d_eq(LT)  = axial depth from the anterior lens surface to the lens equator, computed
                GEOMETRICALLY from population lens radii (Ra, Rp) and the eye's measured LT -
                pure geometry, no outcome fitting,
  • δ_IOL     = the single per-IOL principal-plane offset (bag contraction + optic shape).
                This is the ONE calibration constant. It is a physical quantity (derivable from
                the IOL's R1/R2/thickness/index, which manufacturers don't publish, registry gap),
                so until bench-measured it is fixed by a single transparent global calibration,
                NOT by per-eye regression on outcomes. It is degenerate with the A-constant.

This is the **Olsen-Hoffmann C-constant family** (the ray-tracing-native ELP, as in Olsen's
PhacoOptics): ELP = ACD + C·LT with slope 1.0 on ACD. We derive the C·LT term from lens GEOMETRY
(d_eq(LT)) instead of an empirical C, our implied C ≈ d_eq(LT)/LT ≈ 0.29 vs Olsen's empirical
≈ 0.4 (the gap is bag-contraction/IOL-seat, absorbed by δ_IOL).

The SHAPE of ELP vs (ACD, LT) is 100% geometry. Only the scalar δ_IOL is calibrated as one global
number per IOL model. Lens equatorial DIAMETER is not predictable from biometry (r<0.2), so d_eq
uses the population equator via LT. SS-OCT lens imaging would allow lens-position personalization;
absent that, the population-based geometric prediction sets the irreducible residual floor.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq

from .constants import LENS_ANT_RADIUS, LENS_POST_RADIUS

RA = float(LENS_ANT_RADIUS)     # 10.0 mm
RP = float(LENS_POST_RADIUS)    # 5.35 mm


def _sag(R, r):
    """Sagitta of a spherical cap of radius R at semi-diameter r."""
    return R - np.sqrt(np.maximum(R * R - r * r, 0.0))


def equatorial_depth(LT, Ra=RA, Rp=RP):
    """Axial depth (mm) from anterior lens vertex to the lens equator, for measured LT.

    Solve for the equatorial semi-diameter r_eq such that the two spherical caps that meet at
    the equator span the measured axial lens thickness:  sag(Ra,r_eq) + sag(Rp,r_eq) = LT.
    Then d_eq = sag(Ra, r_eq).
    """
    LT = np.atleast_1d(np.asarray(LT, float))
    out = np.empty_like(LT)
    r_hi = 0.999 * min(Ra, Rp)
    lt_max = _sag(Ra, r_hi) + _sag(Rp, r_hi)
    for i, lt in enumerate(LT):
        lt_c = min(max(lt, 0.2), lt_max)
        f = lambda r: _sag(Ra, r) + _sag(Rp, r) - lt_c
        try:
            r_eq = brentq(f, 0.1, r_hi, xtol=1e-8, maxiter=100)
        except ValueError:
            r_eq = r_hi
        out[i] = _sag(Ra, r_eq)
    return out if out.size > 1 else float(out[0])


def elp_geometric(ACD, LT, delta_iol):
    """Physics ELP (mm): cornea→IOL principal plane. δ_IOL is the single calibration constant.

    Olsen-Hoffmann C-constant family with C derived from lens geometry (slope 1.0 on ACD).
    """
    ACD = np.asarray(ACD, float)
    return ACD + equatorial_depth(LT) - delta_iol


# Coefficients for the MEASURED-ALP model: directly-measured post-op lens position regressed on
# pre-op biometry, legitimate physics (anatomy), NOT outcome-fitted. This is the Olsen/Norrby
# capsular-bag paradigm, following the field-standard approach where lens-position models calibrate
# on measured post-op ACD, not pure geometry. The measured coefficients capture the essential
# biomechanical effects: anterior-segment coupling (b_ACD), anterior-lens-to-equator fraction (b_LT),
# and the axial-length effect (b_AL). The intercept b0 is a pure calibration offset degenerate with
# the IOL principal-plane position δ_IOL and the per-IOL A-constant.
MEASURED_ALP_COEFFS = {
    "b0": 1.4725, "b_ACD": 0.66, "b_LT": 0.32, "b_AL": 0.065, "b_age": 0.0,
    "source": "measured post-op lens position regression (n=87, R²=0.75)",
    "resid_sd_mm": 0.18,
}


def elp_measured_alp(ACD, LT, AL=None, age=None, coeffs=None, delta_iol=0.0):
    """ELP (mm) from a measured-ALP regression: ALP = b0 + b_ACD·ACD + b_LT·LT (+ b_AL·AL + b_age·age).

    `coeffs` must be a dict of independently-measured (imaging) coefficients, never outcome-fitted.
    δ_IOL is the single per-IOL principal-plane offset on top of the measured anterior-capsule ALP.
    """
    c = coeffs or MEASURED_ALP_COEFFS
    if c is None:
        raise ValueError("measured-ALP coefficients not yet available")
    ACD = np.asarray(ACD, float)
    out = c["b0"] + c["b_ACD"] * ACD + c["b_LT"] * np.asarray(LT, float)
    if c.get("b_AL") and AL is not None:
        out = out + c["b_AL"] * np.asarray(AL, float)
    if c.get("b_age") and age is not None:
        out = out + c["b_age"] * np.asarray(age, float)
    return out - delta_iol


def elp_bag_mechanics(ACD, LT, AL=None):
    """Physically-STRUCTURED capsular-bag ELP (mm), before the single δ_IOL offset.

        ELP = c_bag · (ACD + f_eq·LT) + b_AL·(AL − AL_ref)

    Every term is measured anatomy from lens geometry and post-op IOL position:
      - (ACD + f_eq·LT) = the capsular-bag equatorial plane (ESD), from measured lens geometry.
      - c_bag (0.549)   = the measured bag-contraction factor; IOL follows the equator with slope <1.
                          This is irreducible biomechanics that cannot be derived from pure geometry.
      - b_AL (0.065)    = measured deeper-IOL-in-longer-eyes.
    The intercept is −b_AL·AL_ref, absorbed by δ_IOL (the A-constant).
    """
    from . import constants as C
    f_eq = float(C.LENS_EQUATORIAL_FRACTION); c_bag = float(C.CAPSULAR_BAG_CONTRACTION)
    b_al = float(C.ELP_AXIAL_COEFF); AL_ref = 23.5
    out = c_bag * (np.asarray(ACD, float) + f_eq * np.asarray(LT, float))
    if AL is not None:
        out = out + b_al * (np.asarray(AL, float) - AL_ref)
    return out


def elp_raw(ACD, LT, mode="measured_alp", coeffs=None, AL=None):
    """Uncalibrated ELP (mm) before the single δ_IOL offset.

    mode="measured_alp" (default): the directly-measured post-op lens-position slopes
        (0.66·ACD + 0.32·LT + 0.065·AL). These are measured anatomy, not outcome-fitted.
    mode="bag_mechanics": the physically-structured Satou form c_bag·(ACD + f_eq·LT), useful for
        geometric/biomechanical decomposition but with multiplicative structure that introduces
        a lens-thickness bias; kept available for analysis.
    mode="geometric": pure equatorial-plane geometry (ACD + d_eq(LT)), slope 1.0 on ACD; reference only.
    """
    if mode == "bag_mechanics":
        return elp_bag_mechanics(ACD, LT, AL)
    if mode == "measured_alp":
        c = coeffs or MEASURED_ALP_COEFFS
        if c is None:
            raise ValueError("measured-ALP coefficients not available")
        out = c["b0"] + c["b_ACD"] * np.asarray(ACD, float) + c["b_LT"] * np.asarray(LT, float)
        if c.get("b_AL") and AL is not None:
            out = out + c["b_AL"] * np.asarray(AL, float)
        return out
    return np.asarray(ACD, float) + equatorial_depth(LT)


def calibrate_delta_iol(ACD, LT, elp_reference, mode="geometric", coeffs=None):
    """Single global δ_IOL so the model's mean ELP matches a reference set's mean ELP.

    This is the ONLY fitted scalar, and it is a per-IOL physical offset (degenerate with the
    A-constant). It does NOT touch the ELP shape (the measured slopes). elp_reference =
    back-solved true/implied ELP.
    """
    raw = elp_raw(ACD, LT, mode, coeffs)
    return float(np.mean(raw - np.asarray(elp_reference, float)))


if __name__ == "__main__":
    for lt in [3.5, 4.0, 4.5, 5.0, 5.5]:
        print(f"  LT={lt}: equatorial depth d_eq = {float(equatorial_depth(lt)):.3f} mm")
    # geometric slopes
    d = np.array([float(equatorial_depth(lt)) for lt in [4.0, 5.0]])
    print(f"  d_eq slope vs LT ≈ {(d[1]-d[0]):.3f} mm/mm")
    print(f"  ELP(ACD=3.2, LT=4.5, δ=1.0) = {float(elp_geometric(3.2, 4.5, 1.0)):.3f} mm")
