"""
Sinjab-RT: a paraxial ray-traced pseudophakic eye with one outcome-derived scalar per lens model.

Model:
- cornea: two surfaces, anterior radius 337.5/K_mean, posterior radius 0.843 × anterior, n 1.376, measured CCT;
- image plane D: the geometric length to the RPE recovered by inverting the biometer's AL conversion,
  0.9571·AL + 1.3033, with the photoreceptor plane 0.04 mm in front of it;
- IOL: thick, equi-biconvex, central thickness 0.189 + 0.025·max(P, 0) mm, n 1.55;
- placement: optic centre at 0.58761 + 0.65337·ACD + 0.32957·LT + 0.03856·AL − δ_IOL (measured post-op lens
  position, no refraction in the fit);
- refraction: far point at the spectacle plane (vertex 12 mm), plus 1/lane for a finite refraction lane (6 m in
  the calibration and lens-position cohorts); paraxial.

δ_IOL is the only quantity derived from refractive outcomes: one scalar per lens model, set by `calibrate` so the
median signed error (observed − predicted) on a calibration set is exactly zero. It plays the role of the
A-constant. Every other number comes from constants.py, where the no-outcome-fitting guard checks it, unless
you pass your own values (`coeffs`, a lens-position regression; `optic`, an IOL design; `media_dn`,
`axial_overread_mm`, `image_gap_mm`, `ratio`, `n_iol`), which the guard does not check.

Amended model A2: `SinjabRT.amended(lens)` is the amended model. It keeps the
anterior cornea, the vertex, the lane, the paraxial trace and δ, and changes the following, each with a value
that is not fitted to refraction: the plane D length is shortened by 0.09 mm (the phakic and the pseudophakic
reading of one eye differ by this much; which of them is in error is not established); the image plane is 0.07 mm in front of the RPE signal; the IOL is built under its label condition
(546.07 nm in 1.336) and the eye is traced at the wavelength in focus (570 nm); the optic is the lens model's own
(iol.py: manufacturer's data for the Vivinex and the SA60AT, otherwise the base optic with the material's index);
the optic centre is at 0.25612 + 0.65586·ACD + 0.32538·LT + 0.05088·AL − δ_IOL. The defaults of the class remain
the base model. A sixth change was registered with the amendment and withdrawn before any confirmatory test:
`cct_posterior` (posterior corneal radius = ratio × anterior − (CCT − 544 µm)). The corneas the ratio was measured
on support its slope only at ordinary thicknesses, and it was first seen as a trend in refraction residuals. It
remains an option for sensitivity analyses and is not part of `amended()`.

Options (sensitivity analyses, not the canonical model): `retinal_offset` (a constant offset instead of plane D),
`thick_iol=False`, `elp_mode` (see elp.py; "measured_alp" with iol_anchor="front" puts the thick optic's front
surface at the anterior-surface regression), `lane_m=None` (refraction at infinity), `sa_pupil_mm` (finite-ray
spherical aberration as an image-plane shift), `n_iol`.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np

from . import eye_model, elp as elpmod, iol as iolmod
from .constants import (POST_ANT_CORNEAL_RATIO, N_IOL_ACRYLIC, REFRACTION_LANE, AXIAL_OVERREAD,
                        INNER_SEGMENT_IMAGE_GAP)


def _check_biometry(**kw):
    bad = [k for k, v in kw.items() if not np.isfinite(v)]
    if bad:
        raise ValueError(f"missing or non-finite biometry: {', '.join(bad)}")


def _lane_term(lane_m):
    """Refraction added by a finite lane (D): a target at lane_m metres needs 1/lane_m more plus."""
    if lane_m is None:
        return 0.0
    if not lane_m > 0:
        raise ValueError(f"lane_m must be positive or None, got {lane_m!r}")
    return 1.0 / float(lane_m)


@dataclass(frozen=True)
class SinjabRT:
    delta_iol: float = 0.0                        # the single outcome-derived scalar (mm), one per lens model
    elp_mode: str = "measured_centre"             # canonical: optic-centre regression (thick IOL)
    ratio: float = float(POST_ANT_CORNEAL_RATIO)
    n_iol: float = float(N_IOL_ACRYLIC)
    retinal_offset: float | None = None           # None = plane D; a number = constant offset (mm)
    thick_iol: bool = True
    iol_anchor: str = "centre"                    # thick IOL: the ELP is the optic centre, or "front" surface
    lane_m: float | None = float(REFRACTION_LANE) # refraction lane (m); None = far point at infinity
    sa_pupil_mm: float | None = None              # None = paraxial (canonical)
    q_iol: float = 0.0                            # IOL asphericity, used only with sa_pupil_mm
    coeffs: elpmod.RegressionCoeffs | None = None # custom lens-position regression (elp.RegressionCoeffs) for the
    #   regression modes, for example a refit on another lens-position cohort; None = the registered constants.
    #   δ_IOL is degenerate with b0: calibrate δ_IOL with the same coeffs it will be used with.
    # amended model A2; the defaults are the base model, SinjabRT.amended() sets all of them
    axial_overread_mm: float = 0.0                # subtracted from the plane D length (mm)
    image_gap_mm: float | None = None             # image plane in front of the RPE signal (mm); None = 0.04
    chromatic: bool = False                       # label condition for the IOL, focus wavelength for the trace
    media_dn: tuple | None = None                 # (cornea, aqueous) index steps for `chromatic`; None = registered
    cct_posterior: bool = False                   # posterior corneal radius follows the corneal thickness
    optic: iolmod.IOLDesign | None = None         # the lens model's optic (iol.design); None = the base optic

    def __post_init__(self):
        if self.elp_mode not in elpmod.MODES:
            raise ValueError(f"unknown elp_mode {self.elp_mode!r}; expected one of {elpmod.MODES}")
        if self.iol_anchor not in ("centre", "front"):
            raise ValueError(f"iol_anchor must be 'centre' or 'front', got {self.iol_anchor!r}")
        if self.coeffs is not None:
            if self.elp_mode not in elpmod.COEFFS:
                raise ValueError(f"coeffs apply only to the regression modes {tuple(elpmod.COEFFS)}")
            if not isinstance(self.coeffs, elpmod.RegressionCoeffs):
                raise ValueError("coeffs must be an elp.RegressionCoeffs(b0=..., b_ACD=..., b_LT=..., b_AL=...); "
                                "for a mapping use elp.as_regression_coeffs(mapping)")
        _lane_term(self.lane_m)
        eye_model.check_options(retinal_offset=self.retinal_offset, thick_iol=self.thick_iol,
                                sa_pupil_mm=self.sa_pupil_mm, n_iol=self.n_iol,
                                axial_overread_mm=self.axial_overread_mm, image_gap_mm=self.image_gap_mm,
                                chromatic=self.chromatic, media_dn=self.media_dn,
                                cct_posterior=self.cct_posterior, optic=self.optic)

    @classmethod
    def amended(cls, lens=None, **kw):
        """The amended model A2 for a lens model.

        lens: a key of iol.DESIGNS ("vivinex", "sa60at", "acrysof", "tecnis", "envista", "silicone"), an
        iol.IOLDesign, or None for a lens of unknown material (the base optic at index 1.55). Keyword arguments
        override single terms (sensitivity analyses; `cct_posterior=True` applies the withdrawn corneal-thickness
        rule). δ_IOL must be calibrated for the model it is used with."""
        if "optic" in kw:
            raise ValueError("pass the lens model as the first argument of amended(), not as optic=")
        base = dict(elp_mode="measured_centre_a2", axial_overread_mm=float(AXIAL_OVERREAD),
                    image_gap_mm=float(INNER_SEGMENT_IMAGE_GAP), chromatic=True, optic=iolmod.design(lens))
        base.update(kw)
        return cls(**base)

    def _eye(self, AL, K1, K2, CCT_um):
        return eye_model.Eye(AL=AL, K1=K1, K2=K2, CCT_um=CCT_um, ratio=self.ratio, n_iol=self.n_iol,
                             retinal_offset=self.retinal_offset, thick_iol=self.thick_iol,
                             iol_anchor=self.iol_anchor, sa_pupil_mm=self.sa_pupil_mm, Q_iol=self.q_iol,
                             axial_overread_mm=self.axial_overread_mm, image_gap_mm=self.image_gap_mm,
                             chromatic=self.chromatic, media_dn=self.media_dn,
                             cct_posterior=self.cct_posterior, optic=self.optic)

    def elp(self, ACD, LT, AL):
        """Lens position (mm) after δ_IOL: the optic centre (thick IOL, iol_anchor "centre"), the front surface
        (iol_anchor "front") or the principal plane (thin IOL). The canonical pairings are "measured_centre" with
        the centre anchor and "measured_alp" with the front anchor or a thin IOL."""
        return elpmod.elp_raw(ACD, LT, self.elp_mode, coeffs=self.coeffs, AL=AL) - self.delta_iol

    def with_delta(self, delta_iol):
        return replace(self, delta_iol=float(delta_iol))

    def iol_power(self, AL, K1, K2, ACD, LT, CCT_um, target_rx=0.0):
        """IOL power (D) for a target refraction as measured at the lane (target_rx, D)."""
        _check_biometry(AL=AL, K1=K1, K2=K2, ACD=ACD, LT=LT, CCT_um=CCT_um, target_rx=target_rx)
        e = self._eye(AL, K1, K2, CCT_um)
        return e.solve_power(float(self.elp(ACD, LT, AL)), R=target_rx - _lane_term(self.lane_m), full=True)

    def predict_rx(self, AL, K1, K2, ACD, LT, P_iol, CCT_um):
        """Predicted refraction (D) at the lane for an implanted power P_iol."""
        _check_biometry(AL=AL, K1=K1, K2=K2, ACD=ACD, LT=LT, P_iol=P_iol, CCT_um=CCT_um)
        e = self._eye(AL, K1, K2, CCT_um)
        return e.predict_rx(float(self.elp(ACD, LT, AL)), P_iol, full=True) + _lane_term(self.lane_m)

    def predict_many(self, AL, K1, K2, ACD, LT, P_iol, CCT_um):
        """predict_rx over arrays of eyes (all inputs the same length)."""
        cols = [np.atleast_1d(np.asarray(v, float)) for v in (AL, K1, K2, ACD, LT, P_iol, CCT_um)]
        if len({len(c) for c in cols}) != 1:
            raise ValueError(f"inputs have different lengths: {[len(c) for c in cols]}")
        return np.array([self.predict_rx(*row) for row in zip(*cols)])

    # ── the single outcome-derived scalar ──
    def calibrate(self, AL, K1, K2, ACD, LT, P_iol, CCT_um, observed, xtol=1e-9):
        """A copy whose δ_IOL makes the median of (observed − predicted) exactly zero on these eyes.

        Pass the eyes of ONE lens model. The predictions include every term this instance scores with
        (lane, spherical aberration), so the zero holds for the predictions that are scored. If the implanted
        powers do not all share one sign, the median error need not be monotone in δ: the window is then
        scanned on a 0.01 mm grid and an error is raised unless exactly one zero is found."""
        def pred(d):
            return self.with_delta(d).predict_many(AL, K1, K2, ACD, LT, P_iol, CCT_um)
        P = np.atleast_1d(np.asarray(P_iol, float))
        obs = np.atleast_1d(np.asarray(observed, float))
        if obs.shape != P.shape:
            raise ValueError(f"observed has shape {obs.shape}, the eyes {P.shape}")
        if not np.all(np.isfinite(obs)):
            raise ValueError("observed refractions must be finite")
        same_sign = bool((P > 0).all() or (P < 0).all())
        return self.with_delta(solve_delta(pred, obs, stat="median", xtol=xtol,
                                           scan_step=None if same_sign else _SCAN_STEP_MM))

    @classmethod
    def calibrate_to_elp(cls, ACD, LT, elp_reference, elp_mode="measured_centre", AL=None, **kw):
        """δ_IOL so the mean model ELP equals the mean of a reference ELP set (not the formula's calibration)."""
        d = elpmod.calibrate_delta_iol(ACD, LT, elp_reference, mode=elp_mode, coeffs=kw.get("coeffs"), AL=AL)
        return cls(delta_iol=d, elp_mode=elp_mode, **kw)


_SCAN_STEP_MM = 0.01      # grid for the uniqueness scan when implanted powers have mixed signs


def solve_delta(predict, observed, stat="median", bracket=(-1.0, 1.0), xtol=1e-9, limits=(-3.0, 3.0),
                scan_step=None):
    """The δ_IOL (mm) at which the median (or mean) of observed − predict(δ) is zero, for ONE lens model.

    When every implanted power has the same sign, every prediction moves the same way with δ (ELP = raw − δ),
    so the aggregate error is monotone and the root unique; the bracket widens 0.5 mm at a time until it holds
    a sign change. With `scan_step` (mm) the whole window is scanned on that grid first and an error is raised
    unless exactly one sign change is found (use it when powers have mixed signs; two zeros closer than one step
    are not seen). If no root lies inside `limits` (near-zero
    implanted powers barely respond to lens position) it raises, rather than return a clamped value.
    """
    from scipy.optimize import brentq
    obs = np.asarray(observed, float)
    agg = np.nanmedian if stat == "median" else np.nanmean
    f = lambda d: float(agg(obs - np.asarray(predict(d), float)))
    if scan_step:
        grid = np.arange(limits[0], limits[1] + scan_step / 2.0, scan_step)
        vals = np.array([f(d) for d in grid])
        ch = np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]
        zeros = grid[vals == 0]
        nz = len(ch) + len(zeros)
        if nz == 0:
            raise ValueError(f"solve_delta: no zero of the {stat} error for δ in {limits} mm "
                             f"(scanned on a {scan_step} mm grid)")
        if nz > 1:
            raise ValueError(f"solve_delta: {nz} zeros of the {stat} error for δ in {limits} mm "
                             f"(scanned on a {scan_step} mm grid); δ is not unique")
        if len(zeros):
            return float(zeros[0])
        return float(brentq(f, grid[ch[0]], grid[ch[0] + 1], xtol=xtol))
    lo, hi = bracket
    flo, fhi = f(lo), f(hi)
    while flo * fhi > 0:
        if abs(flo) < abs(fhi):
            if lo <= limits[0]:
                break
            hi, fhi = lo, flo
            lo = max(lo - 0.5, limits[0])
            flo = f(lo)
        else:
            if hi >= limits[1]:
                break
            lo, flo = hi, fhi
            hi = min(hi + 0.5, limits[1])
            fhi = f(hi)
    if flo * fhi > 0:
        raise ValueError(f"solve_delta: no zero of the {stat} error for δ in {limits} mm")
    return float(brentq(f, lo, hi, xtol=xtol))


if __name__ == "__main__":
    f = SinjabRT(delta_iol=0.0)
    P = f.iol_power(23.5, 43.0, 43.0, 3.2, 4.5, 545.0)
    rx = f.predict_rx(23.5, 43.0, 43.0, 3.2, 4.5, P, 545.0)
    print(f"ELP={float(f.elp(3.2, 4.5, 23.5)):.3f} mm  IOL={P:.3f} D  verify Rx={rx:+.2e}")
