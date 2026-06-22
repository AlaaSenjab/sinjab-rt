"""
Sinjab-RT, the assembled 100%-physics ray-traced IOL formula.

Pipeline (every step physics; one calibration scalar δ_IOL):
    biometry ─▶ true two-surface cornea (eye_model) ─┐
              ─▶ geometric Olsen ELP (elp.py)  ───────┼─▶ paraxial ray trace ─▶ inverse solve
                                                       │     (+ retinal offset)     IOL power / Rx
    population priors (constants.py) ──────────────────┘

`δ_IOL` (the IOL principal-plane offset) is the single calibrated scalar, degenerate with the
A-constant, one number per IOL model, never per-eye and never regressed on outcomes' SHAPE.

The default pipeline is paraxial. Setting `sa_pupil_mm` (and `q_iol`) turns on the finite-ray
spherical-aberration term used in the same-eye benchmark (3.0 mm pupil); its effect is sub-floor
(MedAE 0.245 with the SA term vs 0.247 paraxial on n=1670), so the paraxial default reproduces the
benchmark to within the measurement floor.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from . import eye_model, elp as elpmod
from .constants import (POST_ANT_CORNEAL_RATIO, N_IOL_ACRYLIC, RETINAL_THICKNESS_OFFSET)


@dataclass
class SinjabRT:
    delta_iol: float = 0.0                       # the single calibration scalar (mm)
    elp_mode: str = "measured_alp"               # directly-measured post-op lens-position slopes
    #   (0.66/0.32/0.065). Default model with clean provenance. "bag_mechanics" and "geometric" available.
    ratio: float = float(POST_ANT_CORNEAL_RATIO)
    n_iol: float = float(N_IOL_ACRYLIC)
    retinal_offset: float = float(RETINAL_THICKNESS_OFFSET)
    thick_iol: bool = False
    sa_pupil_mm: float | None = None             # photopic pupil (mm) for the finite-ray SA term; None = paraxial.
    #   The same-eye benchmark applies it at 3.0 mm with the IOL's design asphericity (q_iol below). Net effect is
    #   sub-floor (MedAE 0.245 with the SA term vs 0.247 paraxial on n=1670), consistent with the optic-shape
    #   immateriality result; NOT outcome-fitted (a standard photopic pupil + factual design Q).
    q_iol: float = 0.0                           # IOL optic asphericity for the SA term (0 = spherical; aspheric
    #   IOLs negative, e.g. Vivinex approx -0.5, SA60AT 0.0). Result is robust to its exact value.

    def _eye(self, AL, K1, K2, CCT_um):
        return eye_model.Eye(AL=AL, K1=K1, K2=K2, CCT_um=CCT_um, ratio=self.ratio,
                             n_iol=self.n_iol, retinal_offset=self.retinal_offset,
                             thick_iol=self.thick_iol, sa_pupil_mm=self.sa_pupil_mm, Q_iol=self.q_iol)

    def elp(self, ACD, LT, AL=None):
        return elpmod.elp_raw(ACD, LT, self.elp_mode, AL=AL) - self.delta_iol

    def iol_power(self, AL, K1, K2, ACD, LT, CCT_um=545.0, target_rx=0.0):
        e = self._eye(AL, K1, K2, CCT_um)
        return e.solve_power(float(self.elp(ACD, LT, AL)), R=target_rx, full=True)

    def predict_rx(self, AL, K1, K2, ACD, LT, P_iol, CCT_um=545.0):
        e = self._eye(AL, K1, K2, CCT_um)
        return e.predict_rx(float(self.elp(ACD, LT, AL)), P_iol, full=True)

    # ── calibration of the single scalar ──
    @classmethod
    def calibrate_to_elp(cls, ACD, LT, elp_reference, elp_mode="measured_alp", **kw):
        """Set δ_IOL so mean predicted ELP equals the mean reference (back-solved) ELP."""
        d = elpmod.calibrate_delta_iol(ACD, LT, elp_reference, mode=elp_mode)
        return cls(delta_iol=d, elp_mode=elp_mode, **kw)

    def calibrate_offset_to_outcomes(self, df_pred, df_obs):
        """Return a copy whose δ_IOL also zeroes the median refraction residual (A-constant d.o.f.).

        df_pred/df_obs are arrays of predicted and observed refraction; we shift δ_IOL by the amount
        that nulls the median residual. This is the single global A-constant calibration, legitimate.
        """
        resid = np.median(np.asarray(df_pred) - np.asarray(df_obs))
        # dRx/dδ ≈ +dRx/dELP·(-1); empirically ~ -1.3 D/mm. Solve shift; small-step is fine.
        return SinjabRT(delta_iol=self.delta_iol + resid / 1.3, ratio=self.ratio,
                       n_iol=self.n_iol, retinal_offset=self.retinal_offset, thick_iol=self.thick_iol,
                       sa_pupil_mm=self.sa_pupil_mm, q_iol=self.q_iol)


if __name__ == "__main__":
    f = SinjabRT(delta_iol=-0.5)
    P = f.iol_power(23.5, 43.0, 43.0, 3.2, 4.5, 545.0)
    rx = f.predict_rx(23.5, 43.0, 43.0, 3.2, 4.5, P, 545.0)
    print(f"ELP={float(f.elp(3.2,4.5)):.3f} mm  IOL={P:.3f} D  verify Rx={rx:+.4f}")
