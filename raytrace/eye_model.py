"""
Assemble a pseudophakic eye from biometry + population priors, and expose `model(P_iol)`
callables for the paraxial solvers.

Two configurations
-------------------
- `thin_model(ELP)`  : single thin cornea of power K, single ocular index, thin IOL. This is
  the Gaussian thin-lens eye; matches the analytic closed form exactly.
- `full_model(ELP)`  : true two-surface cornea (anterior radius from keratometry, posterior from
  ratio times anterior, real corneal index and CCT), optional thick equi-biconvex IOL, optional
  retinal-thickness offset. This is the full physics model.

Conventions: distances mm, powers/vergences D, CCT μm. ELP = corneal anterior vertex → IOL
principal plane (mm). Anterior corneal radius recovered from keratometry as R = 337.5 / Kavg
(337.5 = (n_keratometric − 1) × 1000); the keratometric index is used ONLY for this inversion.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from . import paraxial
from .constants import (N_AIR, N_CORNEA, N_AQUEOUS, N_VITREOUS, N_IOL_ACRYLIC,
                        POST_ANT_CORNEAL_RATIO)

_KERATOMETRIC_CONST = 337.5   # = (1.3375 - 1) * 1000


def _iol_thickness_mm(P_iol: float) -> float:
    """IOL central thickness (mm) vs power. Khng 2022 in-vivo OCT: t ≈ 0.025·P + 0.30 (geometry)."""
    return 0.30 + 0.025 * max(P_iol, 0.0)


def _equibiconvex_surface_power(P_total: float, t_mm: float, n_iol: float):
    """Decompose a thick equi-biconvex IOL total power into its (equal) surface powers.

    P_total = 2p − (t/n)·p²  with symmetric surrounding media (aqueous=vitreous). Returns p (D).
    """
    k = (t_mm / 1000.0) / n_iol
    if k < 1e-12 or P_total < 1e-9:
        return P_total / 2.0
    disc = 1.0 - k * P_total
    if disc < 0:
        disc = 0.0
    return (1.0 - np.sqrt(disc)) / k


@dataclass
class Eye:
    AL: float
    K1: float
    K2: float
    ACD: float = np.nan
    LT: float = np.nan
    CCT_um: float = 545.0
    # configuration (all physical; no outcome-fitted parameters)
    ratio: float = float(POST_ANT_CORNEAL_RATIO)
    n_cornea: float = float(N_CORNEA)
    n_aqueous: float = float(N_AQUEOUS)
    n_vitreous: float = float(N_VITREOUS)
    n_iol: float = float(N_IOL_ACRYLIC)
    thick_iol: bool = False
    retinal_offset: float = 0.0      # mm subtracted from AL for the photoreceptor plane
    # finite-ray spherical-aberration correction (real refraction = pupil-weighted best focus, not paraxial)
    sa_pupil_mm: float | None = None  # photopic pupil for the SA correction; None = paraxial only
    Q_cornea: float = -0.26           # anterior corneal asphericity (Dubbelman, measured population)
    Q_iol: float = 0.0                # IOL optic asphericity (0 = spherical; aspheric IOLs are negative)

    # ── derived corneal geometry ──
    @property
    def Kavg(self) -> float:
        return (self.K1 + self.K2) / 2.0

    @property
    def R_ant_mm(self) -> float:
        return _KERATOMETRIC_CONST / self.Kavg

    @property
    def CCT_mm(self) -> float:
        return self.CCT_um / 1000.0

    def _cornea_elements(self):
        """True two-surface cornea: [refract ant, transfer CCT, refract post]."""
        R_ant_m = self.R_ant_mm / 1000.0
        R_post_m = (self.ratio * self.R_ant_mm) / 1000.0
        P_ant = (self.n_cornea - 1.0) / R_ant_m              # air → cornea
        P_post = (self.n_aqueous - self.n_cornea) / R_post_m  # cornea → aqueous
        return [("refract", P_ant), ("transfer", self.n_cornea, self.CCT_mm), ("refract", P_post)]

    # ── models ──
    def thin_model(self, ELP: float):
        """Gaussian thin-lens eye (analytic-equivalent)."""
        n = self.n_aqueous
        AL = self.AL
        return lambda P: ([("refract", self.Kavg), ("transfer", n, ELP), ("refract", P)],
                          n, AL - ELP)

    def full_model(self, ELP: float):
        """Two-surface cornea (+ optional thick IOL, retinal offset)."""
        cornea = self._cornea_elements()
        n_aq, n_iol = self.n_aqueous, self.n_iol
        CCT_mm, AL, off = self.CCT_mm, self.AL, self.retinal_offset

        if not self.thick_iol:
            def model(P):
                els = cornea + [("transfer", n_aq, ELP - CCT_mm), ("refract", P)]
                return els, self.n_vitreous, AL - off - ELP
            return model

        def model(P):
            t = _iol_thickness_mm(P)
            p = _equibiconvex_surface_power(P, t, n_iol)
            els = cornea + [
                ("transfer", n_aq, ELP - t / 2.0 - CCT_mm),
                ("refract", p),
                ("transfer", n_iol, t),
                ("refract", p),
            ]
            return els, self.n_vitreous, AL - off - (ELP + t / 2.0)
        return model

    def _model(self, ELP, full):
        return self.full_model(ELP) if full else self.thin_model(ELP)

    # ── convenience API ──
    def solve_power(self, ELP, R=0.0, full=True):
        return paraxial.solve_iol_power(self._model(ELP, full), R=R)

    def predict_rx(self, ELP, P_iol, full=True):
        rx = paraxial.predict_refraction(self._model(ELP, full), P_iol)
        if self.sa_pupil_mm:
            rx = rx - self._sa_shift(ELP, P_iol)
        return rx

    def _sa_shift(self, ELP, P_iol):
        """Finite-ray spherical-aberration shift (D): the eye focuses at the pupil-weighted best focus,
        which is more myopic than the paraxial focus by this amount (positive ocular SA). Pure physics:
        conic cornea (measured Q) plus IOL asphericity traced with real rays. Subtracted from the
        paraxial refraction to account for the circle of least confusion under finite aperture."""
        from . import finite
        surf = finite.cornea_iol_surfaces(self.Kavg, self.CCT_um, ELP, P_iol, self.AL, ratio=self.ratio,
                                          Q_cornea=self.Q_cornea, n_cornea=self.n_cornea,
                                          n_aqueous=self.n_aqueous, n_iol=self.n_iol, Q_iol=self.Q_iol)
        fs = finite.focus_shift_diopters(surf, self.n_vitreous, pupil_mm=self.sa_pupil_mm, n_rays=16)
        if fs is None or abs(fs["best_vs_paraxial_shift_D"]) >= 1.5:   # ignore rare finite-ray outliers
            return 0.0
        return float(fs["best_vs_paraxial_shift_D"])

    def back_solve_elp(self, P_implanted, R_measured, full=True, bracket=(1.0, 8.0)):
        return paraxial.back_solve_elp(lambda e: self._model(e, full),
                                       P_implanted, R_measured, bracket=bracket)


if __name__ == "__main__":
    from . import analytic
    e = Eye(AL=23.5, K1=43.0, K2=43.0, ACD=3.2, LT=4.5, CCT_um=545)
    ELP = 5.0
    P_thin = e.solve_power(ELP, full=False)
    P_ana = float(analytic.thin_lens_iol_power(e.AL, e.Kavg, ELP, n=e.n_aqueous))
    P_full = e.solve_power(ELP, full=True)
    P_full_thick = Eye(AL=23.5, K1=43, K2=43, CCT_um=545, thick_iol=True).solve_power(ELP)
    print(f"thin engine  P={P_thin:.6f}  analytic P={P_ana:.6f}  Δ={abs(P_thin-P_ana):.2e}")
    print(f"full cornea  P={P_full:.4f}  (thin-IOL)")
    print(f"full cornea  P={P_full_thick:.4f}  (thick-IOL)")
    print(f"full−thin    Δ={P_full-P_thin:+.4f} D  (true 2-surface cornea vs keratometric)")
