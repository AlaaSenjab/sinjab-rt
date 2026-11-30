"""
Assemble a pseudophakic eye from biometry + population priors, and expose `model(P_iol)`
callables for the paraxial solvers.

Two configurations
-------------------
- `thin_model(ELP)`  : single thin cornea of power K, single ocular index, thin IOL. This is
  the Gaussian thin-lens eye; it must reproduce analytic.thin_lens_iol_power exactly (run_all.py).
- `full_model(ELP)`  : true TWO-SURFACE cornea (anterior radius from keratometry, posterior =
  ratio × anterior, real corneal index and CCT), a thick equi-biconvex IOL (default) or a thin IOL, and the
  image plane (plane D by default).

Conventions: distances mm, powers/vergences D, CCT μm. Thick IOL (default): ELP = corneal anterior vertex to
the OPTIC CENTRE (iol_anchor "centre", default) or to the front surface (iol_anchor "front"). Thin IOL: ELP = the plane of the lens's coincident principal planes. The canonical formula
pairs the thick IOL with the optic-centre regression (elp mode "measured_centre"); other pairings are
sensitivity analyses. Anterior corneal radius = (n_keratometric − 1)·1000 / K_mean (a device convention used
only for this inversion).

Image plane. `retinal_offset` (mm) is subtracted from the displayed AL. None (default) selects plane D: the
geometric length to the RPE recovered by inverting the biometer's AL conversion, 0.9571·AL + 1.3033, with the
photoreceptor plane 0.04 mm in front of it. A number gives a constant offset instead.

Predicted refraction is the far-point refraction at the spectacle plane (vertex 12 mm). The refraction-lane term
belongs to the formula (formula.SinjabRT), not to the eye.
"""
from __future__ import annotations
import warnings
from dataclasses import dataclass
import numpy as np

from . import paraxial
from .constants import (N_CORNEA, N_AQUEOUS, N_VITREOUS, N_IOL_ACRYLIC, N_KERATOMETRIC,
                        POST_ANT_CORNEAL_RATIO, Q_CORNEA_ANT, HAIGIS_AL_SLOPE, HAIGIS_AL_INTERCEPT,
                        RPE_IMAGE_GAP, IOL_THICKNESS_INTERCEPT, IOL_THICKNESS_SLOPE)

_KERATOMETRIC_CONST = (float(N_KERATOMETRIC) - 1.0) * 1000.0   # 337.5
_SA_RAYS = 16                                                    # rays per meridian for the SA term


def _iol_thickness_mm(P_iol: float) -> float:
    """IOL central thickness (mm) vs labelled power: t = 0.189 + 0.025·P (Barzanouni 2022, AS-OCT in vivo,
    SA60AT, +11 to +35 D; extrapolated outside that range). Minus lenses keep the 0 D value."""
    return float(IOL_THICKNESS_INTERCEPT) + float(IOL_THICKNESS_SLOPE) * max(P_iol, 0.0)


def _equibiconvex_surface_power(P_total: float, t_mm: float, n_iol: float):
    """Decompose a thick equi-biconvex IOL total power into its (equal) surface powers.

    P_total = 2p − (t/n)·p²  with symmetric surrounding media (aqueous=vitreous). Returns p (D).
    """
    k = (t_mm / 1000.0) / n_iol
    if k < 1e-12 or abs(P_total) < 1e-9:          # thin limit or a plano optic
        return P_total / 2.0
    disc = 1.0 - k * P_total
    if disc < 0:
        disc = 0.0
    return (1.0 - np.sqrt(disc)) / k


def image_offset_D(AL, gap_mm=None):
    """Plane D: the retinal_offset (mm, subtracted from AL) that puts the image plane `gap_mm` in front of the
    geometric RPE length 0.9571·AL + 1.3033 (the inverse of the biometer's ultrasound-compatible conversion).
    Works on scalars and arrays."""
    g = float(RPE_IMAGE_GAP) if gap_mm is None else float(gap_mm)
    AL = np.asarray(AL, float)
    out = AL - (float(HAIGIS_AL_SLOPE) * AL + float(HAIGIS_AL_INTERCEPT) - g)
    return float(out) if out.ndim == 0 else out


@dataclass
class Eye:
    AL: float
    K1: float
    K2: float
    ACD: float = np.nan
    LT: float = np.nan
    CCT_um: float = np.nan                     # required by the two-surface cornea (full_model)
    # configuration (all physical; no outcome-fitted parameters)
    ratio: float = float(POST_ANT_CORNEAL_RATIO)
    n_cornea: float = float(N_CORNEA)
    n_aqueous: float = float(N_AQUEOUS)
    n_vitreous: float = float(N_VITREOUS)
    n_iol: float = float(N_IOL_ACRYLIC)
    thick_iol: bool = True
    iol_anchor: str = "centre"                 # thick IOL: ELP locates the optic "centre" or the "front" surface
    retinal_offset: float | None = None        # None = plane D (per eye); a number = constant offset (mm)
    # finite-ray spherical aberration: the image plane moves to the pupil-weighted best focus
    sa_pupil_mm: float | None = None           # None = paraxial only (the default and the canonical model)
    Q_cornea: float = float(Q_CORNEA_ANT)      # anterior corneal asphericity (Kiely 1982 population mean)
    Q_iol: float = 0.0                         # IOL optic asphericity (0 = spherical)

    # ── derived geometry ──
    @property
    def Kavg(self) -> float:
        return (self.K1 + self.K2) / 2.0

    @property
    def R_ant_mm(self) -> float:
        return _KERATOMETRIC_CONST / self.Kavg

    @property
    def CCT_mm(self) -> float:
        if not np.isfinite(self.CCT_um):
            raise ValueError("Eye.CCT_um is required for the two-surface cornea")
        if self.CCT_um < 100:
            raise ValueError(f"Eye.CCT_um is in micrometres (got {self.CCT_um})")
        return self.CCT_um / 1000.0

    @property
    def offset_mm(self) -> float:
        """Distance (mm) from the displayed AL back to the image plane (positive = in front of it)."""
        return image_offset_D(self.AL) if self.retinal_offset is None else float(self.retinal_offset)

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

    def full_model(self, ELP: float, dz_mm: float = 0.0):
        """Two-surface cornea, thick (default) or thin IOL, image plane at AL − offset + dz_mm.

        dz_mm moves the image plane back (the spherical-aberration best-focus shift; 0 = paraxial)."""
        cornea = self._cornea_elements()
        n_aq, n_iol = self.n_aqueous, self.n_iol
        CCT_mm = self.CCT_mm
        img = self.AL - self.offset_mm + dz_mm

        if not self.thick_iol:
            def model(P):
                els = cornea + [("transfer", n_aq, ELP - CCT_mm), ("refract", P)]
                return els, self.n_vitreous, img - ELP
            return model

        def model(P):
            t = _iol_thickness_mm(P)
            p = _equibiconvex_surface_power(P, t, n_iol)
            front = self._front(ELP, t)
            els = cornea + [
                ("transfer", n_aq, front - CCT_mm),
                ("refract", p),
                ("transfer", n_iol, t),
                ("refract", p),
            ]
            return els, self.n_vitreous, img - (front + t)
        return model

    def _front(self, ELP, t):
        """Front-surface depth (mm) of a thick IOL of central thickness t placed at ELP."""
        if self.iol_anchor == "centre":
            return ELP - t / 2.0
        if self.iol_anchor == "front":
            return ELP
        raise ValueError(f"iol_anchor must be 'centre' or 'front', got {self.iol_anchor!r}")

    def _model(self, ELP, full, dz_mm=0.0):
        return self.full_model(ELP, dz_mm) if full else self.thin_model(ELP)

    # ── spherical aberration (optional) ──
    def sa_shift_mm(self, ELP, P_iol) -> float:
        """Best-focus shift dz (mm, + = in front of the paraxial focus) from a finite-ray trace of the conic
        cornea and the equi-biconvex IOL placed as in the paraxial model, for rays parallel to the axis. The image
        plane is moved back by dz and the paraxial far-point solve then gives the refraction; the shift is
        computed for parallel light and reused at the far-point vergence, an approximation that is small for
        ordinary refractions. A failed trace warns and returns 0."""
        from . import finite
        centre = self._front(ELP, _iol_thickness_mm(P_iol)) + _iol_thickness_mm(P_iol) / 2.0
        surf = finite.cornea_iol_surfaces(self.Kavg, self.CCT_um, centre, P_iol, self.AL, ratio=self.ratio,
                                          Q_cornea=self.Q_cornea, n_cornea=self.n_cornea,
                                          n_aqueous=self.n_aqueous, n_iol=self.n_iol, Q_iol=self.Q_iol)
        fs = finite.focus_shift_diopters(surf, self.n_vitreous, pupil_mm=self.sa_pupil_mm, n_rays=_SA_RAYS)
        if fs is None or not (np.isfinite(fs["best_focus_z"]) and np.isfinite(fs["paraxial_focus_z"])):
            warnings.warn(f"finite-ray trace failed (AL {self.AL}, ELP {ELP}, P {P_iol}); SA term set to 0")
            return 0.0
        return float(fs["paraxial_focus_z"] - fs["best_focus_z"])

    # ── convenience API (every solver sees the same model, SA included when set) ──
    def solve_power(self, ELP, R=0.0, full=True):
        P = paraxial.solve_iol_power(self._model(ELP, full), R=R)
        if self.sa_pupil_mm and full:
            for _ in range(3):                       # fixed point: the shift depends on the power
                P = paraxial.solve_iol_power(self._model(ELP, full, self.sa_shift_mm(ELP, P)), R=R)
        return P

    def predict_rx(self, ELP, P_iol, full=True):
        dz = self.sa_shift_mm(ELP, P_iol) if (self.sa_pupil_mm and full) else 0.0
        return paraxial.predict_refraction(self._model(ELP, full, dz), P_iol)

    def back_solve_elp(self, P_implanted, R_measured, full=True, bracket=(1.0, 8.0)):
        if self.sa_pupil_mm and full:
            from scipy.optimize import brentq
            try:
                return brentq(lambda e: self.predict_rx(e, P_implanted, full) - R_measured, *bracket, xtol=1e-8)
            except ValueError:
                return np.nan                    # as the paraxial back-solve: no ELP in the bracket
        return paraxial.back_solve_elp(lambda e: self._model(e, full),
                                       P_implanted, R_measured, bracket=bracket)


if __name__ == "__main__":
    from . import analytic
    e = Eye(AL=23.5, K1=43.0, K2=43.0, ACD=3.2, LT=4.5, CCT_um=545)
    ELP = 5.0
    P_thin = e.solve_power(ELP, full=False)
    P_ana = float(analytic.thin_lens_iol_power(e.AL, e.Kavg, ELP, n=e.n_aqueous))
    P_full = e.solve_power(ELP, full=True)
    print(f"thin engine  P={P_thin:.6f}  analytic P={P_ana:.6f}  Δ={abs(P_thin-P_ana):.2e}")
    print(f"full cornea, thick IOL, plane D  P={P_full:.4f}  (offset {e.offset_mm:+.4f} mm)")
