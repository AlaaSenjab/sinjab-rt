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

The amended model A2 adds six options, all off by default (the defaults are the base model):
`axial_overread_mm` (subtracted from the plane D length), `image_gap_mm` (image plane in front of the RPE signal),
`chromatic` (the IOL is built under its label condition, 546.07 nm in 1.336, and the eye is traced at the
wavelength in focus, 570 nm), `media_dn` (other index steps for that trace), `cct_posterior` (posterior corneal radius = ratio × anterior − (CCT − 544 µm)) and
`optic` (an iol.IOLDesign: the lens model's own radii and thickness).
"""
from __future__ import annotations
import warnings
from dataclasses import dataclass
import numpy as np

from . import paraxial
from .iol import IOLDesign, generic as _generic_optic
from .iol import thickness_law_mm as _iol_thickness_mm                    # the base thickness law
from .iol import equibiconvex_surface_power as _equibiconvex_surface_power  # noqa: F401  (re-exported)
from .constants import (N_CORNEA, N_AQUEOUS, N_VITREOUS, N_IOL_ACRYLIC, N_KERATOMETRIC,
                        POST_ANT_CORNEAL_RATIO, Q_CORNEA_ANT, HAIGIS_AL_SLOPE, HAIGIS_AL_INTERCEPT,
                        RPE_IMAGE_GAP, DN_CORNEA_FOCUS, DN_AQUEOUS_FOCUS, CCT_RATIO_REFERENCE)

_KERATOMETRIC_CONST = (float(N_KERATOMETRIC) - 1.0) * 1000.0   # 337.5
_SA_RAYS = 16                                                    # rays per meridian for the SA term


def image_offset_D(AL, gap_mm=None):
    """Plane D: the retinal_offset (mm, subtracted from AL) that puts the image plane `gap_mm` in front of the
    geometric RPE length 0.9571·AL + 1.3033 (the inverse of the biometer's ultrasound-compatible conversion).
    Works on scalars and arrays."""
    g = float(RPE_IMAGE_GAP) if gap_mm is None else float(gap_mm)
    AL = np.asarray(AL, float)
    out = AL - (float(HAIGIS_AL_SLOPE) * AL + float(HAIGIS_AL_INTERCEPT) - g)
    return float(out) if out.ndim == 0 else out


def check_options(*, retinal_offset, thick_iol, sa_pupil_mm, n_iol, axial_overread_mm, image_gap_mm, chromatic,
                  media_dn, cct_posterior, optic):
    """Refuse option values and combinations that have no defined meaning (ValueError)."""
    def number(name, v, low=None):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) \
                or not np.isfinite(v):
            raise ValueError(f"{name} must be a finite number, got {v!r}")
        if low is not None and v < low:
            raise ValueError(f"{name} must not be below {low}, got {v!r}")
    number("n_iol", n_iol)
    if not n_iol > float(N_AQUEOUS):
        raise ValueError(f"n_iol must exceed the index of the aqueous ({float(N_AQUEOUS)}), got {n_iol!r}")
    number("axial_overread_mm", axial_overread_mm)        # a per-eye form may be slightly negative
    if image_gap_mm is not None:
        number("image_gap_mm", image_gap_mm, 0.0)
    for name, v in (("chromatic", chromatic), ("cct_posterior", cct_posterior)):
        if not isinstance(v, (bool, np.bool_)):
            raise ValueError(f"{name} must be True or False, got {v!r}")
    gap_set = image_gap_mm is not None and image_gap_mm != float(RPE_IMAGE_GAP)
    a2 = (axial_overread_mm != 0.0 or gap_set or chromatic or cct_posterior or optic is not None)
    if optic is not None and not isinstance(optic, IOLDesign):
        raise ValueError("optic must be an iol.IOLDesign (see iol.design) or None")
    if retinal_offset is not None and (axial_overread_mm != 0.0 or image_gap_mm is not None):
        raise ValueError("axial_overread_mm and image_gap_mm describe plane D; they cannot be combined with a "
                         "constant retinal_offset")
    if media_dn is not None:
        if not chromatic:
            raise ValueError("media_dn applies to a chromatic trace only")
        if not isinstance(media_dn, tuple) or len(media_dn) != 2:
            raise ValueError("media_dn must be a tuple of two numbers (cornea, aqueous)")
        for v in media_dn:
            number("media_dn", v)
    if optic is not None and n_iol != float(N_IOL_ACRYLIC):
        raise ValueError("n_iol and optic both given: the optic carries its own index")
    if chromatic and optic is None and n_iol != float(N_IOL_ACRYLIC):
        raise ValueError("a chromatic trace with a custom n_iol needs an iol.IOLDesign (the dispersion step "
                         "belongs to the material)")
    if a2 and not thick_iol:
        raise ValueError("the options of the amended model need the thick IOL")
    if a2 and sa_pupil_mm:
        raise ValueError("the finite-ray spherical-aberration term is available for the base model only")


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
    # amended model A2; the defaults below are the base model
    axial_overread_mm: float = 0.0             # subtracted from the plane D length (cornea to RPE)
    image_gap_mm: float | None = None          # image plane in front of the RPE signal; None = 0.04 mm (base model)
    chromatic: bool = False                    # IOL built at its label condition, eye traced at the focus wavelength
    media_dn: tuple | None = None              # (cornea, aqueous) index steps of a chromatic trace; None = registered
    cct_posterior: bool = False                # posterior corneal radius follows the corneal thickness
    optic: IOLDesign | None = None             # None = equi-biconvex optic of index n_iol (base model)

    def __post_init__(self):
        check_options(retinal_offset=self.retinal_offset, thick_iol=self.thick_iol, sa_pupil_mm=self.sa_pupil_mm,
                      n_iol=self.n_iol, axial_overread_mm=self.axial_overread_mm, image_gap_mm=self.image_gap_mm,
                      chromatic=self.chromatic, media_dn=self.media_dn, cct_posterior=self.cct_posterior,
                      optic=self.optic)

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
        if self.retinal_offset is not None:
            return float(self.retinal_offset)
        return image_offset_D(self.AL, self.image_gap_mm) + float(self.axial_overread_mm)

    @property
    def R_post_mm(self) -> float:
        """Posterior corneal radius (mm): ratio × anterior, and with `cct_posterior` minus the excess of the
        corneal thickness over the mean thickness of the corneas the ratio was measured on (a linearised rule; see constants.py)."""
        r = self.ratio * self.R_ant_mm
        if self.cct_posterior:
            r = r - (self.CCT_um - float(CCT_RATIO_REFERENCE)) / 1000.0
        return r

    def _indices(self):
        """(cornea, aqueous, vitreous) indices of the trace: the label-wavelength values, or with `chromatic`
        those values plus the dispersion step to the wavelength in focus."""
        if not self.chromatic:
            return self.n_cornea, self.n_aqueous, self.n_vitreous
        dc, da = ((float(DN_CORNEA_FOCUS), float(DN_AQUEOUS_FOCUS)) if self.media_dn is None
                  else (float(self.media_dn[0]), float(self.media_dn[1])))
        return self.n_cornea + dc, self.n_aqueous + da, self.n_vitreous + da

    def _cornea_elements(self):
        """True two-surface cornea: [refract ant, transfer CCT, refract post]."""
        n_c, n_aq, _ = self._indices()
        R_ant_m = self.R_ant_mm / 1000.0
        R_post_m = self.R_post_mm / 1000.0
        P_ant = (n_c - 1.0) / R_ant_m              # air → cornea
        P_post = (n_aq - n_c) / R_post_m           # cornea → aqueous
        return [("refract", P_ant), ("transfer", n_c, self.CCT_mm), ("refract", P_post)]

    def _design(self) -> IOLDesign:
        """The optic traced: the given design, or the base equi-biconvex optic of index n_iol."""
        return self.optic if self.optic is not None else _generic_optic(self.n_iol)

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
        _, n_aq, n_vit = self._indices()
        CCT_mm = self.CCT_mm
        img = self.AL - self.offset_mm + dz_mm

        if not self.thick_iol:
            def model(P):
                els = cornea + [("transfer", n_aq, ELP - CCT_mm), ("refract", P)]
                return els, n_vit, img - ELP
            return model

        design, chromatic = self._design(), self.chromatic

        def model(P):
            F1, F2, t, n_iol = design.surface_powers(P, n_aq, chromatic)
            front = self._front(ELP, t)
            els = cornea + [
                ("transfer", n_aq, front - CCT_mm),
                ("refract", F1),
                ("transfer", n_iol, t),
                ("refract", F2),
            ]
            return els, n_vit, img - (front + t)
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
