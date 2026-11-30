"""
IOL optics: the shape of an optic for a labelled power, and its surface powers at the wavelength traced.

An IOL is labelled with its paraxial power at 546.07 nm in a medium of index 1.336 (ISO 11979-2). A design gives,
for a labelled power P, the two surface powers under that label condition and the central thickness; the radii
are then fixed, and `surface_powers` re-expresses them at the indices of the trace.

Shapes
- "equibiconvex": equal surface powers, central thickness 0.189 + 0.025·max(P, 0) mm (the base optic; used for
  every lens without published design data);
- "vivinex": Hoya Vivinex. The manufacturer's radii and centre thickness at 10, 20 and 30 D (Nakajima 2016,
  Table 3). Between them the anterior share of the surface power is interpolated linearly in power and held
  constant outside 10 to 30 D; the thickness is interpolated linearly and continued with the end slopes;
- "sa60at": Alcon AcrySof SA60AT. Posterior radius by power band from the manufacturer's cutting chart (Olsen,
  US 9,750,602); the anterior surface follows from the labelled power; thickness from the in vivo law.

Nothing here is fitted to refraction: every number is a registered constant (constants.py). An IOLDesign built by
the caller with its own index is the caller's responsibility: the no-outcome-fitting guard checks the registered
designs only.

A banded shape ("sa60at") makes the predicted refraction step at each band edge (0.06 to 0.23 D). Predictions for an
implanted catalogue power are unaffected; the power for a target refraction (SinjabRT.iol_power) is then not unique
near a band edge, and near 30 D some targets have no solution, which raises.
"""
from __future__ import annotations
import math
from dataclasses import dataclass

from . import constants as C

SHAPES = ("equibiconvex", "vivinex", "sa60at")
_N_LABEL_MEDIUM = float(C.N_AQUEOUS)             # the label medium (ISO 11979-2: 1.336)


def thickness_law_mm(P_iol: float) -> float:
    """IOL central thickness (mm) vs labelled power: t = 0.189 + 0.025·P (Barzanouni 2022, AS-OCT in vivo,
    SA60AT, +11 to +35 D; extrapolated outside that range). Minus lenses keep the 0 D value."""
    return float(C.IOL_THICKNESS_INTERCEPT) + float(C.IOL_THICKNESS_SLOPE) * max(P_iol, 0.0)


def equibiconvex_surface_power(P_total: float, t_mm: float, n_iol: float):
    """Decompose a thick equi-biconvex IOL total power into its (equal) surface powers.

    P_total = 2p − (t/n)·p²  with symmetric surrounding media (aqueous=vitreous). Returns p (D).
    """
    k = (t_mm / 1000.0) / n_iol
    if k < 1e-12 or abs(P_total) < 1e-9:          # thin limit or a plano optic
        return P_total / 2.0
    disc = 1.0 - k * P_total
    if disc < 0:
        disc = 0.0
    return (1.0 - math.sqrt(disc)) / k


# ── Hoya Vivinex: the manufacturer's three design points ──────────────────────────────────────────────
_VIV_P = (float(C.VIVINEX_POWER_1), float(C.VIVINEX_POWER_2), float(C.VIVINEX_POWER_3))
_VIV_RA = (float(C.VIVINEX_RA_1), float(C.VIVINEX_RA_2), float(C.VIVINEX_RA_3))
_VIV_RP = (float(C.VIVINEX_RP_1), float(C.VIVINEX_RP_2), float(C.VIVINEX_RP_3))
_VIV_T = (float(C.VIVINEX_T_1), float(C.VIVINEX_T_2), float(C.VIVINEX_T_3))
# anterior share of the surface power, (1/Ra)/(1/Ra + 1/Rp) = Rp/(Ra + Rp): geometry only
_VIV_SHARE = tuple(rp / (ra + rp) for ra, rp in zip(_VIV_RA, _VIV_RP))


def _piecewise(P, xs, ys, extend):
    """Linear interpolation through three points; outside them the end slopes continue (extend) or the end
    values hold."""
    lo, mid, hi = xs
    if not extend:
        P = min(max(P, lo), hi)
    if P <= mid:
        return ys[0] + (ys[1] - ys[0]) / (mid - lo) * (P - lo)
    return ys[1] + (ys[2] - ys[1]) / (hi - mid) * (P - mid)


def vivinex_thickness_mm(P_iol: float) -> float:
    """Vivinex centre thickness (mm): the manufacturer's values at 10, 20 and 30 D, linear between them and
    continued with the end slopes."""
    return _piecewise(float(P_iol), _VIV_P, _VIV_T, extend=True)


def _vivinex(P, n):
    t = vivinex_thickness_mm(P)
    s = _piecewise(P, _VIV_P, _VIV_SHARE, extend=False)
    k = (t / 1000.0) / n * s * (1.0 - s)          # P = S − k·S², S the sum of the two surface powers
    if k < 1e-12 or abs(P) < 1e-9:
        S = P
    else:
        S = (1.0 - math.sqrt(max(1.0 - 4 * k * P, 0.0))) / (2.0 * k)
    return s * S, (1.0 - s) * S, t


# ── Alcon AcrySof SA60AT: posterior radius by power band ──────────────────────────────────────────────
def sa60at_posterior_radius_mm(P_iol: float) -> float:
    """SA60AT posterior radius (mm) for a labelled power, from the manufacturer's cutting chart. The chart lists
    bands of catalogue powers (6.0 to 9.5, 10.0 to 15.5, 16.0 to 25.0, 25.5 to 30.0 and 31.0 to 40.0 D). A power
    between two bands is not a catalogue power; it takes the band below it. Powers outside 6 to 40 D take the
    nearest band."""
    if P_iol < float(C.SA60AT_BAND_START_2):
        return float(C.SA60AT_RP_BAND_1)
    if P_iol < float(C.SA60AT_BAND_START_3):
        return float(C.SA60AT_RP_BAND_2)
    if P_iol < float(C.SA60AT_BAND_START_4):
        return float(C.SA60AT_RP_BAND_3)
    if P_iol < float(C.SA60AT_BAND_START_5):
        return float(C.SA60AT_RP_BAND_4)
    return float(C.SA60AT_RP_BAND_3)


def _sa60at(P, n):
    t = thickness_law_mm(P)
    F2 = (n - _N_LABEL_MEDIUM) / sa60at_posterior_radius_mm(P) * 1000.0
    F1 = (P - F2) / (1.0 - (t / 1000.0) / n * F2)
    return F1, F2, t


def _equibiconvex(P, n):
    t = thickness_law_mm(P)
    p = equibiconvex_surface_power(P, t, n)
    return p, p, t


_BUILDERS = {"equibiconvex": _equibiconvex, "vivinex": _vivinex, "sa60at": _sa60at}


@dataclass(frozen=True)
class IOLDesign:
    """The optic of one IOL model.

    shape: one of SHAPES. n_label: the material index under the label condition (546.07 nm, in situ).
    dn_focus: the change of that index from the label wavelength to the wavelength in focus (570 nm); used only by
    a chromatic trace."""
    name: str
    shape: str
    n_label: float
    dn_focus: float

    def __post_init__(self):
        if self.shape not in SHAPES:
            raise ValueError(f"unknown IOL shape {self.shape!r}; expected one of {SHAPES}")
        for nm, v in (("n_label", self.n_label), ("dn_focus", self.dn_focus)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"IOLDesign.{nm} must be a finite number, got {v!r}")
        if not self.n_label > _N_LABEL_MEDIUM:
            raise ValueError(f"IOLDesign.n_label must exceed the medium index {_N_LABEL_MEDIUM}, got {self.n_label!r}")

    def label_surface_powers(self, P_iol: float):
        """(anterior surface power, posterior surface power, central thickness mm) under the label condition:
        together they give exactly the labelled power in a medium of 1.336."""
        F1, F2, t = _BUILDERS[self.shape](float(P_iol), self.n_label)
        if not t > 0:
            raise ValueError(f"{self.name}: labelled power {P_iol} D is outside the range the design covers")
        return F1, F2, t

    def thickness_mm(self, P_iol: float) -> float:
        return self.label_surface_powers(P_iol)[2]

    def radii_mm(self, P_iol: float):
        """(anterior radius, posterior radius) in mm, both positive for a convex surface; inf for a flat one."""
        F1, F2, _ = self.label_surface_powers(P_iol)
        d = (self.n_label - _N_LABEL_MEDIUM) * 1000.0
        return (d / F1 if F1 else math.inf), (d / F2 if F2 else math.inf)

    def surface_powers(self, P_iol: float, n_medium: float | None = None, chromatic: bool = False):
        """(anterior power, posterior power, central thickness mm, IOL index) for the trace.

        Without `chromatic` the trace uses the label condition. With it, the radii stay and the indices change:
        the IOL index moves by dn_focus and the medium is `n_medium` (the aqueous at the wavelength traced)."""
        F1, F2, t = self.label_surface_powers(P_iol)
        if not chromatic:
            return F1, F2, t, self.n_label
        if n_medium is None:
            raise ValueError("a chromatic trace needs the index of the medium at the wavelength traced")
        n = self.n_label + self.dn_focus
        scale = (n - n_medium) / (self.n_label - _N_LABEL_MEDIUM)
        return F1 * scale, F2 * scale, t, n


def generic(n_label: float | None = None, dn_focus: float | None = None, name: str = "generic acrylic"):
    """The base optic (equi-biconvex, thickness law) for a material index; defaults: 1.55 and the dispersion
    step of a hydrophobic acrylic of that index."""
    return IOLDesign(name, "equibiconvex",
                     float(C.N_IOL_ACRYLIC) if n_label is None else float(n_label),
                     float(C.GENERIC_DN_FOCUS) if dn_focus is None else float(dn_focus))


DESIGNS = {
    "vivinex": IOLDesign("Hoya Vivinex", "vivinex", float(C.VIVINEX_N_LABEL), float(C.VIVINEX_DN_FOCUS)),
    "sa60at": IOLDesign("Alcon AcrySof SA60AT", "sa60at", float(C.SA60AT_N_LABEL), float(C.SA60AT_DN_FOCUS)),
    "acrysof": IOLDesign("Alcon AcrySof family", "equibiconvex", float(C.ACRYSOF_N_LABEL), float(C.ACRYSOF_DN_FOCUS)),
    "tecnis": IOLDesign("Tecnis and Sensar acrylic", "equibiconvex", float(C.TECNIS_N_LABEL), float(C.TECNIS_DN_FOCUS)),
    "envista": IOLDesign("enVista", "equibiconvex", float(C.ENVISTA_N_LABEL), float(C.ENVISTA_DN_FOCUS)),
    "silicone": IOLDesign("silicone three-piece", "equibiconvex", float(C.SILICONE_N_LABEL),
                          float(C.SILICONE_DN_FOCUS)),
    "generic": generic(),
}


def design(lens=None):
    """The registered design for a lens name (case-insensitive key of DESIGNS), an IOLDesign passed through, or
    the generic optic for None. An unknown name raises: a lens is never given the generic optic silently."""
    if lens is None:
        return DESIGNS["generic"]
    if isinstance(lens, IOLDesign):
        return lens
    key = str(lens).strip().lower()
    if key not in DESIGNS:
        raise ValueError(f"no registered IOL design {lens!r}; known: {sorted(DESIGNS)} (None gives the generic optic)")
    return DESIGNS[key]


if __name__ == "__main__":
    for nm in ("vivinex", "sa60at", "generic"):
        d = DESIGNS[nm]
        for P in (10.0, 20.0, 30.0):
            ra, rp = d.radii_mm(P)
            print(f"  {d.name:22s} {P:4.0f} D: Ra {ra:6.2f}  Rp {rp:6.2f}  t {d.thickness_mm(P):.3f} mm")
