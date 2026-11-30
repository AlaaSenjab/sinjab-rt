"""
Finite (real-ray) meridional tracer: the genuinely non-paraxial part of ray-tracing.

The paraxial engine (paraxial.py) captures the thick, two-surface optics. What it CANNOT
capture is spherical aberration / asphericity: marginal rays focus at a different axial point
than paraxial rays. This module traces real rays through conic surfaces with vectorial Snell's
law and reports the SA-induced focus shift (in diopters) as a function of pupil size, i.e. how
much the finite-ray correction adds on top of the paraxial model, and where (large pupils,
aspheric corneas/IOLs, post-refractive eyes).

Rotational symmetry ⇒ a single meridional (2-D, z-y) trace suffices on axis. Sign convention:
light travels +z; a surface radius R>0 has its centre of curvature to the right of the vertex.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Surface:
    z: float        # vertex axial position (mm)
    R: float        # radius of curvature (mm); np.inf for flat
    k: float        # conic constant (k = -e^2; 0 = sphere, -0.26 = typical cornea)
    n1: float       # index before
    n2: float       # index after


def _intersect_conic(z0, y0, dz, dy, s: Surface):
    """First intersection of ray (z0,y0)+t(dz,dy) with conic surface s. Returns (zi, yi) or None."""
    if not np.isfinite(s.R):
        if abs(dz) < 1e-15:
            return None
        t = (s.z - z0) / dz
        return (z0 + t * dz, y0 + t * dy) if t > 1e-9 else None
    R, k = s.R, s.k
    s0 = z0 - s.z
    A = (1 + k) * dz * dz + dy * dy
    B = 2 * ((1 + k) * s0 * dz - R * dz + y0 * dy)
    C = (1 + k) * s0 * s0 - 2 * R * s0 + y0 * y0
    if abs(A) < 1e-15:
        if abs(B) < 1e-15:
            return None
        t = -C / B
    else:
        disc = B * B - 4 * A * C
        if disc < 0:
            return None
        sq = np.sqrt(disc)
        t1, t2 = (-B - sq) / (2 * A), (-B + sq) / (2 * A)
        cands = sorted(t for t in (t1, t2) if t > 1e-9)
        if not cands:
            return None
        t = cands[0]
    return (z0 + t * dz, y0 + t * dy)


def _refract(dz, dy, zi, yi, s: Surface):
    """Vectorial Snell at the conic surface; returns new unit direction or None (TIR)."""
    if np.isfinite(s.R):
        si = zi - s.z
        # outward normal ∝ (∂G/∂z, ∂G/∂y) with G=(1+k)s²-2R s+y²
        nz, ny = (1 + s.k) * si - s.R, yi
    else:
        nz, ny = -1.0, 0.0
    nn = np.hypot(nz, ny)
    nz, ny = nz / nn, ny / nn
    d = np.array([dz, dy]); N = np.array([nz, ny])
    cosi = -float(d @ N)
    if cosi < 0:                      # flip normal to oppose incoming ray
        N = -N; cosi = -cosi
    mu = s.n1 / s.n2
    k = 1 - mu * mu * (1 - cosi * cosi)
    if k < 0:
        return None                  # total internal reflection
    out = mu * d + (mu * cosi - np.sqrt(k)) * N
    out = out / np.hypot(out[0], out[1])
    return float(out[0]), float(out[1])


def trace_ray_exit(surfaces, y0, dz=1.0, dy=0.0, z_start=-5.0):
    """Trace a ray; return (axis-crossing z, exit slope dy/dz) after the last surface, or (nan,nan)."""
    z, y = z_start, y0
    for s in surfaces:
        hit = _intersect_conic(z, y, dz, dy, s)
        if hit is None:
            return np.nan, np.nan
        z, y = hit
        new = _refract(dz, dy, z, y, s)
        if new is None:
            return np.nan, np.nan
        dz, dy = new
    if abs(dy) < 1e-15:
        return np.nan, np.nan
    m = dy / dz
    return z - y / m, m            # axis crossing, slope


def trace_ray(surfaces, y0, **kw):
    """Axis-crossing z (focus) for a parallel ray at height y0."""
    return trace_ray_exit(surfaces, y0, **kw)[0]


def focus_shift_diopters(surfaces, n_image, pupil_mm=3.0, n_rays=24):
    """SA-induced focus shift between the minimum-RMS (circle-of-least-confusion) focus and the
    paraxial focus, in diopters: the clinically relevant SA contribution at this pupil.

    The min-RMS image plane minimises Σ wᵢ (mᵢ(z−z_fᵢ))² with area weight wᵢ∝hᵢ; closed form
    z* = Σ wᵢmᵢ²z_fᵢ / Σ wᵢmᵢ². Returns the dioptric shift of z* vs the paraxial focus.
    """
    heights = np.linspace(0.03, pupil_mm / 2.0, n_rays)
    zf, m = np.array([trace_ray_exit(surfaces, h) for h in heights]).T
    ok = np.isfinite(zf) & np.isfinite(m)
    heights, zf, m = heights[ok], zf[ok], m[ok]
    if len(zf) < 3:
        return None
    z_par = float(zf[0])
    z_marg = float(zf[-1])
    w = heights * m * m                                      # area × ray-power weighting
    z_best = float(np.sum(w * zf) / np.sum(w))
    last_z = surfaces[-1].z
    f_par, f_best = z_par - last_z, z_best - last_z
    dP = n_image * (1.0 / f_best - 1.0 / f_par) * 1000.0     # mm→m → diopters
    return {"paraxial_focus_z": z_par, "best_focus_z": z_best, "marginal_focus_z": z_marg,
            "longitudinal_SA_mm": z_par - z_marg, "best_vs_paraxial_shift_D": dP}


def best_focus_z(surfaces, pupil_mm=3.0, n_rays=24):
    """Axial position (mm from cornea vertex) of the minimum-RMS image (circle of least confusion)."""
    heights = np.linspace(0.03, pupil_mm / 2.0, n_rays)
    zf, m = np.array([trace_ray_exit(surfaces, h) for h in heights]).T
    ok = np.isfinite(zf) & np.isfinite(m)
    heights, zf, m = heights[ok], zf[ok], m[ok]
    if len(zf) < 3:
        return np.nan
    w = heights * m * m
    return float(np.sum(w * zf) / np.sum(w))


def cornea_iol_surfaces(K, CCT_um, ELP, P_iol, AL, ratio=None, Q_cornea=None,
                        n_cornea=None, n_aqueous=None, n_iol=None, Q_iol=0.0, Q_cornea_post=0.0):
    """Build conic surfaces (cornea ant/post + equi-biconvex IOL with its optic centre at ELP) for a finite trace.

    Defaults (None) come from constants.py: ratio 0.843, Q_cornea −0.26, n_cornea 1.376, n_aqueous 1.336,
    n_iol 1.55. Q_cornea_post defaults to 0.0: the posterior cornea is about spherical (measured mean Q about
    0.00 on 10,201 CASIA2 eyes). AL is accepted for interface stability and not used.
    """
    from .eye_model import _iol_thickness_mm, _equibiconvex_surface_power, _KERATOMETRIC_CONST
    from . import constants as C
    ratio = float(C.POST_ANT_CORNEAL_RATIO) if ratio is None else ratio
    Q_cornea = float(C.Q_CORNEA_ANT) if Q_cornea is None else Q_cornea
    n_cornea = float(C.N_CORNEA) if n_cornea is None else n_cornea
    n_aqueous = float(C.N_AQUEOUS) if n_aqueous is None else n_aqueous
    n_iol = float(C.N_IOL_ACRYLIC) if n_iol is None else n_iol
    R_ant = _KERATOMETRIC_CONST / K
    R_post = ratio * R_ant
    CCT = CCT_um / 1000.0
    # Equi-biconvex IOL whose THICK-lens power equals P_iol (aqueous = vitreous): the same thickness and
    # surface split as the paraxial thick-lens variant. Minus lenses get negative radii (biconcave);
    # a plano optic (|P| < 1e-6 D) gets flat surfaces. [2026-11-29: was a thin-lens radius 2a/P combined
    # with the thick-lens thickness, and every P <= 1 D was traced as plano]
    t_iol = _iol_thickness_mm(P_iol)
    p_surf = _equibiconvex_surface_power(P_iol, t_iol, n_iol)
    a = n_iol - n_aqueous
    R_iol = 1000.0 * a / p_surf if abs(p_surf) > 1e-6 else np.inf   # mm
    return [
        Surface(0.0, R_ant, Q_cornea, 1.0, n_cornea),
        Surface(CCT, R_post, Q_cornea_post, n_cornea, n_aqueous),
        Surface(ELP - t_iol / 2, R_iol, Q_iol, n_aqueous, n_iol),
        Surface(ELP + t_iol / 2, -R_iol if np.isfinite(R_iol) else np.inf, Q_iol, n_iol, n_aqueous),
    ]


def solve_iol_power_finite(K, CCT_um, ELP, AL, pupil_mm=3.0, retinal_offset=None, bracket=(-10.0, 60.0), **kw):
    """IOL power (D) that lands the real-ray BEST FOCUS (circle of least confusion) on the image plane,
    for an object at infinity (no vertex or lane term).

    Unlike the paraxial solver, this targets the pupil-weighted best focus, so it accounts for spherical
    aberration. retinal_offset None = plane D (eye_model.image_offset_D); `kw` forwards ratio / Q_cornea /
    Q_iol / indices to `cornea_iol_surfaces`. ELP is the optic centre.
    """
    from scipy.optimize import brentq
    if retinal_offset is None:
        from .eye_model import image_offset_D
        retinal_offset = image_offset_D(AL)
    z_ret = AL - retinal_offset
    def f(P):
        z = best_focus_z(cornea_iol_surfaces(K, CCT_um, ELP, P, AL, **kw), pupil_mm)
        if not np.isfinite(z):
            raise ValueError(f"finite trace failed at P = {P:.3f} D; narrow the bracket")
        return z - z_ret
    return brentq(f, *bracket, xtol=1e-4, maxiter=100)


if __name__ == "__main__":
    # Test 0: finite-ray IOL solver vs paraxial: normal eye (small SA) then large pupil
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from raytrace import eye_model
    K, CCT, ELP, AL = 43.0, 545, 5.0, 23.5
    P_par = eye_model.Eye(AL=AL, K1=K, K2=K, CCT_um=CCT).solve_power(ELP, full=True)
    for pup in (3.0, 5.0):
        P_fin = solve_iol_power_finite(K, CCT, ELP, AL, pupil_mm=pup, Q_cornea=-0.26, Q_iol=0.0)
        print(f"  IOL power  paraxial={P_par:.3f} D  finite(best-focus,{pup}mm)={P_fin:.3f} D  "
              f"Δ={P_fin-P_par:+.3f} D")
    # Test 1: spheres, tiny pupil → marginal ≈ paraxial (SA → 0)
    surf = cornea_iol_surfaces(43.0, 545, 5.0, 21.0, 23.5, Q_cornea=0.0, Q_iol=0.0)
    r_small = focus_shift_diopters(surf, 1.336, pupil_mm=0.5)
    r3 = focus_shift_diopters(surf, 1.336, pupil_mm=3.0)
    r5 = focus_shift_diopters(surf, 1.336, pupil_mm=5.0)
    print(f"spherical cornea+IOL:  SA shift  0.5mm={r_small['best_vs_paraxial_shift_D']:+.3f}D  "
          f"3mm={r3['best_vs_paraxial_shift_D']:+.3f}D  5mm={r5['best_vs_paraxial_shift_D']:+.3f}D")
    # Test 2: real prolate cornea (Q=-0.26) reduces SA vs sphere
    surfq = cornea_iol_surfaces(43.0, 545, 5.0, 21.0, 23.5, Q_cornea=-0.26, Q_iol=0.0)
    r3q = focus_shift_diopters(surfq, 1.336, pupil_mm=3.0)
    r5q = focus_shift_diopters(surfq, 1.336, pupil_mm=5.0)
    print(f"prolate cornea Q=-0.26: SA shift 3mm={r3q['best_vs_paraxial_shift_D']:+.3f}D  "
          f"5mm={r5q['best_vs_paraxial_shift_D']:+.3f}D")
    print(f"longitudinal SA (sphere,5mm) = {r5['longitudinal_SA_mm']:.3f} mm")
