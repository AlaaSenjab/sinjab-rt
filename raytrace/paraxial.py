"""
General step-along paraxial vergence engine.

The eye is a sequence of elements processed left→right from object space:
    ('refract', power_D)        thin refraction: V' = V + power
    ('transfer', n_medium, d_mm) propagation: V' = n / (n/V - d_m)   (d_m = d_mm/1000)

`trace_vergence` runs the bookkeeping. The solvers below find the IOL power for a target
refraction, predict the refraction for a given IOL power, and back-solve ELP from a real
(implanted power, post-op refraction) pair, all by tracing, with no closed-form shortcut,
so they apply equally to the thin-lens eye and the full two-surface-cornea / thick-IOL eye.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq

_EPS = 1e-12


def refract(V: float, power: float) -> float:
    return V + power


def transfer(V: float, n: float, d_mm: float) -> float:
    """Propagate reduced vergence V (D) through medium n over distance d_mm (mm)."""
    d_m = d_mm / 1000.0
    if abs(V) < _EPS:        # collimated stays collimated
        return 0.0
    return n / (n / V - d_m)


def trace_vergence(elements, U0: float = 0.0) -> float:
    """Trace object-space vergence U0 (D) through the element list; return exit vergence (D)."""
    V = U0
    for el in elements:
        if el[0] == "refract":
            V = refract(V, el[1])
        elif el[0] == "transfer":
            V = transfer(V, el[1], el[2])
        else:
            raise ValueError(f"unknown element {el[0]!r}")
    return V


# ── Solvers ──────────────────────────────────────────────────────────────────
# A `model(P_iol)` callable returns a tuple
#       (elements, n_vit, d_vit_mm)
# where `elements` is everything from object space up to and INCLUDING the IOL, and
# (n_vit, d_vit_mm) is the final vitreous gap to the retina. Allowing d_vit to depend on
# P_iol lets the thick-IOL geometry (thickness grows with power) be exact.
# Image-on-retina condition:  n_vit / V_exit == d_vit (in metres).

def _u0_from_rx(R, dv=0.012):
    return R / (1.0 - dv * R)


def _focus_residual(model, P_iol, U0):
    elements, n_vit, d_vit_mm = model(P_iol)
    V_exit = trace_vergence(elements, U0)
    if abs(V_exit) < _EPS:
        return 1e6
    return n_vit / V_exit - d_vit_mm / 1000.0


def solve_iol_power(model, R=0.0, dv=0.012, bracket=(-30.0, 90.0)):
    """IOL power (D) that focuses the spectacle-far-point image on the retina for refraction R."""
    U0 = _u0_from_rx(R, dv)
    return brentq(lambda P: _focus_residual(model, P, U0), *bracket,
                  xtol=1e-10, rtol=1e-14, maxiter=300)


def predict_refraction(model, P_iol, dv=0.012, bracket=(-40.0, 40.0)):
    """Spectacle refraction (D) produced by implanting P_iol, via the far-point condition."""
    return brentq(lambda R: _focus_residual(model, P_iol, _u0_from_rx(R, dv)), *bracket,
                  xtol=1e-10, rtol=1e-14, maxiter=300)


def back_solve_elp(model_of_elp, P_implanted, R_measured, dv=0.012, bracket=(1.0, 8.0)):
    """Back-solve the ELP (mm) implied by a real (implanted power, post-op refraction) pair.

    `model_of_elp(elp)` returns a `model(P)` callable for a trial ELP (so the vitreous gap
    tracks ELP). We find the ELP whose forward model reproduces R_measured at P_implanted.
    """
    def f(elp):
        return predict_refraction(model_of_elp(elp), P_implanted, dv) - R_measured
    try:
        return brentq(f, *bracket, xtol=1e-8, maxiter=200)
    except ValueError:
        return np.nan


if __name__ == "__main__":
    # Sanity: build a thin-lens eye through the engine and compare to analytic closed form.
    from . import analytic
    n = 1.336
    AL, K, ELP = 23.5, 43.0, 5.0
    model = lambda P: ([("refract", K), ("transfer", n, ELP), ("refract", P)], n, AL - ELP)
    P_engine = solve_iol_power(model, R=0.0)
    P_analytic = float(analytic.thin_lens_iol_power(AL, K, ELP, n=n, R=0.0))
    print(f"engine P={P_engine:.8f}  analytic P={P_analytic:.8f}  |Δ|={abs(P_engine-P_analytic):.2e} D")
