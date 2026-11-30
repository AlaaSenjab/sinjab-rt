"""
Closed-form thin-lens vergence reference.

This is the canonical Gaussian (paraxial, thin-lens) IOL formula written directly in
algebra: the ground truth against which the general step-along engine (paraxial.py) is
validated (run_all.py). The eye is modelled as:

    cornea (thin, power K) ──[aqueous n, ELP]── IOL (thin, power P) ──[vitreous n, AL-ELP]── retina

All distances in mm, powers/vergences in diopters, n = ocular medium index (1.336).
Object vergence comes from the spectacle far point at vertex distance dv.

Sign / vertex convention
------------------------
Spectacle refraction R (D) at vertex dv (m) maps to the corneal-plane vergence of the
incoming wavefront:   U0 = R / (1 - dv * R).
"""
from __future__ import annotations
import numpy as np

from .constants import N_AQUEOUS, VERTEX_DISTANCE

N_OCULAR = float(N_AQUEOUS)       # aqueous = vitreous (Gullstrand)
VERTEX = float(VERTEX_DISTANCE)   # m


def _u0_from_rx(R, dv=VERTEX):
    """Corneal-plane object vergence (D) for spectacle refraction R (D) at vertex dv (m)."""
    return R / (1.0 - dv * R)


def _rx_from_u0(U0, dv=VERTEX):
    """Inverse of _u0_from_rx: spectacle refraction (D) from corneal-plane vergence."""
    return U0 / (1.0 + dv * U0)


def thin_lens_iol_power(AL, K, ELP, n=N_OCULAR, R=0.0, dv=VERTEX):
    """Closed-form IOL power (D) for target spectacle refraction R.

    AL, ELP in mm; K, R in D. R=0 → emmetropia.
    """
    AL = np.asarray(AL, float); K = np.asarray(K, float); ELP = np.asarray(ELP, float)
    d_elp = ELP / 1000.0
    al_m = AL / 1000.0
    U0 = _u0_from_rx(np.asarray(R, float), dv)
    V1 = U0 + K                                   # vergence just after cornea (in aqueous)
    V2 = n / (n / V1 - d_elp)                      # transferred to the IOL plane
    V_req = n / (al_m - d_elp)                      # vergence the IOL must deliver to hit retina
    return V_req - V2


def thin_lens_refraction(AL, K, ELP, P_iol, n=N_OCULAR, dv=VERTEX):
    """Closed-form spectacle refraction (D) produced by implanting power P_iol.

    Exact inverse of thin_lens_iol_power (no root finding).
    """
    AL = np.asarray(AL, float); K = np.asarray(K, float)
    ELP = np.asarray(ELP, float); P_iol = np.asarray(P_iol, float)
    d_elp = ELP / 1000.0
    al_m = AL / 1000.0
    V_req = n / (al_m - d_elp)
    V2 = V_req - P_iol                              # required vergence at IOL plane for this P
    V1 = n / (n / V2 + d_elp)                        # back through aqueous to just-after-cornea
    U0 = V1 - K                                      # remove corneal power → object vergence
    return _rx_from_u0(U0, dv)


if __name__ == "__main__":
    # Round-trip self-consistency
    AL, K, ELP = 23.5, 43.0, 5.0
    P = thin_lens_iol_power(AL, K, ELP, R=0.0)
    R_back = thin_lens_refraction(AL, K, ELP, P)
    print(f"emmetropic P_iol = {float(P):.4f} D ; refraction(P) = {float(R_back):+.2e} D (should be ~0)")
    for Rt in (-2.0, -0.5, 0.0, 1.0):
        Pt = thin_lens_iol_power(AL, K, ELP, R=Rt)
        Rb = thin_lens_refraction(AL, K, ELP, Pt)
        print(f"  target Rx={Rt:+.2f} -> P={float(Pt):.3f} -> Rx_back={float(Rb):+.5f}")
