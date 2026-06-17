#!/usr/bin/env python3
"""
Fast regression suite for the raytrace engine: the numerical correctness gates (paraxial vs analytic,
round-trips, geometric ELP, finite-ray spherical aberration, end to end). Run after any change to raytrace/.

  python run_all.py
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from raytrace import constants, analytic, eye_model, elp, finite
from raytrace.formula import SinjabRT

checks = []


def ok(name, cond, detail=""):
    checks.append((name, bool(cond), detail))


# 1. No outcome-fitted constants in the physics set
try:
    constants.assert_no_outcome_fitting()
    ok("constants: no outcome-fitting", True, f"{len(constants.PHYSICS_CONSTANTS)} constants")
except AssertionError as e:
    ok("constants: no outcome-fitting", False, str(e))
ok("constants: none provisional", len(constants.provisional_constants()) == 0,
   str(constants.provisional_constants()))

# 2. Engine == analytic closed form to machine precision
err = []
for AL in (20, 23.5, 27, 30):
    for K in (40, 43, 47):
        for ELP in (4.0, 5.5):
            P = eye_model.Eye(AL=AL, K1=K, K2=K).solve_power(ELP, full=False)
            Pa = float(analytic.thin_lens_iol_power(AL, K, ELP))
            err.append(abs(P - Pa))
ok("paraxial == analytic", max(err) < 1e-6, f"max |Δ| = {max(err):.2e} D")

# 3. Refraction is the exact inverse of power solving (round-trip)
e = eye_model.Eye(AL=24.0, K1=44, K2=44, CCT_um=545)
P = e.solve_power(5.0, R=-1.0, full=True)
R = e.predict_rx(5.0, P, full=True)
ok("forward/inverse round-trip", abs(R - (-1.0)) < 1e-6, f"Rx={R:+.2e}")

# 4. ELP back-solve recovers a known ELP
e2 = eye_model.Eye(AL=23.0, K1=43, K2=43, CCT_um=545)
P0 = e2.solve_power(5.2, full=True)
elp_back = e2.back_solve_elp(P0, 0.0, full=True)
ok("ELP back-solve round-trip", abs(elp_back - 5.2) < 1e-4, f"ELP={elp_back:.4f}")

# 5. Geometric ELP monotone & bounded
d = [float(elp.equatorial_depth(lt)) for lt in (3.5, 4.5, 5.5)]
ok("geometric ELP monotone in LT", d[0] < d[1] < d[2], f"d_eq={['%.3f'%x for x in d]}")

# 6. Finite-ray SA → 0 as pupil → 0 (paraxial limit) and grows with pupil
surf = finite.cornea_iol_surfaces(43.0, 545, 5.0, 21.0, 23.5, Q_cornea=0.0, Q_iol=0.0)
sa_small = finite.focus_shift_diopters(surf, 1.336, pupil_mm=0.4)["best_vs_paraxial_shift_D"]
sa_big = finite.focus_shift_diopters(surf, 1.336, pupil_mm=5.0)["best_vs_paraxial_shift_D"]
ok("finite: SA→0 at tiny pupil", abs(sa_small) < 0.05, f"{sa_small:+.3f} D")
ok("finite: SA grows with pupil", sa_big > sa_small + 0.2, f"5mm={sa_big:+.3f} D")

# 7. SinjabRT end-to-end produces a sane IOL power and self-consistent Rx
# δ_IOL for the default measured_alp ELP is the per-IOL A-constant offset.
f = SinjabRT(delta_iol=1.65)
P = f.iol_power(23.5, 43, 43, 3.2, 4.5, 545)
R = f.predict_rx(23.5, 43, 43, 3.2, 4.5, P, 545)
ok("SinjabRT end-to-end", 15 < P < 28 and abs(R) < 1e-5, f"IOL={P:.2f}D Rx={R:+.1e}")

# Report
print("=" * 64)
npass = sum(c[1] for c in checks)
for name, passed, detail in checks:
    print(f"  [{'PASS' if passed else 'FAIL'}] {name:34s} {detail}")
print("=" * 64)
print(f"  {npass}/{len(checks)} checks passed")
sys.exit(0 if npass == len(checks) else 1)
