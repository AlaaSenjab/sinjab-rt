#!/usr/bin/env python3
"""
Fast regression suite for the raytrace engine: the numerical correctness gates (paraxial vs analytic,
round trips, plane D, the lane term, the exact calibration, finite-ray spherical aberration, input checks).
Run after any change to raytrace/.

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

# 7. SinjabRT end-to-end with the canonical defaults (plane D, thick IOL at the optic-centre regression,
# 6 m lane). δ = -0.2 mm is a typical calibrated value. Round trip at a
# nonzero target, with the lane term in both directions.
f = SinjabRT(delta_iol=-0.2)
P = f.iol_power(23.5, 43, 43, 3.2, 4.5, 545, target_rx=-0.5)
R = f.predict_rx(23.5, 43, 43, 3.2, 4.5, P, 545)
ok("SinjabRT end-to-end (defaults)", 15 < P < 28 and abs(R - (-0.5)) < 1e-8, f"IOL={P:.2f}D Rx={R:+.6f}")

# 8. Plane D against its closed form: image plane = 0.9571·AL + 1.3033 − 0.04 mm from the corneal vertex
dmax = 0.0
for AL in (20.0, 23.5, 27.0, 31.0):
    e = eye_model.Eye(AL=AL, K1=43, K2=43, CCT_um=545)
    img = AL - e.offset_mm
    dmax = max(dmax, abs(img - (0.9571 * AL + 1.3033 - 0.04)))
    els, n_vit, d_vit = e.full_model(5.0)(20.0)
    dmax = max(dmax, abs((d_vit + 5.0 + eye_model._iol_thickness_mm(20.0) / 2.0) - img))
ok("plane D == closed form", dmax < 1e-12, f"max |Δ| = {dmax:.1e} mm")

# 9. Lane term: the 6 m lane adds exactly 1/6 D to the far-point prediction
f0 = SinjabRT(delta_iol=-0.2, lane_m=None)
R6, R0 = f.predict_rx(24.0, 44, 44, 3.0, 4.6, 20.0, 540), f0.predict_rx(24.0, 44, 44, 3.0, 4.6, 20.0, 540)
ok("lane term = 1/6 D", abs((R6 - R0) - 1.0 / 6.0) < 1e-12, f"{R6 - R0:.12f} D")

# 10. iol_power -> predict_rx round trip with the lane, over a grid of eyes and targets
rt = 0.0
for AL, K, tgt in ((21.0, 46.0, 0.0), (23.5, 43.0, -0.5), (26.5, 42.0, -2.0), (29.0, 41.0, +1.0)):
    Pp = f.iol_power(AL, K, K, 3.1, 4.5, 550, target_rx=tgt)
    rt = max(rt, abs(f.predict_rx(AL, K, K, 3.1, 4.5, Pp, 550) - tgt))
ok("round trip with lane (grid)", rt < 1e-8, f"max |Δ| = {rt:.1e} D")

# 11. Exact δ solve: synthetic eyes generated at δ_true with an error vector of median exactly zero
rng = np.random.default_rng(11)
n = 15
AL_, K_ = rng.uniform(22, 26, n), rng.uniform(41, 46, n)
ACD_, LT_, CCT_ = rng.uniform(2.6, 3.6, n), rng.uniform(4.0, 5.2, n), rng.uniform(500, 580, n)
P_ = rng.uniform(15, 25, n)
truth = SinjabRT(delta_iol=0.15)
noise = np.concatenate([np.linspace(-0.6, 0.6, n - 1), [0.0]])
obs = truth.predict_many(AL_, K_, K_, ACD_, LT_, P_, CCT_) + noise
cal = SinjabRT().calibrate(AL_, K_, K_, ACD_, LT_, P_, CCT_, obs)
med = float(np.median(obs - cal.predict_many(AL_, K_, K_, ACD_, LT_, P_, CCT_)))
ok("exact δ solve", abs(cal.delta_iol - 0.15) < 1e-6 and abs(med) < 1e-8,
   f"δ={cal.delta_iol:+.9f} (true +0.15), median err {med:+.1e} D")

# 12. Thick IOL anchors agree: front surface at x == optic centre at x + t/2
t20 = eye_model._iol_thickness_mm(20.0)
ec = eye_model.Eye(AL=24.0, K1=44, K2=44, CCT_um=545)
ef = eye_model.Eye(AL=24.0, K1=44, K2=44, CCT_um=545, iol_anchor="front")
da = abs(ec.predict_rx(4.8 + t20 / 2.0, 20.0) - ef.predict_rx(4.8, 20.0))
ok("IOL anchor front == centre - t/2", da < 1e-10, f"|Δ| = {da:.1e} D")

# 13. Input checks: missing CCT and unknown ELP mode raise, never default silently
def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False
ok("missing CCT raises", raises(lambda: eye_model.Eye(AL=24.0, K1=44, K2=44).predict_rx(5.0, 20.0)))
ok("unknown ELP mode raises", raises(lambda: elp.elp_raw(3.2, 4.5, "measured_alp_typo", AL=23.5))
   and raises(lambda: SinjabRT(elp_mode="nope")))

# 14. Non-unique δ (mixed-sign implanted powers with three zeros of the median error) raises, never picks one
AL5, K5 = np.array([23.5, 23.5, 34, 34, 34.0]), np.array([43, 43, 40, 40, 40.0])
ACD5, LT5, C5 = np.array([3.2, 3.2, 4, 4, 4.0]), np.array([4.5, 4.5, 3.6, 3.6, 3.6]), np.full(5, 540.0)
P5 = np.array([21, 22, -8, -8, -8.0])
obs5 = SinjabRT().predict_many(AL5, K5, K5, ACD5, LT5, P5, C5) + np.array([-0.55, 0.65, 0.20, 0.05, -0.10])
ok("non-unique δ raises", raises(lambda: SinjabRT().calibrate(AL5, K5, K5, ACD5, LT5, P5, C5, obs5)))

# 15. Inputs of different lengths raise instead of being truncated
ok("length mismatch raises", raises(lambda: SinjabRT().predict_many(AL5, K5[:4], K5, ACD5, LT5, P5, C5))
   and raises(lambda: SinjabRT().calibrate(AL5, K5, K5, ACD5, LT5, P5, C5, 0.0)))
ok("missing biometry raises", raises(lambda: SinjabRT().predict_rx(23.5, 43, 43, 3.2, float("nan"), 21.0, 545))
   and raises(lambda: elp.elp_raw(3.2, 4.5, "measured_alp", coeffs={"b0": 0, "b_ACD": 0.66, "b_LT": 0.32}, AL=23.5)))

# 16. The focus solve returns a true root or raises (no pole mistaken for a root)
def root_or_raise(fn, check):
    try:
        return check(fn())
    except ValueError:
        return True
f_inf = SinjabRT(lane_m=None)
ok("no pole as root (power)", root_or_raise(lambda: f_inf.iol_power(16.0, 38, 38, 3.1, 4.5, 540, target_rx=-20.0),
   lambda P: abs(f_inf.predict_rx(16.0, 38, 38, 3.1, 4.5, P, 540) + 20.0) < 1e-6))
ok("no pole as root (refraction)", root_or_raise(lambda: f_inf.predict_rx(33.0, 41, 41, 3.5, 4.5, -15.0, 540),
   lambda R: abs(f_inf.iol_power(33.0, 41, 41, 3.5, 4.5, 540, target_rx=R) + 15.0) < 1e-6))

# 17. CCT entered in millimetres is refused
ok("CCT unit check", raises(lambda: SinjabRT().predict_rx(23.5, 43, 43, 3.2, 4.5, 20.0, 0.545)))

# 18. Spherical-aberration path is self-consistent (solve_power and predict_rx see the same shift)
es = eye_model.Eye(AL=24.0, K1=44, K2=44, CCT_um=545, sa_pupil_mm=3.0)
Ps = es.solve_power(5.0, R=-0.5)
Rs = es.predict_rx(5.0, Ps)
ok("SA round trip", abs(Rs - (-0.5)) < 1e-5, f"Rx={Rs:+.7f}")

# Report
print("=" * 64)
npass = sum(c[1] for c in checks)
for name, passed, detail in checks:
    print(f"  [{'PASS' if passed else 'FAIL'}] {name:34s} {detail}")
print("=" * 64)
print(f"  {npass}/{len(checks)} checks passed")
sys.exit(0 if npass == len(checks) else 1)
