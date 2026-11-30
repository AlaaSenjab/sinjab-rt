#!/usr/bin/env python3
"""
Fast regression suite for the raytrace engine: the numerical correctness gates (paraxial vs analytic,
round trips, plane D, the lane term, the exact calibration, finite-ray spherical aberration, input checks, and one
gate per term of the amended model). Run after any change to raytrace/.

  python run_all.py
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from raytrace import constants, analytic, eye_model, elp, finite, iol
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
def raises_msg(fn, text):
    try:
        fn()
    except ValueError as ex:
        return text in str(ex)
    return False
ok("non-unique δ raises", raises_msg(lambda: SinjabRT().calibrate(AL5, K5, K5, ACD5, LT5, P5, C5, obs5), "not unique"))
ok("no δ raises (mixed signs, no zero)",
   raises_msg(lambda: SinjabRT().calibrate(AL5, K5, K5, ACD5, LT5, P5, C5, obs5 + 20.0), "no zero"))

# 15. Inputs of different lengths raise instead of being truncated
ok("length mismatch raises", raises(lambda: SinjabRT().predict_many(AL5, K5[:4], K5, ACD5, LT5, P5, C5))
   and raises(lambda: SinjabRT().calibrate(AL5, K5, K5, ACD5, LT5, P5, C5, 0.0)))
ok("missing biometry raises", raises(lambda: SinjabRT().predict_rx(23.5, 43, 43, 3.2, float("nan"), 21.0, 545))
   and raises(lambda: elp.elp_raw(3.2, 4.5, "measured_alp", coeffs={"b0": 0, "b_ACD": 0.66, "b_LT": 0.32}, AL=23.5))
   and raises(lambda: elp.elp_raw(3.2, 4.5, "measured_alp", coeffs={}, AL=23.5))
   and raises(lambda: elp.elp_raw(3.2, 4.5, "geometric", coeffs=elp.MEASURED_ALP_COEFFS)))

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

# 18. Custom lens-position coefficients: the registry's own values reproduce the default exactly, and raising b0
# by x is the same as lowering δ by x (b0 and δ are degenerate)
RC = elp.RegressionCoeffs
reg = elp.as_regression_coeffs(elp.MEASURED_CENTRE_COEFFS)
fa = SinjabRT(delta_iol=-0.2).predict_rx(24.0, 44, 44, 3.0, 4.6, 20.0, 540)
fb = SinjabRT(delta_iol=-0.2, coeffs=reg).predict_rx(24.0, 44, 44, 3.0, 4.6, 20.0, 540)
fc = SinjabRT(delta_iol=-0.1, coeffs=RC(reg.b0 + 0.1, reg.b_ACD, reg.b_LT, reg.b_AL)).predict_rx(24.0, 44, 44, 3.0, 4.6, 20.0, 540)
ok("custom coeffs", fa == fb and abs(fa - fc) < 1e-12 and raises(lambda: SinjabRT(elp_mode="geometric", coeffs=reg)),
   f"|Δ| = {abs(fa - fc):.1e} D")
# a custom regression is used as given, in both regression modes (closed form with numbers unlike the registry's)
cust = RC(1.5, 0.5, 0.2, 0.03)
closed = 1.5 + 0.5 * 3.1 + 0.2 * 4.7 + 0.03 * 24.2 - 0.25
ok("custom coeffs closed form", all(abs(float(SinjabRT(delta_iol=0.25, elp_mode=m, coeffs=cust).elp(3.1, 4.7, 24.2)) - closed) < 1e-12
                                    for m in ("measured_centre", "measured_alp")))
# the default path carries no custom coefficients; invalid coefficients are refused; instances stay hashable
ok("coeffs default, validation, hash",
   all(SinjabRT(elp_mode=m).coeffs is None for m in ("measured_centre", "measured_alp"))
   and raises(lambda: RC(float("nan"), 0.5, 0.2, 0.03)) and raises(lambda: RC(1.5, True, 0.2, 0.03))
   and raises(lambda: RC(1.5, "0.5", 0.2, 0.03)) and raises(lambda: SinjabRT(coeffs={"b0": 1.5, "b_ACD": 0.5, "b_LT": 0.2, "b_AL": 0.03}))
   and len({SinjabRT(coeffs=cust), SinjabRT(coeffs=RC(1.5, 0.5, 0.2, 0.03))}) == 1)
# calibrate_to_elp uses the custom regression it is given
acd_c, lt_c, al_c = np.array([2.8, 3.2, 3.6]), np.array([4.9, 4.5, 4.1]), np.array([22.5, 23.8, 25.5])
ref_c = 1.5 + 0.5 * acd_c + 0.2 * lt_c + 0.03 * al_c - 0.25
f_c = SinjabRT.calibrate_to_elp(acd_c, lt_c, ref_c, AL=al_c, coeffs=cust)
ok("calibrate_to_elp with coeffs", abs(f_c.delta_iol - 0.25) < 1e-12 and float(np.max(np.abs(f_c.elp(acd_c, lt_c, al_c) - ref_c))) < 1e-12,
   f"δ = {f_c.delta_iol:.6f}")

# 19. Spherical-aberration path is self-consistent (solve_power and predict_rx see the same shift)
es = eye_model.Eye(AL=24.0, K1=44, K2=44, CCT_um=545, sa_pupil_mm=3.0)
Ps = es.solve_power(5.0, R=-0.5)
Rs = es.predict_rx(5.0, Ps)
ok("SA round trip", abs(Rs - (-0.5)) < 1e-5, f"Rx={Rs:+.7f}")

# ══ Amended model A2: one gate per term, each against a closed form or an independent calculation ══
Cn = constants
A2V, A2S = SinjabRT.amended("vivinex"), SinjabRT.amended("sa60at")

# 20. The amended model carries the registered values, and the class defaults are still the base model
fbase = SinjabRT()
ok("A2 carries the registered terms",
   A2V.axial_overread_mm == 0.09 == float(Cn.AXIAL_OVERREAD) and A2V.image_gap_mm == 0.07 == float(Cn.INNER_SEGMENT_IMAGE_GAP)
   and A2V.chromatic and not A2V.cct_posterior and A2V.elp_mode == "measured_centre_a2" and A2V.media_dn is None
   and A2V.optic is iol.DESIGNS["vivinex"] and A2S.optic is iol.DESIGNS["sa60at"] and A2V.lane_m == 6.0
   and (fbase.axial_overread_mm, fbase.image_gap_mm, fbase.chromatic, fbase.cct_posterior, fbase.optic, fbase.elp_mode)
   == (0.0, None, False, False, None, "measured_centre"))

# 21. Term 1 and 2, image plane closed form: 0.9571·AL + 1.3033 − 0.09 − 0.07 mm from the corneal vertex
dmax = 0.0
for AL in (20.0, 23.5, 27.0, 31.0):
    e = A2V._eye(AL, 43.0, 43.0, 545.0)
    img = AL - e.offset_mm
    dmax = max(dmax, abs(img - (0.9571 * AL + 1.3033 - 0.09 - 0.07)))
    els, n_vit, d_vit = e.full_model(5.0)(20.0)
    dmax = max(dmax, abs((d_vit + 5.0 + 0.58 / 2.0) - img))          # Vivinex 20 D: centre thickness 0.58 mm
ok("A2 image plane == closed form", dmax < 1e-12, f"max |Δ| = {dmax:.1e} mm")

# 22. Terms 4 and 5: every registered design gives exactly its labelled power under the label condition
#     (thick-lens formula in a medium of 1.336)
dmax = 0.0
for des in iol.DESIGNS.values():
    for Pl in (-5.0, 0.0, 6.0, 9.5, 10.0, 15.5, 16.0, 20.0, 25.0, 25.5, 30.0, 30.5, 34.0):
        F1, F2, t = des.label_surface_powers(Pl)
        dmax = max(dmax, abs(F1 + F2 - (t / 1000.0) / des.n_label * F1 * F2 - Pl))
ok("IOL designs give the labelled power", dmax < 1e-10, f"max |Δ| = {dmax:.1e} D")

# 23. Term 4: the Vivinex design passes through the manufacturer's three points (Nakajima 2016, Table 3) and
#     follows the registered interpolation outside them
viv = iol.DESIGNS["vivinex"]
man = {10.0: (34.71, 51.80, 0.50), 20.0: (18.85, 23.10, 0.58), 30.0: (12.95, 14.80, 0.79)}
dr = max(max(abs(viv.radii_mm(Pl)[0] - ra), abs(viv.radii_mm(Pl)[1] - rp)) for Pl, (ra, rp, _) in man.items())
dt = max(abs(viv.thickness_mm(Pl) - t) for Pl, (_, _, t) in man.items())
share = lambda Pl: (lambda F: F[0] / (F[0] + F[1]))(viv.label_surface_powers(Pl))
ok("Vivinex == manufacturer's design points",
   dr < 0.01 and dt < 1e-12 and abs(share(5.0) - share(10.0)) < 1e-12 and abs(share(34.0) - share(30.0)) < 1e-12
   and abs(share(15.0) - 0.5 * (share(10.0) + share(20.0))) < 1e-12
   and abs(viv.thickness_mm(35.0) - (0.79 + 0.021 * 5.0)) < 1e-12 and abs(viv.thickness_mm(5.0) - (0.50 - 0.008 * 5.0)) < 1e-12,
   f"radii within {dr:.4f} mm, thickness within {dt:.0e} mm")

# 24. Term 5: the SA60AT posterior radius follows the chart bands; thickness is the in vivo law
sa = iol.DESIGNS["sa60at"]
chart = {6.0: 75.0, 9.5: 75.0, 10.0: 37.7, 15.5: 37.7, 16.0: 25.1, 25.0: 25.1, 25.5: 17.48, 30.0: 17.48, 31.0: 25.1, 40.0: 25.1,
         # not catalogue powers: between two bands the band below; outside 6 to 40 D the nearest band
         9.75: 75.0, 15.75: 37.7, 25.25: 25.1, 30.5: 17.48, 5.0: 75.0, 41.0: 25.1}
ok("SA60AT == chart bands",
   all(abs(sa.radii_mm(Pl)[1] - rp) < 1e-9 for Pl, rp in chart.items())
   and all(abs(sa.label_surface_powers(Pl)[1] - (1.5542 - 1.336) / rp * 1000.0) < 1e-9 for Pl, rp in chart.items())
   and all(abs(sa.thickness_mm(Pl) - (0.189 + 0.025 * Pl)) < 1e-12 for Pl in chart))

# 24b. Every registered design carries the registered shape, index and dispersion step (literal table)
table = {"vivinex": ("vivinex", 1.5440, -0.0020), "sa60at": ("sa60at", 1.5542, -0.00209),
         "acrysof": ("equibiconvex", 1.5542, -0.0021), "tecnis": ("equibiconvex", 1.47, -0.0012),
         "envista": ("equibiconvex", 1.54, -0.0019), "silicone": ("equibiconvex", 1.413, -0.0014),
         "generic": ("equibiconvex", 1.55, -0.0021)}
ok("IOL designs == registered table",
   set(iol.DESIGNS) == set(table)
   and all((iol.DESIGNS[k].shape, iol.DESIGNS[k].n_label, iol.DESIGNS[k].dn_focus) == v for k, v in table.items()))

# 25. Term 3: a chromatic trace keeps the radii and changes the indices. Independent calculation from the radii:
#     F' = (n_IOL + dn − n_medium')/R, and the in-situ power changes by about −0.5% for the AcrySof material.
dmax = 0.0
for des in (viv, sa, iol.DESIGNS["tecnis"]):
    for Pl in (8.0, 21.0, 29.0):
        ra, rp = des.radii_mm(Pl)
        n_med = 1.336 - 0.00095
        F1, F2, t, n_tr = des.surface_powers(Pl, n_med, chromatic=True)
        dmax = max(dmax, abs(F1 - (des.n_label + des.dn_focus - n_med) / ra * 1000.0),
                   abs(F2 - (des.n_label + des.dn_focus - n_med) / rp * 1000.0), abs(n_tr - (des.n_label + des.dn_focus)))
F1, F2, t, n_tr = sa.surface_powers(21.0, 1.336 - 0.00095, chromatic=True)
rel = (F1 + F2 - (t / 1000.0) / n_tr * F1 * F2) / 21.0 - 1.0
ok("chromatic surface powers == radii form", dmax < 1e-10 and -0.0056 < rel < -0.0048
   and sa.surface_powers(21.0)[:3] == sa.label_surface_powers(21.0), f"max |Δ| = {dmax:.1e} D; SA60AT power {100 * rel:+.2f}%")

# 26. The corneal-thickness option (withdrawn from the amended model): posterior radius = 0.843 × anterior −
#     (CCT − 544 µm) when cct_posterior is set, and the fixed ratio otherwise, the amended model included
A2C = SinjabRT.amended("vivinex", cct_posterior=True)
eA, eB = A2C._eye(23.5, 43.0, 44.0, 544.0), A2C._eye(23.5, 43.0, 44.0, 644.0)
e0, e1 = fbase._eye(23.5, 43.0, 44.0, 644.0), A2V._eye(23.5, 43.0, 44.0, 644.0)
ra = 337.5 / 43.5
ok("posterior radius option", abs(eA.R_post_mm - 0.843 * ra) < 1e-12 and abs(eB.R_post_mm - (0.843 * ra - 0.1)) < 1e-12
   and abs(e0.R_post_mm - 0.843 * ra) < 1e-12 and abs(e1.R_post_mm - 0.843 * ra) < 1e-12,
   f"with the option R_post {eA.R_post_mm:.4f} -> {eB.R_post_mm:.4f} mm for +100 um")

# 27. Term 7: the amended lens-position regression, closed form
closed = 0.25612 + 0.65586 * 3.1 + 0.32538 * 4.7 + 0.05088 * 24.2 - 0.1
ok("A2 lens position == closed form", abs(float(SinjabRT.amended("vivinex", delta_iol=0.1).elp(3.1, 4.7, 24.2)) - closed) < 1e-12)

# 28. The whole amended prediction against an independent calculation: a backward vergence trace from the image
#     plane to the cornea, written out here from the registered numbers (the engine traces forward and solves)
def backward(lensname, AL, K1, K2, ACD, LT, Pl, CCT, delta, cct_rule=False):
    des = iol.DESIGNS[lensname]
    return backward_optic((*des.radii_mm(Pl), des.thickness_mm(Pl), des.n_label + des.dn_focus),
                          AL, K1, K2, ACD, LT, CCT, delta, cct_rule)


def backward_optic(optic, AL, K1, K2, ACD, LT, CCT, delta, cct_rule=False):
    """Backward trace for an optic given as (anterior radius, posterior radius, thickness, index at 570 nm)."""
    r1, r2, t, n_l = optic
    n_c, n_aq = 1.376 - 0.00096, 1.336 - 0.00095
    Ra = 337.5 / ((K1 + K2) / 2.0)
    Rp = 0.843 * Ra - ((CCT - 544.0) / 1000.0 if cct_rule else 0.0)
    centre = 0.25612 + 0.65586 * ACD + 0.32538 * LT + 0.05088 * AL - delta
    front = centre - t / 2.0
    img = 0.9571 * AL + 1.3033 - 0.09 - 0.07
    back = lambda V, n, dmm: n / (n / V + dmm / 1000.0)
    V = n_aq / ((img - (front + t)) / 1000.0)
    V = back(V - (n_l - n_aq) / r2 * 1000.0, n_l, t)
    V = back(V - (n_l - n_aq) / r1 * 1000.0, n_aq, front - CCT / 1000.0)
    V = back(V - (n_aq - n_c) / Rp * 1000.0, n_c, CCT / 1000.0)
    U0 = V - (n_c - 1.0) / Ra * 1000.0
    return U0 / (1.0 + 0.012 * U0) + 1.0 / 6.0
dmax = 0.0
for nm in ("vivinex", "sa60at", "tecnis", "generic"):
    for eye_ in ((23.5, 43.0, 43.5, 3.2, 4.5, 21.0, 545.0), (21.2, 46.5, 47.0, 2.6, 5.1, 28.5, 520.0),
                 (27.4, 41.0, 42.0, 3.7, 4.0, 11.0, 580.0), (30.5, 40.0, 40.5, 3.9, 3.8, 7.0, 560.0)):
        dmax = max(dmax, abs(SinjabRT.amended(nm, delta_iol=0.07).predict_rx(*eye_) - backward(nm, *eye_, 0.07)),
                   abs(SinjabRT.amended(nm, delta_iol=0.07, cct_posterior=True).predict_rx(*eye_)
                       - backward(nm, *eye_, 0.07, cct_rule=True)))
ok("A2 prediction == backward trace", dmax < 1e-9, f"max |Δ| = {dmax:.1e} D")

# 28b. The same with optics written out here from the registered numbers alone (no value taken from iol.py):
#      SA60AT 21 D (chart posterior radius 25.1 mm, index 1.5542, thickness law) and an acrylic of index 1.47 at
#      20 D (equi-biconvex, thickness law), each with its dispersion step
t21 = 0.189 + 0.025 * 21.0
F2 = (1.5542 - 1.336) / 25.1 * 1000.0
F1 = (21.0 - F2) / (1.0 - t21 / 1000.0 / 1.5542 * F2)
sa_lit = ((1.5542 - 1.336) / F1 * 1000.0, 25.1, t21, 1.5542 - 0.00209)
t20 = 0.189 + 0.025 * 20.0
k20 = t20 / 1000.0 / 1.47
p20 = (1.0 - (1.0 - k20 * 20.0) ** 0.5) / k20
r20 = (1.47 - 1.336) / p20 * 1000.0
tec_lit = (r20, r20, t20, 1.47 - 0.0012)
dmax = 0.0
for nm, Pl, lit in (("sa60at", 21.0, sa_lit), ("tecnis", 20.0, tec_lit)):
    for AL, K, ACD, LT, CCT in ((23.5, 43.5, 3.2, 4.5, 544.0), (21.4, 46.0, 2.7, 5.0, 500.0), (26.8, 41.5, 3.6, 4.1, 590.0)):
        dmax = max(dmax, abs(SinjabRT.amended(nm, delta_iol=0.07).predict_rx(AL, K, K, ACD, LT, Pl, CCT)
                             - backward_optic(lit, AL, K, K, ACD, LT, CCT, 0.07)))
ok("A2 prediction == literal optics", dmax < 1e-9, f"max |Δ| = {dmax:.1e} D")

# 29. The amended model's options at their base values give the base model exactly, and the base model has not
#     moved (reference predictions recorded before the amended model was added)
ref_eye = (23.5, 43.0, 43.5, 3.2, 4.5, 21.0, 545.0)
neutral = SinjabRT(delta_iol=-0.2112, axial_overread_mm=0.0, image_gap_mm=0.04, chromatic=False, cct_posterior=False,
                   optic=iol.generic())
gold = {(): 0.7213362409124486, (("lane_m", None),): 0.554669574245782, (("n_iol", 1.47),): 0.6535436161016682,
        (("elp_mode", "measured_alp"), ("iol_anchor", "front")): 0.712038371121953,
        (("elp_mode", "measured_alp"), ("thick_iol", False)): 0.037961046704458684}
dg = max(abs(SinjabRT(delta_iol=-0.2112, **dict(k)).predict_rx(*ref_eye) - v) for k, v in gold.items())
ok("base model unchanged", neutral.predict_rx(*ref_eye) == SinjabRT(delta_iol=-0.2112).predict_rx(*ref_eye) and dg < 1e-12,
   f"max |Δ| to the recorded predictions = {dg:.1e} D")

# 30. Round trip of the amended model (power for a target, then the refraction of that power)
rt = 0.0
for nm, tgt in (("vivinex", -0.5), ("sa60at", 0.0), ("tecnis", -1.0)):
    fa = SinjabRT.amended(nm, delta_iol=0.1)
    Pp = fa.iol_power(23.8, 43.5, 44.0, 3.1, 4.5, 550.0, target_rx=tgt)
    rt = max(rt, abs(fa.predict_rx(23.8, 43.5, 44.0, 3.1, 4.5, Pp, 550.0) - tgt))
ok("A2 round trip", rt < 1e-8, f"max |Δ| = {rt:.1e} D")

# 31. Option combinations without a defined meaning are refused; an unknown lens name is never given the generic optic
ok("A2 option checks raise",
   raises(lambda: SinjabRT(retinal_offset=-0.19, axial_overread_mm=0.09))
   and raises(lambda: SinjabRT(n_iol=1.47, optic=iol.DESIGNS["tecnis"]))
   and raises(lambda: SinjabRT(n_iol=1.47, chromatic=True))
   and raises(lambda: SinjabRT(chromatic=True, thick_iol=False, elp_mode="measured_alp"))
   and raises(lambda: SinjabRT.amended("vivinex", sa_pupil_mm=3.0))
   and raises(lambda: SinjabRT(media_dn=(-0.0006, -0.0006)))
   and raises(lambda: SinjabRT(optic="vivinex"))
   and raises(lambda: SinjabRT.amended("vivinx"))
   and raises(lambda: SinjabRT.amended("vivinex", optic=None))
   and raises(lambda: SinjabRT(axial_overread_mm=True)) and raises(lambda: SinjabRT(axial_overread_mm=float("nan")))
   and raises(lambda: SinjabRT(image_gap_mm=-1.0)) and raises(lambda: SinjabRT(chromatic="no"))
   and raises(lambda: SinjabRT(chromatic=True, media_dn=[-0.0006, -0.0006]))
   and raises(lambda: SinjabRT(chromatic=True, media_dn=("a", "b")))
   and raises(lambda: SinjabRT(n_iol=1.336)) and raises(lambda: SinjabRT(n_iol="1.47"))
   and not raises(lambda: SinjabRT(image_gap_mm=0.04, sa_pupil_mm=3.0))
   and raises(lambda: iol.IOLDesign("x", "biconvex", 1.55, -0.002))
   and raises(lambda: iol.IOLDesign("x", "equibiconvex", 1.30, -0.002)))

# 32. Every registered constant states a source and a unit
nosrc = [c.name for c in Cn.PHYSICS_CONSTANTS + Cn.DEVICE_CONVENTIONS if not (c.source.strip() and c.unit.strip())]
ok("constants: source and unit present", not nosrc, str(nosrc))

# Report
print("=" * 64)
npass = sum(c[1] for c in checks)
for name, passed, detail in checks:
    print(f"  [{'PASS' if passed else 'FAIL'}] {name:34s} {detail}")
print("=" * 64)
print(f"  {npass}/{len(checks)} checks passed")
sys.exit(0 if npass == len(checks) else 1)
