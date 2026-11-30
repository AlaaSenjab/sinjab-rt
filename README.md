# Sinjab-RT

A ray-tracing intraocular lens (IOL) power formula with one outcome-derived constant per lens model.

Sinjab-RT predicts post-operative refraction by tracing a paraxial model of the pseudophakic eye. Everything
except one lens-position constant per lens model comes from one of three sources: independent measurement,
physics, or the biometer's own published conversions. That constant, `delta_iol`, is solved on refractive
outcomes, as an A-constant is.

The separation is checked in code. `raytrace/constants.py` holds every constant with its source.
`assert_no_outcome_fitting()` fails if any of the following holds:

- a constant in the physics set is marked as fitted to outcomes, or as not independently measured;
- a device convention (keratometric index, axial-length conversion) is marked as fitted to outcomes;
- a constant is defined but not registered, or constants.py holds a number outside a registered constant;
- the lens-position coefficients the engine uses differ from the registered constants;
- an engine module refers to an outcome-fitted constant, to the outcome-fitted or device-convention lists or
  to the guard's own tables, or uses a device convention outside the eye model;
- an engine module uses dynamic attribute access or assigns to an attribute (a monkeypatch);
- an engine module contains a numeric literal that is not registered or listed as a numerical-method value
  (tolerances, brackets, iteration counts).

The last three checks are static scans of the source. They catch the ordinary ways a fitted number could
enter the code, not every possible way: for example, a value equal to an allowed numerical-method literal, or
arithmetic on registered values, would pass. The flags themselves are declarations, and each is only as good
as its cited source.

## The model

- **Cornea.** Two surfaces. The anterior radius is 337.5/K (the keratometric index 1.3375, inverted). The
  posterior radius is 0.843 times the anterior (measured on 11,088 corneas). Index 1.376, with the measured
  central corneal thickness.
- **Image plane.** The geometric length to the retinal pigment epithelium is recovered by inverting the
  biometer's axial-length conversion: 0.9571·AL + 1.3033 mm (Haigis). The photoreceptor image plane lies
  0.04 mm in front of it.
- **IOL.** Thick and equi-biconvex. Central thickness 0.189 + 0.025·max(P, 0) mm; index 1.55.
- **Lens position.** The optic centre lies at 0.58761 + 0.65337·ACD + 0.32957·LT + 0.03856·AL − `delta_iol`
  (mm). The coefficients are a least-squares fit of the measured post-operative optic-centre depth (CASIA2,
  87 eyes). No refraction enters that fit.
- **Refraction.** The far point at the spectacle plane (vertex 12 mm), plus 1/6 D for a 6 m refraction lane.
- **Media.** Aqueous and vitreous index 1.336.
- **Optics.** Paraxial. An optional finite-ray spherical-aberration term is available (`sa_pupil_mm`).

The axial-length conversion and the keratometric index are device conventions. They are kept apart from the
physics constants: the engine inverts them and does not fit them.

The image plane assumes the IOLMaster's axial-length conversion. For another biometer, check its conversion,
or set `retinal_offset` (mm, subtracted from AL) explicitly.

## What is here

- `raytrace/`, the engine:
  - `eye_model.py`: the two-surface cornea, the thick IOL and the image plane;
  - `paraxial.py`, `analytic.py`, `finite.py`: paraxial and finite-ray optics;
  - `elp.py`: the lens-position models;
  - `constants.py`: the constant registry with provenance, and the guard;
  - `formula.py`: the Sinjab-RT formula and its calibration.
- `guard.py`: runs the guard and the numerical gates.
- `run_all.py`: the numerical gates on their own.

## Install

Requires Python 3.9 or newer.

```
pip install -r requirements.txt
```

## Verify

```
python guard.py     # guard + numerical gates; exit code 0 means pass
python run_all.py   # the numerical gates on their own (23 checks)
```

## Use

```python
from raytrace.formula import SinjabRT

f = SinjabRT(delta_iol=-0.2)   # the per-lens constant, in mm

# IOL power for a target refraction (AL, ACD, LT in mm; K1, K2 in D; CCT in micrometres)
power = f.iol_power(AL=23.5, K1=43.0, K2=43.0, ACD=3.2, LT=4.5, CCT_um=545.0, target_rx=-0.25)

# predicted spherical-equivalent refraction for an implanted power
rx = f.predict_rx(AL=23.5, K1=43.0, K2=43.0, ACD=3.2, LT=4.5, P_iol=power, CCT_um=545.0)
```

Refractions are spherical equivalents as measured at the refraction lane. The default lane is 6 m. Set
`lane_m` to your lane distance, or `lane_m=None` for refraction at infinity.

Solve `delta_iol` for one lens model from your own outcomes. Pass arrays for eyes that all received that lens:

```python
f = SinjabRT().calibrate(AL, K1, K2, ACD, LT, P_iol, CCT_um, observed)
print(f.delta_iol)
```

`calibrate` finds the `delta_iol` at which the median of observed minus predicted refraction is exactly
zero.

- **Powers of one sign.** The solution is unique.
- **Powers of mixed signs.** The search window is scanned first. An error is raised unless exactly one
  solution is found.

`SinjabRT` is immutable. To get a copy with another value, use `f.with_delta(x)`.

## Changes in this version

This version changes the model and its defaults, and fixes errors in the earlier release. Predictions differ
from it. To reproduce the earlier formula's structure, see the options under "Defaults".

**Defaults** (all of `SinjabRT`, `Eye` and the `elp` functions):

- **Image plane.** The default is now plane D. The earlier `SinjabRT` put the image plane 0.14 mm in front of
  the displayed axial length (`RETINAL_THICKNESS_OFFSET` = +0.14 mm). The earlier `Eye` used the displayed
  axial length itself (offset 0).
  - `RETINAL_THICKNESS_OFFSET` is now −0.19 mm, behind the displayed axial length, and it is no longer a
    default anywhere.
  - Pass `retinal_offset=` (mm) to use a constant offset.
- **IOL.** Thick (`thick_iol=True`), placed by its optic centre with the new mode `"measured_centre"`.
  - The earlier default was a thin lens at the anterior-surface regression (`"measured_alp"`).
  - `iol_anchor="front"` places the front surface at the given position.
  - The defaults of `elp.elp_raw`, `elp.calibrate_delta_iol` and `SinjabRT.calibrate_to_elp` are now
    `"measured_centre"`. They were `"measured_alp"`, `"geometric"` and `"measured_alp"`.
- **IOL thickness.** The thickness is now 0.189 + 0.025·max(P, 0) mm (in vivo AS-OCT). It was
  0.30 + 0.025·max(P, 0). This affects the thick IOL and the finite-ray traces.
- **Refraction lane.** `target_rx` and `predict_rx` are now refractions measured at a 6 m lane: the far point
  plus 1/6 D.
  - At the same inputs, the recommended power for a target of 0 D is about 0.24 D higher than at infinity.
  - Pass `lane_m=None` for the earlier behaviour.
- **Anterior-surface regression intercept** (`"measured_alp"`, `elp_measured_alp`). The intercept is now the
  fitted −0.3745 mm, not the arbitrary 1.4725 mm. Its ELP is 1.85 mm shallower before `delta_iol`, which
  absorbs the difference.
- **`finite.solve_iol_power_finite`.** Its default image plane is now plane D (it was AL − 0.14 mm). A
  `bracket` argument is added, with a default of (−10, 60) D; the old fixed bracket was (5, 45) D. A failed
  trace raises an error.

**Fixes:**

- **Axial length.** It is now required wherever the lens position uses it. Earlier it was silently dropped,
  for example in `calibrate_to_elp`.
- **Calibration.** Now exact: `calibrate`. `calibrate_offset_to_outcomes`, a one-step approximation, is
  removed.
- **Spherical aberration.** Applied as an image-plane shift in both power solving and prediction. Earlier it
  was a mis-converted dioptric shift, applied in prediction only, with a 1.5 D cap.
- **Finite-ray IOL surfaces.** These use the thick-lens surface powers.
- **Focus solver.** It now works in vergence. The earlier residual had a pole, which the root finder could
  return as a solution.

**Errors instead of silent behaviour:**

- a missing central corneal thickness;
- a central corneal thickness given in millimetres;
- a missing (NaN) biometry value;
- an unknown lens-position mode;
- inputs of different lengths, including `observed` in `calibrate`;
- a non-unique `delta_iol`;
- a custom `coeffs` dict without exactly `b0`, `b_ACD`, `b_LT` and `b_AL` (set `b_AL` to 0 for a regression
  without AL). `b_age` is no longer supported.

**API changes:**

- **`SinjabRT`.**
  - It is now frozen: use `with_delta`.
  - `SinjabRT.elp(ACD, LT, AL)` requires AL.
  - `iol_power` and `predict_rx` require `CCT_um`.
- **`elp`.**
  - `elp_measured_alp(ACD, LT, AL, coeffs, delta_iol)` lost its `age` argument.
  - `MEASURED_ALP_COEFFS` lost its `b_age` and `resid_sd_mm` keys.
  - `elp_bag_mechanics` requires AL.
- **`constants`.**
  - `N_KERATOMETRIC` moved from the physics set to the device conventions, with `independently_measured`
    now False.
  - `N_GROUP_IOLMASTER` now has `outcome_fitted=False`. It is the biometer's scaling factor, calibrated
    against immersion ultrasound, not against refraction.
  - Standard deviations used in sensitivity analyses were corrected:
    - `Q_CORNEA_ANT`: 0.21 to 0.18;
    - `ELP_AXIAL_COEFF`: 0.04 to 0.0115 (its regression standard error);
    - `RETINAL_THICKNESS_OFFSET`: 0.011 to 0.02, with its range now (−0.25, −0.13).

## Citation

If you use this engine, please cite:

> Senjab A, Sinjab MM. Intraocular lens power prediction is limited by measurement rather than by formula
> design. Manuscript in preparation.

## License

Copyright 2026 Alaa Senjab.

Licensed under the Apache License, Version 2.0 (see `LICENSE`). You may use, modify and redistribute the
engine, including in commercial products, provided you keep the copyright and licence notices. The licence
includes an express patent grant, and the software is provided without warranty.

This engine is research software. It is not a medical device and has not been cleared or approved for
clinical use.
