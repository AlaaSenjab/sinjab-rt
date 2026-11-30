# Sinjab-RT

A ray-tracing intraocular lens (IOL) power formula with one outcome-derived constant per lens model.

This is research software. It is not a medical device, has not been cleared or approved for clinical use, and
must not be used to choose an implant for a patient.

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

The guard checks the registered constants. It does not check values you pass yourself: a lens-position
regression (`coeffs`), an IOL design (`optic`), or any other keyword argument of `SinjabRT`.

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

## The amended model

`SinjabRT.amended(lens)` is an amended model (the code calls it A2). The class defaults above are unchanged;
nothing uses the amended model unless you ask for it. It keeps the anterior cornea, the fixed posterior ratio, the
vertex, the lane, the paraxial trace and `delta_iol`, and changes five things. None of the values is fitted to
refraction. The code comments number its terms 1 to 7: the two lens optics are terms 4 and 5, the lens position is
term 7, and term 6 is the withdrawn option described below.

- **Axial length.** The plane D length is shortened by 0.09 mm. In the same eye the biometer reads 0.07 to
  0.11 mm less after the cataract is replaced by an IOL than before. The model reads this as an over-estimate of
  the phakic eye. The published studies do not settle which reading is in error, so the plausible range of this
  term includes 0.
- **Image plane.** 0.07 mm in front of the retinal pigment epithelium, in place of 0.04 mm. This takes the plane
  of focus to be the entrance of the foveal cone inner segments, which is an assumption.
- **Wavelength.** An IOL is labelled with its power at 546.07 nm in a medium of index 1.336 (ISO 11979-2). The
  optic is built under that condition and the eye is then traced at 570 nm: cornea 1.376 − 0.00096, aqueous
  and vitreous 1.336 − 0.00095, and the IOL index lowered by its own dispersion step. The 570 nm comes from a
  measurement in eight phakic eyes; taking 1.376 and 1.336 as 546 nm values is a convention (`media_dn` tests
  others).
- **Optic.** The lens model's own optic, from `raytrace/iol.py`:
  - `"vivinex"`: the manufacturer's radii and centre thickness at 10, 20 and 30 D (Nakajima 2016, PLoS One
    11:e0156227, Table 3), interpolated between them; index 1.5440;
  - `"sa60at"`: the posterior radius by power band from the manufacturer's cutting chart (as quoted in US
    patent 9,750,602), the anterior radius from the labelled power; index 1.5542;
  - `"acrysof"`, `"tecnis"`, `"envista"`, `"silicone"`: the equi-biconvex optic above with the material's
    catalogue index (1.5542, 1.47, 1.54, 1.413) and dispersion step;
  - `None`: the equi-biconvex optic at index 1.55.
- **Lens position.** The optic centre lies at 0.25612 + 0.65586·ACD + 0.32538·LT + 0.05088·AL − `delta_iol`
  (mm): the same 87 eyes and the same fit as above, with half the manufacturer's Vivinex centre thickness in
  the target (those eyes received Vivinex lenses).

A sixth change was considered and withdrawn: a posterior corneal radius that shortens with corneal thickness
(`cct_posterior=True`). The corneas the 0.843 ratio was measured on support its slope only at ordinary
thicknesses. It remains an option for sensitivity analyses and is not part of `amended()`.

**Status.** The amended model was developed on the same outcome dataset as the base model's evaluation, so its
accuracy there is exploratory. It has not been tested on independent data. It was fixed in this commit before
being scored on any outcome data that this project had not scored before. `REGISTRATION.txt` holds digests of
the analysis files fixed at the same time.

`delta_iol` must be solved for the model it is used with: a value solved with the base model does not carry
over to the amended model.

With a banded optic (`"sa60at"`) the predicted refraction steps by 0.06 to 0.25 D at each band edge. Predictions
for an implanted catalogue power are unaffected. `iol_power` is then not unique near a band edge, and at the edge
between 30 and 31 D some targets have no solution, which raises an error.

## What is here

- `raytrace/`, the engine:
  - `eye_model.py`: the two-surface cornea, the thick IOL and the image plane;
  - `iol.py`: IOL optic designs (radii and thickness for a labelled power) and their surface powers;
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
python run_all.py   # the numerical gates on their own (43 checks)
```

## Use

```python
from raytrace.formula import SinjabRT

f = SinjabRT(delta_iol=-0.2)   # an example value of the per-lens constant (mm), not one to use

# IOL power for a target refraction (AL, ACD, LT in mm; K1, K2 in D; CCT in micrometres)
power = f.iol_power(AL=23.5, K1=43.0, K2=43.0, ACD=3.2, LT=4.5, CCT_um=545.0, target_rx=-0.25)

# predicted spherical-equivalent refraction for an implanted power
rx = f.predict_rx(AL=23.5, K1=43.0, K2=43.0, ACD=3.2, LT=4.5, P_iol=power, CCT_um=545.0)
```

Refractions are spherical equivalents as measured at the refraction lane. The default lane is 6 m. Set
`lane_m` to your lane distance, or `lane_m=None` for refraction at infinity.

Solve `delta_iol` for one lens model from your own outcomes. Pass arrays for eyes that all received that lens
(`AL`, `K1`, `K2`, `ACD`, `LT`, `P_iol`, `CCT_um` and the observed refractions `observed` are your arrays):

```python
f = SinjabRT().calibrate(AL, K1, K2, ACD, LT, P_iol, CCT_um, observed)
print(f.delta_iol)
```

`calibrate` finds the `delta_iol` at which the median of observed minus predicted refraction is exactly
zero.

- **Powers of one sign.** The solution is unique.
- **Powers of mixed signs.** The search window is scanned first. An error is raised unless exactly one
  solution is found. The message says whether there is none or more than one.

`SinjabRT` is immutable. To get a copy with another value, use `f.with_delta(x)`.

The amended model for a lens, calibrated the same way (with the same arrays):

```python
f = SinjabRT.amended("sa60at").calibrate(AL, K1, K2, ACD, LT, P_iol, CCT_um, observed)
rx = f.predict_rx(AL=23.5, K1=43.0, K2=43.0, ACD=3.2, LT=4.5, P_iol=21.0, CCT_um=545.0)
```

An unknown lens name raises an error; a lens is never given the generic optic silently. Pass `None` for a lens
of unknown material.

To use a lens-position regression fitted on another cohort, pass
`coeffs=elp.RegressionCoeffs(b0, b_ACD, b_LT, b_AL)`, or `elp.as_regression_coeffs(mapping)` for a mapping
with exactly those four keys. It applies to the regression modes `"measured_centre"`, `"measured_centre_a2"`
and `"measured_alp"`. Fit it on measured post-operative lens position, not on refraction: the guard checks
only the registered coefficients, not the ones you pass.

## Changes in this version

This version changes the model and its defaults, and fixes errors in the earlier release. Predictions differ
from it. To reproduce the earlier formula's structure, see the options under "Defaults".

**Added since the first commit of this version (7a8fa6c).** The base model's predictions are unchanged by these.

- The amended model: `SinjabRT.amended(lens)`, the module `raytrace/iol.py`, the lens-position mode
  `"measured_centre_a2"`, and the options `axial_overread_mm`, `image_gap_mm`, `chromatic`, `media_dn`,
  `cct_posterior` and `optic` on `SinjabRT` and `Eye` (all off by default).
- `coeffs` takes an `elp.RegressionCoeffs`; a plain mapping raises an error (use `elp.as_regression_coeffs`).
- The anterior-surface slopes are the unrounded fit (see below).
- `n_iol` is checked when the model is built: it must be a number above the aqueous index.
- The anterior-surface intercept is −0.37449 mm (it was −0.3745). `elp_raw` with an empty `coeffs`, or with
  `coeffs` and a mode that is not a regression, raises an error.
- 43 numerical gates (23 in the first commit of this version), including one per term of the amended model, a
  table of every optic design and a trace with optics written out from the registered numbers alone.
- `guard.py` prints the full output of the gates when one fails.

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
  - At the same inputs, the computed power for a target of 0 D is about 0.24 D higher than at infinity.
  - Pass `lane_m=None` for the earlier behaviour.
- **Anterior-surface regression** (`"measured_alp"`, `elp_measured_alp`).
  - The intercept is now the fitted −0.37449 mm, not the arbitrary 1.4725 mm. Its ELP is about 1.85 mm
    shallower before `delta_iol`, which absorbs the difference.
  - The slopes are now the unrounded fit: 0.66272 (ACD), 0.31880 (LT) and 0.06480 (AL). They were 0.66,
    0.32 and 0.065. `ELP_AXIAL_COEFF` also sets the axial-length term of `"bag_mechanics"`.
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
- a `delta_iol` that does not exist or is not unique;
- a custom `coeffs` dict without exactly `b0`, `b_ACD`, `b_LT` and `b_AL` (set `b_AL` to 0 for a regression
  without AL). `b_age` is no longer supported.

**API changes:**

- **`SinjabRT`.**
  - It is now frozen: use `with_delta`.
  - `SinjabRT.elp(ACD, LT, AL)` requires AL.
  - `iol_power` and `predict_rx` require `CCT_um`.
  - A new `coeffs` argument takes a custom lens-position regression.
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

The first commit of this version (7a8fa6c) still had the rounded anterior-surface slopes and no `coeffs`
argument. The base model (`"measured_centre"`, the class defaults) is unchanged since then.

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
