# Sinjab-RT

A zero-outcome-fitted, ray-tracing intraocular lens (IOL) power formula.

Sinjab-RT predicts post-operative refraction by ray-tracing the pseudophakic eye
from first-principles optics. Every optical and anatomical constant is an
independent published measurement, and no shape or structural coefficient is
fitted to refractive outcomes. The only outcome-derived quantity is the single
per-lens location offset (the A-constant equivalent that every IOL formula uses).

That separation is enforced in code: `raytrace/constants.py` carries an
`assert_no_outcome_fitting()` guard that fails if any physics constant is marked
as fitted to outcomes. You can run it yourself (see Verify below).

For the method, the same-eye benchmark, and the measurement-floor analysis, see
the accompanying paper (citation below).

## What is here

- `raytrace/` - the engine:
  - `eye_model.py` - the two-surface cornea and thick-IOL pseudophakic eye
  - `paraxial.py`, `analytic.py`, `finite.py` - paraxial and finite-ray optics (with a spherical-aberration correction)
  - `elp.py` - the effective-lens-position model
  - `constants.py` - the constant registry with provenance, and the no-outcome-fitting guard
  - `formula.py` - the Sinjab-RT formula itself
- `guard.py` - runs the no-outcome-fitting guard plus the numerical gates
- `run_all.py` - the numerical regression suite for the engine

## Install

Requires Python 3.9 or newer.

```
pip install -r requirements.txt
```

## Verify (the zero-fit claim is checkable)

```
python guard.py     # purity guard + numerical gates; exit code 0 means pass
python run_all.py   # the numerical gates on their own (9 checks)
```

`guard.py` confirms that no constant in the engine is fitted to refractive
outcomes, and that the engine reproduces its analytic and round-trip references.

## Use

```python
from raytrace.formula import SinjabRT

f = SinjabRT(delta_iol=-0.5)   # the single per-lens calibration scalar, in mm

# recommended IOL power for emmetropia, from biometry
# (AL, ACD, LT in mm; K1, K2 in D; CCT in micrometres)
power = f.iol_power(AL=23.5, K1=43.0, K2=43.0, ACD=3.2, LT=4.5, CCT_um=545.0)

# predicted spherical-equivalent refraction at a chosen implanted power
rx = f.predict_rx(AL=23.5, K1=43.0, K2=43.0, ACD=3.2, LT=4.5, P_iol=power, CCT_um=545.0)
```

`delta_iol` is the one outcome-derived scalar (mathematically identical to the
labeled A-constant). Calibrate it per IOL model with `SinjabRT.calibrate_to_elp(...)`,
or to a cohort's outcomes with `calibrate_offset_to_outcomes(...)`.

## Citation

If you use this engine, please cite:

> Senjab A, de Rosa G, Romano M, Sinjab M. Intraocular Lens Power Is
> Measurement-Limited, Not Formula-Limited: A Zero-Fit Ray-Tracing Formula
> Reaches the State-of-the-Art Band. (Journal, year, and DOI to be added on publication.)

## License

Copyright 2026 Alaa Senjab.

Licensed under the Apache License, Version 2.0 (see `LICENSE`). You may use, modify
and redistribute the engine, including in commercial products, provided you keep the
copyright and licence notices. The licence includes an express patent grant, and the
software is provided without warranty.

This engine is research software. It is not a medical device and has not been
cleared or approved for clinical use.
