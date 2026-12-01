"""
Provenance-tracked physical constants for the ray-traced eye model.

THE RULE
--------
Every constant carries a source and an `independently_measured` flag. A constant is
*legitimate* only if it is fixed by data INDEPENDENT of refractive outcomes
(optics, cadaver/imaging anatomy, population biometry). A constant tuned to minimize
IOL/refraction prediction error is FORBIDDEN: mark it `independently_measured=False`
and `outcome_fitted=True`; `assert_no_outcome_fitting()` refuses it in the physics set and refuses any
reference to it from the engine modules.

Values flagged provisional require source verification.
Device conventions (keratometric index, the biometer's axial-length conversion) are kept apart from the physics
set: the engine inverts them, never fits them.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Constant:
    name: str
    value: float
    unit: str
    source: str
    independently_measured: bool          # measured independent of IOL outcomes?
    outcome_fitted: bool = False          # tuned to refractive outcomes? (forbidden as physics)
    sd: float | None = None               # population SD, if known
    sensitivity_range: tuple | None = None  # plausible range for sensitivity analysis
    provisional: bool = False             # value not yet source-verified
    notes: str = ""

    def __float__(self) -> float:
        return float(self.value)


# ── Refractive indices (phase, visible ~ 555 nm) ─────────────────────────────
N_AIR       = Constant("n_air", 1.0, "-", "definition", True)
N_CORNEA    = Constant("n_cornea", 1.376, "-", "Gullstrand / Liou-Brennan 1997", True,
                       notes="corneal stroma phase index, visible")
N_AQUEOUS   = Constant("n_aqueous", 1.336, "-", "Gullstrand", True)
N_VITREOUS  = Constant("n_vitreous", 1.336, "-", "Gullstrand", True)
N_IOL_ACRYLIC = Constant("n_iol_acrylic", 1.55, "-", "Alcon SN60WF hydrophobic acrylic (datasheet)",
                         True, sensitivity_range=(1.46, 1.55),
                         notes="material index varies by IOL; override per IOL model where the manufacturer's value is known")

# Keratometric index: the FICTION used by keratometers to fold both corneal surfaces
# into one. NOT a physics index; we keep it only to convert legacy K readings.
N_KERATOMETRIC = Constant("n_keratometric", 1.3375, "-", "keratometer calibration convention",
                          False, notes="DEVICE CONVENTION (not physics, not outcome-fitted): inverted once to recover "
                                       "the anterior corneal radius, R = (n_k - 1)·1000/K = 337.5/K")

# ── Corneal geometry priors ──────────────────────────────────────────────────
# Posterior/anterior corneal radius ratio, measured directly on 11,088 corneas (figshare 19636881).
# Literature cross-checks: Fam & Lim 2007 and Ho 2008 report the anterior/posterior ratio, about 1.22
# (= posterior/anterior 0.82).
POST_ANT_CORNEAL_RATIO = Constant(
    "post_ant_corneal_ratio", 0.843, "-",
    "Langenbucher cwchord figshare 19636881 (11,088 measured of 11,277 rows, direct Scheimpflug/OCT); cf Fam & Lim 2007, Ho 2008", True,
    sd=0.0255, sensitivity_range=(0.799, 0.875),
    notes="Measured on 11,088 eyes: Rp/Ra "
          "mean 0.843, Ra-independent (corr -0.09) -> one population ratio valid for VIRGIN corneas. "
          "BREAKS post-LASIK (Rp decouples from Ra) -> use measured posterior radius there.")
LCA_DIOPTERS = Constant(
    "longitudinal_chromatic_aberration", 0.72, "D", "Llorente 2003 (Optom Vis Sci; 787 vs 543 nm focus shift, n=36)", True,
    sensitivity_range=(0.70, 0.75),
    notes="780nm->550nm focus shift. PHYSICAL (independent). Distinct from the clinical 0.7D "
          "outcome-fitted 'chromatic adjustment' which is FORBIDDEN as physics. NOT USED by the engine "
          "(eye_model/finite/formula trace at a single wavelength); registry entry only. [source corrected "
          "2026-11-29: was attributed to Atchison 2003]")
Q_CORNEA_ANT = Constant(
    "Q_cornea_anterior", -0.26, "-", "Kiely 1982 (p = 0.74 +/- 0.18)", True, sd=0.18,
    sensitivity_range=(-0.47, 0.05), notes="anterior corneal asphericity (prolate)")

# ── Crystalline-lens geometry priors (population; for capsular-bag ELP) ───────
LENS_ANT_RADIUS = Constant("lens_anterior_radius", 10.0, "mm", "Dubbelman 2003 / Rosales 2006 (Scheimpflug)",
                           True, sd=1.0, notes="age-dependent +0.01mm/yr; ~9.9mm at cataract age")
LENS_POST_RADIUS = Constant("lens_posterior_radius", 5.35, "mm", "Rosen & Augusteyn 2006 (cadaver)", True,
                            sd=0.14, notes="age-stable")
LENS_EQ_DIAMETER = Constant("lens_equatorial_diameter", 9.3, "mm", "Rydberg MRI / Rosen 2006 cadaver", True,
                            sd=0.3,
                            notes="NOT predictable from WTW/AL/ACD (r<0.2): a population constant.")
# The measurable bag-mechanics ELP signal: lens equatorial plane (SS-OCT) predicts post-op ACD.
LENS_EQ_PLANE = Constant("lens_equatorial_plane", 4.89, "mm", "Yoo 2019 (SS-OCT, n=104; PMID 30236773)", True,
                         sensitivity_range=(4.81, 4.97),
                         notes="correlates with post-op ACD r=0.57-0.63, R2=0.67-0.82. THE physics-ELP "
                               "predictor, but requires SS-OCT lens imaging.")
N_LENS = Constant("n_lens", 1.41, "-", "ARGOS / Beck-Ferrier 1998 (interferometric)", True,
                  sensitivity_range=(1.39, 1.43), notes="crystalline lens, age-dependent (pre-op only)")

# ── Capsular-bag ELP mechanics (Satou 2019, BMRI 3458548, n=79; MEASURED lens geometry + post-op IOL pos) ──
# These structure the ELP physically: ELP = c_bag·(ACD + f_eq·LT) + b_AL·(AL−AL_ref) + δ_IOL.
LENS_EQUATORIAL_FRACTION = Constant(
    "lens_equatorial_fraction", 0.324, "-", "Satou 2019 (AS-OCT, n=79): (ESD−ASD)/LT", True, sd=0.05,
    notes="anterior-lens-surface -> bag EQUATORIAL plane, as a fraction of lens thickness (geometry). "
          "ESD = ACD + f_eq·LT positions the capsular-bag equator from measurable biometry.")
CAPSULAR_BAG_CONTRACTION = Constant(
    "capsular_bag_contraction", 0.549, "-", "Satou 2019 (AS-OCT, n=79): slope of post-op IOL center vs ESD", True,
    sd=0.08, sensitivity_range=(0.45, 0.65),
    notes="IRREDUCIBLE measured biomechanics: the contracted bag regresses the IOL toward center, so the "
          "IOL follows the equatorial plane with slope <1 (0.549). CANNOT be derived from pure geometry; "
          "even with perfect lens imaging this factor must be MEASURED. This is why no first-principles "
          "(pure-geometry) ELP exists. Independent of refraction (measured IOL position).")
ELP_AXIAL_COEFF = Constant(
    "elp_axial_coeff", 0.06480, "-", "directly-measured post-op lens position vs AL (Casia2, n=87)", True,
    sd=0.0115, notes="FRONT-surface regression slope on AL (OLS, 5 decimals; was 0.065); sd = OLS standard error (was 0.04). "
                     "Longer eyes seat the IOL deeper (measured anatomy, not refraction).")
ELP_ACD_COEFF = Constant(
    "elp_acd_coeff", 0.66272, "-", "directly-measured post-op lens position vs ACD (Casia2, n=87, R²=0.75)", True,
    sd=0.0614, notes="FRONT-surface regression slope on ACD (OLS, 5 decimals; was 0.66); sd = OLS standard error. Not fitted to refraction.")
ELP_LT_COEFF = Constant(
    "elp_lt_coeff", 0.31880, "-", "directly-measured post-op lens position vs LT (Casia2, n=87, R²=0.75)", True,
    sd=0.0478, notes="FRONT-surface regression slope on LT (OLS, 5 decimals; was 0.32); sd = OLS standard error. Not fitted to refraction.")
ELP_FRONT_INTERCEPT = Constant(
    "elp_front_intercept", -0.37449, "mm", "OLS intercept of the front-surface regression (Casia2, n=87)", True,
    sd=0.4222, notes="Degenerate with δ_IOL. Front regression (mode measured_alp): IOL anterior-surface depth.")

# ── Optic-centre lens-position regression: the CANONICAL placement ────────────────────────────────
# OLS on the 87 Casia2 eyes (figshare 22736687): target = post-op anterior-surface depth (AQD + CCT) plus half the
# IOL central thickness t(P) below, i.e. the measured optic-centre depth. Predictors ACD, LT, AL (IOLMaster 700).
# No refraction enters the fit. Residual SD 0.1445 mm. The thick IOL is placed with its optic centre here.
ELP_CENTRE_INTERCEPT = Constant("elp_centre_intercept", 0.58761, "mm",
                                "OLS intercept, optic-centre regression (Casia2 figshare 22736687, n=87)", True,
                                sd=0.41374, notes="degenerate with δ_IOL")
ELP_CENTRE_ACD_COEFF = Constant("elp_centre_acd_coeff", 0.65337, "-",
                                "optic-centre regression slope on ACD (Casia2, n=87)", True, sd=0.06013)
ELP_CENTRE_LT_COEFF = Constant("elp_centre_lt_coeff", 0.32957, "-",
                               "optic-centre regression slope on LT (Casia2, n=87)", True, sd=0.04688)
ELP_CENTRE_AL_COEFF = Constant("elp_centre_al_coeff", 0.03856, "-",
                               "optic-centre regression slope on AL (Casia2, n=87)", True, sd=0.01127)
ELP_AL_REF = Constant("elp_al_reference", 23.5, "mm", "reference AL of the bag-mechanics form (absorbed by δ_IOL)", True,
                      notes="centring constant only; any value gives the same predictions after δ calibration")

# ── Retinal / axial-length corrections ───────────────────────────────────────
# Axial distance between the end of the biometer's displayed axial length and the photoreceptor image plane.
# SIGN CONVENTION (engine): vitreous length = AL - retinal_offset - ELP, so a POSITIVE value puts the image
# plane IN FRONT of the displayed AL and a NEGATIVE value puts it BEHIND.
# The displayed optical AL (IOLMaster 500/700, LenStar) is ultrasound-compatible: the optical path is converted
# to the distance an immersion A-scan reports (Haigis 2000), and immersion ultrasound ends at the vitreoretinal
# interface (internal limiting membrane). The light is absorbed in the photoreceptor outer segments, which at
# the foveal centre lie about 0.19 mm deeper than the ILM:
#   - ILM to photoreceptor inner/outer segment junction at the foveal centre: 182 +/- 23 um (Chan 2006,
#     Stratus OCT, n=37), plus half the outer-segment band, 24 um / 2 (Wang 2023, Spectralis, n=2,213)
#     -> 0.194 mm;
#   - ILM to Bruch's membrane at the foveal centre: 227 +/- 23 um (Grover 2009, Spectralis, n=50), minus the
#     RPE/Bruch's complex and half the outer segments (about 0.04 mm) -> about 0.19 mm.
# So the image plane is about 0.19 mm BEHIND the displayed AL -> retinal_offset = -0.19 mm. This matches the
# anatomical retinal-thickness terms of the classical formulas (Holladay 1: +0.2 mm added to AL; SRK/T RETHICK
# 0.65696 - 0.02029*AL = +0.18 mm at 23.5 mm), which also add the retina to an ultrasound AL.
# [CORRECTED 2026-11-29: the earlier value +0.14 mm assumed the displayed AL ends at the RPE and subtracted
#  a photoreceptor-band thickness, which put the image plane 0.14 mm in FRONT of the measured AL. Both the
#  sign and the size were wrong.]
# CAUTION: the Wang-Koch AL adjustment is fitted to refractive outcomes and is excluded. Cooke's CMAL is a different
# thing: a regression of the sum-of-segments (optical) length on AL and lens thickness (Cooke and Cooke 2019,
# J Cataract Refract Surg 45:351), not fitted to refraction. It is not used here: its AL slope (0.9586) is the slope
# plane D already has (0.9571), and what it adds is a lens-thickness term.
# [2026-11-30] The CANONICAL image plane is now plane D (below), which inverts the device's own AL
# conversion. This constant offset remains available (Eye(retinal_offset=...)) as a documented alternative.
RETINAL_THICKNESS_OFFSET = Constant(
    "retinal_thickness_offset", -0.19, "mm",
    "ultrasound-compatible AL ends at the ILM (Haigis 2000); foveal ILM-to-photoreceptor depth: "
    "Chan 2006 (Stratus, n=37), Grover 2009 (Spectralis, n=50), Wang 2023 (Spectralis, n=2,213; PMC10070240)",
    True, sd=0.02, sensitivity_range=(-0.25, -0.13),
    notes="Negative = photoreceptor image plane BEHIND the displayed (ultrasound-compatible) AL. sd = between-eye "
          "SD of foveal thickness (about 20 um). Range: -0.13 (outer layers only) to -0.25 (to Bruch's membrane "
          "plus calibration uncertainty of the ultrasound-compatible AL). Physical only; NOT the Wang-Koch "
          "outcome-fitted AL adjustment.")

# The 1.3549 of the IOLMaster conversion (laser about 780 nm). It is the mean group index of the Gullstrand eye
# (lens 3.60 mm at 1.4070; Hitzenberger, as tabulated by Haigis 2000, Graefes 238:765, Table 1), used as a fixed
# scaling factor of the optical path. With the same segment indices the average cataract eye of that table (lens
# 4.48 mm) has a mean index of 1.3574. So 1.3549 is a DEVICE CONVENTION, not the index of the eye measured: it is
# kept out of PHYSICS_CONSTANTS and the engine does not use it directly (plane D uses the published conversion
# below, whose slope and intercept are what was calibrated against immersion ultrasound).
N_GROUP_IOLMASTER = Constant("n_group_iolmaster", 1.3549, "-",
                             "mean group index of the Gullstrand eye at 780 nm (Haigis 2000, Table 1); the "
                             "IOLMaster's scaling factor",
                             independently_measured=False, outcome_fitted=False,
                             notes="scaling factor of the optical path (Haigis DGII 2013: 'not a refractive index ... "
                                   "must not be changed'); a biometer convention, not the index of the eye measured "
                                   "(1.3574 for the average cataract eye with the same segment indices). Nothing in "
                                   "it is fitted to refraction")

# ── Image plane D: invert the IOLMaster's ultrasound-compatible AL conversion (canonical) ─────────────
# The optical biometer measures the optical path length (OPL) to the retinal pigment epithelium and displays
# AL = (OPL/1.3549 - 1.3033)/0.9571 (Haigis 2000; Haigis, DGII Jahresband 2013: calibrated against simultaneous
# segment-wise immersion ultrasound; the IOLMaster 700 reproduces the IOLMaster 500, FDA K143275, Akman 2016).
# Plane D takes the geometric length to the RPE as OPL/1.3549 = 0.9571·AL + 1.3033 and puts the photoreceptor
# image plane RPE_IMAGE_GAP in front of it. The two numbers are the device's published conversion, calibrated
# against ultrasound, not against refraction; they are inverted, not fitted. That OPL/1.3549 is the geometric
# length is this model's reading, not a statement of the source: 1.3549 belongs to the Gullstrand eye, and an eye
# with a thicker lens is shorter than OPL/1.3549 (see AXIAL_OVERREAD).
HAIGIS_AL_SLOPE = Constant("haigis_al_slope", 0.9571, "-",
                           "Haigis 2000 (Graefes 238:765); Haigis DGII Jahresband 2013 (ALZeiss = 0.7711·OPL - 1.3617)", False,
                           notes="device conversion inverted by plane D; calibrated against immersion ultrasound")
HAIGIS_AL_INTERCEPT = Constant("haigis_al_intercept", 1.3033, "mm",
                               "Haigis 2000 (Graefes 238:765); Haigis DGII Jahresband 2013", False,
                               notes="device conversion inverted by plane D; calibrated against immersion ultrasound")
RPE_IMAGE_GAP = Constant(
    "rpe_image_gap", 0.04, "mm",
    "foveal cone outer-segment length 35 +/- 3 um (31 to 40; Domdei 2023, IOVS 64(15):11, n=10) plus the "
    "outer-segment-tip to RPE distance", True, sensitivity_range=(0.02, 0.06),
    notes="photoreceptor image plane (inner/outer-segment junction) in front of the RPE")

# ── Refraction distance (data protocol) ───────────────────────────────────────────────────────────────
# Both cohorts measured refraction with trial lenses at a 6 m lane (figshare 22093019 and 22736687 records). A
# pseudophakic eye cannot accommodate, so the measured refraction is the far-point refraction plus 1/L.
REFRACTION_LANE = Constant("refraction_lane", 6.0, "m",
                           "trial-frame refraction lane of the calibration and lens-position cohorts (figshare 22093019, 22736687)",
                           True, notes="data protocol, not fitted; SinjabRT(lane_m=None) predicts at infinity")

# ── IOL central thickness vs labelled power (thick-lens variant and finite-ray IOL surfaces) ──
# Barzanouni 2022 (J Ophthalmic Vis Res; OCT with an anterior-segment module and its built-in caliper, in vivo,
# 97 eyes, AcrySof SA60AT +11 to +35 D, R^2 = 0.985; the paper notes that thicknesses differ between devices):
# P = 0.04 * t(um) - 7.56  ->  t(mm) = 0.189 + 0.025 * P.  [replaces an unsourced 0.30 + 0.025*P, 2026-11-29]
IOL_THICKNESS_INTERCEPT = Constant("iol_thickness_intercept", 0.189, "mm",
                                   "Barzanouni 2022 (AS-OCT, n=97, SA60AT): t = (P + 7.56)/0.04 um", True,
                                   notes="central thickness at 0 D; minus lenses use this value (their minimum).")
IOL_THICKNESS_SLOPE = Constant("iol_thickness_slope", 0.025, "mm/D",
                               "Barzanouni 2022 (AS-OCT, n=97, SA60AT): 25 um per dioptre", True)

# ══ Amended model A2 ══════════════════════════════════════════════════════════════════════════════════
# Each value below comes from the literature (direct measurement or optics), from published manufacturer
# design data, or from first principles. None is fitted to refraction. The base model (the SinjabRT defaults) uses none of them;
# SinjabRT.amended() uses all of them except the corneal-thickness rule (term 6). That rule was registered with the
# amendment and withdrawn after verification, before any confirmatory test: it was first seen as a trend in
# refraction residuals, and the corneas its ratio comes from support its slope only at ordinary thicknesses. It
# remains an option of the engine (cct_posterior) for sensitivity analyses.

# Term 1. In the same eye the biometer reads a shorter axial length after the cataract is replaced by an IOL than
# before: 0.07 to 0.11 mm in the device's pseudophakic mode. The registered value is that difference. On the
# DISPLAYED scale the studies do not decide which of the two readings is in error (Olsen and Thorwest 2005 and
# Prinz 2006 against Zhang 2021). On the scale this model uses (plane D, OPL/1.3549) the sign is not open: with
# the segment indices of Haigis 2000 (Table 1) the average cataract eye is 0.044 mm shorter than OPL/1.3549, and the
# optical path of an eye falls by more at surgery than that table's lens predicts (displayed length minus 0.18 to
# minus 0.21 mm in phakic mode against minus 0.11 predicted from Haigis 2001), which puts the over-read at 0.11 to
# 0.14 mm if the eye does not shorten (0.085 to 0.164 for vitreous group indices 1.3430 to 1.3460). A value of 0
# has no support; 0.09 is at the low end.
AXIAL_OVERREAD = Constant(
    "axial_overread", 0.09, "mm",
    "difference between the phakic and the pseudophakic-mode axial length of the same eye: Zhang 2021 (TVST, "
    "PMC8161700; IOLMaster 700, 305 eyes; -0.10 +/- 0.09), De Bernardo 2018 (-0.10 +/- 0.08) and 2022 (-0.11); "
    "Olsen and Thorwest 2005 (0.08), Prinz 2006 (0.07) and Chang 2009 (0.10) from their abstracts", True, sensitivity_range=(0.044, 0.164),
    notes="subtracted from the plane D length. The value is the measured difference of the two displayed readings "
          "(0.09 mm displayed is 0.086 mm of converted length). The range is the over-read of OPL/1.3549 computed "
          "from Haigis 2000 and 2001 and the before-and-after readings: at least 0.044 mm, 0.11 to 0.14 mm with the "
          "observed fall of the optical path, 0.164 mm at most. The value was registered before those two papers "
          "were read in full and has not been changed.")

# Term 2. The amended model takes the plane of focus to be the entrance of the foveal cone inner segments (the
# external limiting membrane), 70 um in front of the apical surface of the RPE. That the eye focuses there, and
# that the biometer's signal comes from that RPE surface, are assumptions.
INNER_SEGMENT_IMAGE_GAP = Constant(
    "inner_segment_image_gap", 0.07, "mm",
    "external limiting membrane to the apical RPE at the foveal centre: inner-segment myoid 14 + ellipsoid 20 + "
    "outer segment 35 + supracone space 1 um (Spaide and Curcio 2011, Retina 31:1609, Table 1: a scale model "
    "assembled from histology, no SD); foveal inner-segment length 34 um in vivo (Srinivasan 2022, TVST 11(9):3); "
    "at the foveal centre the cone aperture lies proximal to the membrane (Hoang 2002, Vis Neurosci 19:395, "
    "abstract)", True, sensitivity_range=(0.035, 0.10),
    notes="image plane of the amended model in front of the RPE signal; RPE_IMAGE_GAP (0.04) is the base model's value")

# Term 3. An IOL is labelled with its paraxial power at 546.07 nm in a medium of index 1.336 at 35 C
# (ISO 11979-2); an eye viewing white light is focused for about 570 nm (measured in eight phakic eyes; no
# measurement in pseudophakic eyes was found). The corneal and aqueous indices 1.376 and 1.336 are taken as
# label-wavelength values (the ISO sentence covers the label medium only). The source of the dispersion steps
# assigns 1.376 and 1.336 to 555 nm (Atchison and Smith 2005, p. 34); anchored there the steps to 570 nm are
# -0.00059 (cornea) and -0.00058 (aqueous), which the caller can test with Eye(media_dn=...). The registered
# steps are kept.
IOL_LABEL_WAVELENGTH = Constant(
    "iol_label_wavelength", 546.07, "nm",
    "ISO 11979-2 Annex A and the ISO 11979-1 definition of dioptric power (in situ, 35 C, medium 1.336)", True,
    notes="documentation of the label condition; the engine uses the index steps below")
REFRACTION_FOCUS_WAVELENGTH = Constant(
    "refraction_focus_wavelength", 570.0, "nm",
    "wavelength in focus for white light, 569 nm (SE 3.6) at a 3 mm pupil in eight cyclopleged phakic eyes (Coe, "
    "Bradley and Thibos 2014, Optom Vis Sci 91:1167, abstract)", True,
    sensitivity_range=(555.0, 589.3), notes="documentation; the engine uses the index steps below")
DN_CORNEA_FOCUS = Constant(
    "dn_cornea_label_to_focus", -0.00096, "-",
    "Cauchy dispersion of the cornea (Atchison and Smith 2005, J Opt Soc Am A 22:29, Table 5; the same coefficients "
    "in Hastings 2024, J Vis, PMC11246097, Appendix B): 546.07 to 570 nm, -0.000964; the same step whichever "
    "wavelength 1.376 is taken to hold at", True)
DN_AQUEOUS_FOCUS = Constant(
    "dn_aqueous_label_to_focus", -0.00095, "-",
    "Cauchy dispersion of the aqueous (Atchison and Smith 2005, Table 5; the same coefficients in Hastings 2024, "
    "Appendix B): 546.07 to 570 nm, -0.000948", True,
    notes="used for the vitreous too (its own step is -0.00093)")

# Terms 4 and 5. Optic designs. The radii describe the optic at the label wavelength in the label medium.
# Hoya Vivinex (XC1, XY1): the manufacturer's radii and centre thickness at three powers, as reported by
# Nakajima 2016 (PLoS One 11:e0156227, Table 3). The three triplets give 10.00, 20.00 and 30.00 D in 1.336 only
# at an index of 1.5440 (measured: 1.5449 +/- 0.0002 at 555 nm, dry, 25 C).
VIVINEX_POWER_1 = Constant("vivinex_design_power_1", 10.0, "D", "Nakajima 2016 Table 3 (manufacturer's data)", True)
VIVINEX_POWER_2 = Constant("vivinex_design_power_2", 20.0, "D", "Nakajima 2016 Table 3 (manufacturer's data)", True)
VIVINEX_POWER_3 = Constant("vivinex_design_power_3", 30.0, "D", "Nakajima 2016 Table 3 (manufacturer's data)", True)
VIVINEX_RA_1 = Constant("vivinex_anterior_radius_10D", 34.71, "mm", "Nakajima 2016 Table 3 (manufacturer's data)", True)
VIVINEX_RA_2 = Constant("vivinex_anterior_radius_20D", 18.85, "mm", "Nakajima 2016 Table 3 (manufacturer's data)", True)
VIVINEX_RA_3 = Constant("vivinex_anterior_radius_30D", 12.95, "mm", "Nakajima 2016 Table 3 (manufacturer's data)", True)
VIVINEX_RP_1 = Constant("vivinex_posterior_radius_10D", 51.80, "mm", "Nakajima 2016 Table 3 (manufacturer's data)", True)
VIVINEX_RP_2 = Constant("vivinex_posterior_radius_20D", 23.10, "mm", "Nakajima 2016 Table 3 (manufacturer's data)", True)
VIVINEX_RP_3 = Constant("vivinex_posterior_radius_30D", 14.80, "mm", "Nakajima 2016 Table 3 (manufacturer's data)", True)
VIVINEX_T_1 = Constant("vivinex_centre_thickness_10D", 0.50, "mm", "Nakajima 2016 Table 3 (manufacturer's data)", True)
VIVINEX_T_2 = Constant("vivinex_centre_thickness_20D", 0.58, "mm", "Nakajima 2016 Table 3 (manufacturer's data)", True)
VIVINEX_T_3 = Constant("vivinex_centre_thickness_30D", 0.79, "mm", "Nakajima 2016 Table 3 (manufacturer's data)", True)
VIVINEX_N_LABEL = Constant(
    "vivinex_index_label", 1.5440, "-",
    "the index at which the manufacturer's radii and thicknesses (Nakajima 2016 Table 3) give the labelled powers "
    "in a medium of 1.336", True, sensitivity_range=(1.5440, 1.5480),
    notes="design-consistent index; catalogue value 1.548, measured 1.5449 at 555 nm dry at 25 C")
VIVINEX_DN_FOCUS = Constant(
    "vivinex_dn_label_to_focus", -0.0020, "-",
    "three-term Cauchy curve through the XY-1's indices measured at 561, 690 and 840 nm (Nakajima 2016, Table 5), "
    "extrapolated to 546.07 nm: step to 570 nm; Abbe number 39 (the manufacturer's 36.9 gives -0.0021)", True)

# Alcon AcrySof SA60AT: posterior radius by power band from the manufacturer's cutting chart as quoted in Olsen,
# US 9,750,602 (index 1.5542 at 550 nm); the anterior radius follows from the labelled power, the centre
# thickness from the in vivo law above (Barzanouni 2022, this lens).
SA60AT_RP_BAND_1 = Constant("sa60at_posterior_radius_6_to_9p5D", 75.0, "mm",
                            "Alcon cutting chart quoted in Olsen, US 9,750,602", True)
SA60AT_RP_BAND_2 = Constant("sa60at_posterior_radius_10_to_15p5D", 37.7, "mm",
                            "Alcon cutting chart quoted in Olsen, US 9,750,602", True)
SA60AT_RP_BAND_3 = Constant("sa60at_posterior_radius_16_to_25D", 25.1, "mm",
                            "Alcon cutting chart quoted in Olsen, US 9,750,602", True,
                            notes="also the chart value for 31 to 40 D")
SA60AT_RP_BAND_4 = Constant("sa60at_posterior_radius_25p5_to_30D", 17.48, "mm",
                            "Alcon cutting chart quoted in Olsen, US 9,750,602", True)
SA60AT_BAND_START_2 = Constant("sa60at_band_2_first_power", 10.0, "D",
                               "Alcon cutting chart quoted in Olsen, US 9,750,602", True,
                               notes="powers below it use band 1")
SA60AT_BAND_START_3 = Constant("sa60at_band_3_first_power", 16.0, "D",
                               "Alcon cutting chart quoted in Olsen, US 9,750,602", True)
SA60AT_BAND_START_4 = Constant("sa60at_band_4_first_power", 25.5, "D",
                               "Alcon cutting chart quoted in Olsen, US 9,750,602", True)
SA60AT_BAND_START_5 = Constant("sa60at_band_5_first_power", 31.0, "D",
                               "Alcon cutting chart quoted in Olsen, US 9,750,602", True,
                               notes="31 to 40 D use the band 3 radius again; a power between two bands (not a "
                                     "catalogue power) takes the band below it")
SA60AT_N_LABEL = Constant("sa60at_index_label", 1.5542, "-",
                          "Alcon chart index quoted in Olsen, US 9,750,602, Table 2 (at 550 nm)", True)
SA60AT_DN_FOCUS = Constant(
    "sa60at_dn_label_to_focus", -0.00209, "-",
    "three-term Cauchy curve through the indices of an AcrySof lens (SN60WC) measured at 561, 690 and 840 nm "
    "(Nakajima 2016, Table 5, with the sign of the printed third coefficient reversed so that the curve returns the "
    "table's own index at 555 nm and Abbe number): 1.55571 at 546.07 nm, 1.55362 at 570 nm; Abbe number 37 (Zhao "
    "and Mainster 2007) gives -0.00215", True)

# Lenses without published design data keep the base optic (equi-biconvex, thickness law above) with the
# catalogue index of the material and a dispersion step from its Abbe number.
ACRYSOF_N_LABEL = Constant("acrysof_index_label", 1.5542, "-",
                           "Alcon AcrySof material: chart index quoted in Olsen, US 9,750,602 (at 550 nm)", True)
ACRYSOF_DN_FOCUS = Constant("acrysof_dn_label_to_focus", -0.0021, "-",
                            "AcrySof dispersion, Abbe number 37 (Zhao and Mainster 2007; Nakajima 2016)", True)
TECNIS_N_LABEL = Constant("tecnis_acrylic_index_label", 1.47, "-",
                          "Tecnis and Sensar hydrophobic acrylic, catalogue index (IOLCon; Zhao and Mainster 2007)", True)
TECNIS_DN_FOCUS = Constant("tecnis_acrylic_dn_label_to_focus", -0.0012, "-",
                           "Tecnis acrylic dispersion, Abbe number 55 (Zhao and Mainster 2007)", True,
                           notes="a measured Abbe number of 67 (Nakajima 2016) gives -0.0010")
ENVISTA_N_LABEL = Constant("envista_index_label", 1.54, "-", "enVista MX60, catalogue index (IOLCon)", True,
                           notes="the manufacturer's instructions for use give 1.53 at 35 C (effect under 0.01 D)")
ENVISTA_DN_FOCUS = Constant("envista_dn_label_to_focus", -0.0019, "-",
                            "enVista dispersion, Abbe number 40.5 to 42 (IOLCon)", True)
SILICONE_N_LABEL = Constant("silicone_three_piece_index_label", 1.413, "-",
                            "STAAR AQ110NV silicone three-piece, index used by Satou 2020 (Sci Rep 10:6501)", True)
SILICONE_DN_FOCUS = Constant("silicone_three_piece_dn_label_to_focus", -0.0014, "-",
                             "silicone dispersion, Abbe number 42 (Zhao and Mainster 2007, a different silicone lens)",
                             True, notes="the Abbe number of this lens was not found; taken from another silicone IOL")
GENERIC_DN_FOCUS = Constant("generic_acrylic_dn_label_to_focus", -0.0021, "-",
                            "dispersion step of a hydrophobic acrylic of index 1.55 (as AcrySof)", True,
                            notes="used with N_IOL_ACRYLIC for a lens of unknown material")

IOL_OPTIC_DIAMETER = Constant("iol_optic_diameter", 6.0, "mm",
                              "optic diameter of the Hoya Vivinex XC1/XY1 and the Alcon AcrySof SA60AT (IOLCon)", True,
                              notes="not used by the engine; it serves a sensitivity analysis that places the optic by its edge mid-plane")

# Term 6. A thicker cornea of the same anterior shape has a shorter posterior radius: 1 mm per mm of thickness for
# a uniform shell added behind. In measured corneas the slope at fixed anterior radius is -0.7 to -0.85 for
# thicknesses of 500 to 620 um and reaches -1.0 only in a window that also trims on the ratio; over all 11,088
# corneas that give the ratio it is +0.43, because corneas thinner than 500 um have a lower ratio. So the rule is a
# linearised model for corneas of ordinary thickness, not a geometric identity. The ratio above holds at the mean
# thickness of the corneas it was measured on.
CCT_RATIO_REFERENCE = Constant(
    "cct_of_ratio_population", 544.0, "um",
    "mean central corneal thickness (544.3 um) of the 11,277 corneas of figshare 19636881 that give "
    "POST_ANT_CORNEAL_RATIO", True, sd=44.5,
    notes="posterior radius = ratio x anterior radius - (CCT - this value) when cct_posterior is set; an option, "
          "not part of the amended model")

# Term 7. The optic-centre regression refitted for the real Vivinex optic: the same 87 eyes and the same OLS as
# ELP_CENTRE_*, with the measured anterior-surface depth (CASIA2 aqueous depth plus IOLMaster corneal thickness)
# plus half the manufacturer's Vivinex centre thickness as target. The eyes received toric Vivinex lenses; the
# thickness is the manufacturer's value for the non-toric model at three powers. No refraction enters the fit.
# Residual SD 0.1453 mm.
ELP_CENTRE_A2_INTERCEPT = Constant("elp_centre_a2_intercept", 0.25612, "mm",
                                   "OLS intercept, optic-centre regression with the manufacturer's Vivinex "
                                   "thickness (Casia2 figshare 22736687, n=87)", True, sd=0.41624,
                                   notes="degenerate with δ_IOL")
ELP_CENTRE_A2_ACD_COEFF = Constant("elp_centre_a2_acd_coeff", 0.65586, "-",
                                   "optic-centre regression (manufacturer's Vivinex thickness) slope on ACD (Casia2, n=87)",
                                   True, sd=0.06049)
ELP_CENTRE_A2_LT_COEFF = Constant("elp_centre_a2_lt_coeff", 0.32538, "-",
                                  "optic-centre regression (manufacturer's Vivinex thickness) slope on LT (Casia2, n=87)",
                                  True, sd=0.04716)
ELP_CENTRE_A2_AL_COEFF = Constant("elp_centre_a2_al_coeff", 0.05088, "-",
                                  "optic-centre regression (manufacturer's Vivinex thickness) slope on AL (Casia2, n=87)",
                                  True, sd=0.01134)

# ── Geometry / misc ──────────────────────────────────────────────────────────
VERTEX_DISTANCE = Constant("vertex_distance", 0.012, "m", "clinical standard spectacle vertex", True)

# ── FORBIDDEN-as-physics (outcome-fitted): kept only to document the boundary ─
A_CONSTANT_SN60WF = Constant("A_constant_SN60WF", 118.7, "-", "ULIB/manufacturer (regressed on outcomes)",
                             False, outcome_fitted=True,
                             notes="OUTCOME-FITTED. Do NOT use as physics; derive principal-plane offset "
                                   "from IOL geometry instead")


# Registry of everything intended to feed the physics engine.
PHYSICS_CONSTANTS = [
    N_AIR, N_CORNEA, N_AQUEOUS, N_VITREOUS, N_IOL_ACRYLIC, N_LENS,
    POST_ANT_CORNEAL_RATIO, Q_CORNEA_ANT, LCA_DIOPTERS,
    LENS_ANT_RADIUS, LENS_POST_RADIUS, LENS_EQ_DIAMETER, LENS_EQ_PLANE,
    LENS_EQUATORIAL_FRACTION, CAPSULAR_BAG_CONTRACTION, ELP_AXIAL_COEFF, ELP_ACD_COEFF, ELP_LT_COEFF,
    RETINAL_THICKNESS_OFFSET, VERTEX_DISTANCE, IOL_THICKNESS_INTERCEPT, IOL_THICKNESS_SLOPE,
    ELP_FRONT_INTERCEPT, ELP_CENTRE_INTERCEPT, ELP_CENTRE_ACD_COEFF, ELP_CENTRE_LT_COEFF, ELP_CENTRE_AL_COEFF,
    ELP_AL_REF, RPE_IMAGE_GAP, REFRACTION_LANE,
    # amended model A2
    AXIAL_OVERREAD, INNER_SEGMENT_IMAGE_GAP, IOL_LABEL_WAVELENGTH, REFRACTION_FOCUS_WAVELENGTH,
    DN_CORNEA_FOCUS, DN_AQUEOUS_FOCUS,
    VIVINEX_POWER_1, VIVINEX_POWER_2, VIVINEX_POWER_3, VIVINEX_RA_1, VIVINEX_RA_2, VIVINEX_RA_3,
    VIVINEX_RP_1, VIVINEX_RP_2, VIVINEX_RP_3, VIVINEX_T_1, VIVINEX_T_2, VIVINEX_T_3,
    VIVINEX_N_LABEL, VIVINEX_DN_FOCUS,
    SA60AT_RP_BAND_1, SA60AT_RP_BAND_2, SA60AT_RP_BAND_3, SA60AT_RP_BAND_4,
    SA60AT_BAND_START_2, SA60AT_BAND_START_3, SA60AT_BAND_START_4, SA60AT_BAND_START_5,
    SA60AT_N_LABEL, SA60AT_DN_FOCUS,
    ACRYSOF_N_LABEL, ACRYSOF_DN_FOCUS, TECNIS_N_LABEL, TECNIS_DN_FOCUS, ENVISTA_N_LABEL, ENVISTA_DN_FOCUS,
    SILICONE_N_LABEL, SILICONE_DN_FOCUS, GENERIC_DN_FOCUS, IOL_OPTIC_DIAMETER,
    CCT_RATIO_REFERENCE,
    ELP_CENTRE_A2_INTERCEPT, ELP_CENTRE_A2_ACD_COEFF, ELP_CENTRE_A2_LT_COEFF, ELP_CENTRE_A2_AL_COEFF,
]

# Device/biometer conventions: NOT first-principles physics; the engine must never pull these as physics.
# The engine inverts N_KERATOMETRIC (corneal radius) and the Haigis pair (image plane D); none is outcome-fitted.
DEVICE_CONVENTIONS = [N_GROUP_IOLMASTER, N_KERATOMETRIC, HAIGIS_AL_SLOPE, HAIGIS_AL_INTERCEPT]

# Constants that exist only to mark the forbidden boundary (never fed to the engine as physics).
OUTCOME_FITTED_REFERENCE = [A_CONSTANT_SN60WF]

# Names that must NEVER appear in PHYSICS_CONSTANTS (known outcome-fitted / device-convention values).
# A structural backstop so a mislabeled per-constant flag can't silently re-enter the physics set.
_FORBIDDEN_IN_PHYSICS = {"n_group_iolmaster", "n_keratometric", "haigis_al_slope", "haigis_al_intercept",
                         "A_constant_SN60WF"}


def assert_no_outcome_fitting(constants=PHYSICS_CONSTANTS) -> None:
    """CI guard: refuse any outcome-fitted constant in the physics set.

    On any list: (1) no constant self-declares outcome_fitted or not independently measured; (2) no known
    device-convention or outcome-fitted NAME is in the set, whatever its flag. On PHYSICS_CONSTANTS, also:
    (3) no device convention is outcome-fitted; (4) the registry is complete and constants.py holds no bare
    numeric globals; (5) the lens-position coefficients equal the registered constants; (6) the engine modules
    reference no outcome-fitted constant, registry list of non-physics values or guard table, use device
    conventions only where documented, and use no dynamic attribute access or monkeypatching; (7) the engine
    modules contain no unregistered numeric literal. Checks (6) and (7) are static scans: they catch the
    ordinary ways a fitted number enters the code, not every possible way (for example a value equal to an
    allowed numerical-method literal, or arithmetic on registered values, passes them). The flags themselves
    are declarations and are only as good as their sources."""
    bad = [c.name for c in constants if c.outcome_fitted or not c.independently_measured]
    if bad:
        raise AssertionError(
            f"Outcome-fitted / non-independent constants in the physics set (forbidden): {bad}")
    sneaked = [c.name for c in constants if c.name in _FORBIDDEN_IN_PHYSICS]
    if sneaked:
        raise AssertionError(
            f"Known device-convention/outcome-fitted names must not be in the physics set: {sneaked}")
    if constants is PHYSICS_CONSTANTS:
        dev = [c.name for c in DEVICE_CONVENTIONS if c.outcome_fitted]
        if dev:
            raise AssertionError(f"Device conventions the engine inverts must not be outcome-fitted: {dev}")
        assert_registry_complete()
        assert_regression_coeffs_registered()
        assert_engine_names_allowed()
        assert_no_unregistered_literals()


ENGINE_MODULES = ("eye_model", "elp", "formula", "paraxial", "finite", "analytic", "iol")


def assert_registry_complete() -> None:
    """Every Constant defined in this module is in exactly one registry list, and no bare number is defined at
    module level (every value the engine imports from here must be a registered Constant)."""
    lists = PHYSICS_CONSTANTS + DEVICE_CONVENTIONS + OUTCOME_FITTED_REFERENCE
    ids = [id(c) for c in lists]
    if len(ids) != len(set(ids)):
        raise AssertionError("a Constant is listed in more than one registry list")
    missing = [n for n, v in globals().items() if isinstance(v, Constant) and id(v) not in set(ids)]
    if missing:
        raise AssertionError(f"Constants defined but not registered: {missing}")
    bare = [n for n, v in globals().items() if n not in _GUARD_TABLES and not n.startswith("__") and _holds_number(v)]
    if bare:
        raise AssertionError(f"Numbers held outside Constant objects in constants.py (register them): {bare}")


def _holds_number(v, depth=0):
    """True for a number, or a container (any depth up to 4) holding one; Constant objects are not inspected."""
    if isinstance(v, bool) or isinstance(v, Constant):
        return False
    if isinstance(v, (int, float, complex)) or hasattr(v, "__array__"):
        return True
    if depth > 4 or isinstance(v, (str, bytes)):
        return False
    if isinstance(v, dict):
        return any(_holds_number(x, depth + 1) for x in list(v.keys()) + list(v.values()))
    if isinstance(v, (list, tuple, set, frozenset)):
        return any(_holds_number(x, depth + 1) for x in v)
    return False


def assert_regression_coeffs_registered() -> None:
    """The lens-position slopes the engine uses are exactly the registered Constants."""
    from . import elp
    want = {"measured_alp": (ELP_FRONT_INTERCEPT, ELP_ACD_COEFF, ELP_LT_COEFF, ELP_AXIAL_COEFF),
            "measured_centre": (ELP_CENTRE_INTERCEPT, ELP_CENTRE_ACD_COEFF, ELP_CENTRE_LT_COEFF, ELP_CENTRE_AL_COEFF),
            "measured_centre_a2": (ELP_CENTRE_A2_INTERCEPT, ELP_CENTRE_A2_ACD_COEFF, ELP_CENTRE_A2_LT_COEFF,
                                   ELP_CENTRE_A2_AL_COEFF)}
    if set(want) != set(elp.COEFFS):
        raise AssertionError(f"regression modes {sorted(elp.COEFFS)} differ from the registered ones {sorted(want)}")
    for mode, (b0, ba, bl, bal) in want.items():
        c = elp.COEFFS[mode]
        got = (c["b0"], c["b_ACD"], c["b_LT"], c["b_AL"])
        if got != (float(b0), float(ba), float(bl), float(bal)):
            raise AssertionError(f"{mode} coefficients {got} differ from the registered Constants")
    # Behaviour, not only the tables: a default SinjabRT carries no custom coefficients and places the lens at the
    # registered regression (the path every prediction takes).
    from . import formula
    for mode, (b0, ba, bl, bal) in want.items():
        f = formula.SinjabRT(elp_mode=mode)
        if f.coeffs is not None or f.delta_iol != 0.0:
            raise AssertionError(f"default SinjabRT({mode}) carries coefficients or a δ: {f.coeffs!r}, {f.delta_iol!r}")
        for acd, lt, al in ((3.0, 4.5, 23.5), (2.5, 5.0, 21.0), (3.8, 4.0, 27.0)):
            want_elp = float(b0) + float(ba) * acd + float(bl) * lt + float(bal) * al
            if abs(float(f.elp(acd, lt, al)) - want_elp) > 1e-12:
                raise AssertionError(f"default SinjabRT({mode}).elp differs from the registered regression")


# Where each device convention may be used: N_KERATOMETRIC and the Haigis pair are inverted in eye_model only.
_DEVICE_CONVENTION_USES = {"N_KERATOMETRIC": {"eye_model"}, "HAIGIS_AL_SLOPE": {"eye_model"},
                           "HAIGIS_AL_INTERCEPT": {"eye_model"}, "N_GROUP_IOLMASTER": set()}


def _parse(module):
    """(source, AST, lines of top-level `if __name__ == "__main__":` blocks without an else) for an engine module.
    Only those blocks are excluded from the scans; code after them is scanned."""
    import ast, os
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, module + ".py"), encoding="utf-8").read()
    tree = ast.parse(src)
    skip = set()
    for node in tree.body:
        t = node.test if isinstance(node, ast.If) else None
        if (t is not None and not node.orelse and isinstance(t, ast.Compare) and isinstance(t.left, ast.Name)
                and t.left.id == "__name__" and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)
                and len(t.comparators) == 1 and isinstance(t.comparators[0], ast.Constant)
                and t.comparators[0].value == "__main__"):
            skip.update(range(node.lineno, node.end_lineno + 1))
    return src, tree, skip


# The guard's own tables and the non-physics registry lists: no engine module may refer to them.
_GUARD_TABLES = {"_ALLOWED_LITERALS", "_ALLOWED_LITERALS_BY_MODULE", "_DEVICE_CONVENTION_USES", "_FORBIDDEN_IN_PHYSICS"}
_FORBIDDEN_ENGINE_NAMES = _GUARD_TABLES | {"OUTCOME_FITTED_REFERENCE", "DEVICE_CONVENTIONS"}
# Dynamic access would let a name or a patch escape the static scan, so the engine modules may not use it.
_DYNAMIC = {"getattr", "setattr", "delattr", "vars", "globals", "locals", "eval", "exec", "compile", "__import__",
            "__dict__", "importlib", "__builtins__", "__setattr__", "__delattr__", "__getattribute__",
            "__getattr__", "__class__"}


def assert_engine_names_allowed(modules=ENGINE_MODULES) -> None:
    """Static scan of the engine modules (outside their main blocks): no reference to an outcome-fitted constant,
    to the outcome-fitted or device-convention lists or the guard's tables; device conventions only where
    documented; no dynamic attribute access; no assignment to an attribute (monkeypatching)."""
    import ast
    g = globals()
    fitted = {n for n, v in g.items() if any(v is c for c in OUTCOME_FITTED_REFERENCE)}
    bad = []
    for m in modules:
        _, tree, skip = _parse(m)
        names = set()
        for top in tree.body:
            if getattr(top, "lineno", 0) in skip:
                continue
            for node in ast.walk(top):
                if isinstance(node, ast.Name):
                    names.add(node.id)
                elif isinstance(node, ast.Attribute):
                    names.add(node.attr)
                elif isinstance(node, ast.alias):
                    names.update({node.name, node.name.split(".")[0]})
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names.add(node.module.split(".")[0])
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in g:
                    names.add(node.value)
                targets = (node.targets if isinstance(node, ast.Assign) else
                           [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else [])
                for t in targets:
                    if any(isinstance(x, ast.Attribute) for x in ast.walk(t)):
                        bad.append(f"{m}:{node.lineno} assignment to an attribute")
        bad += [f"{m}: {n} (outcome-fitted)" for n in sorted(names & fitted)]
        bad += [f"{m}: {n} (registry list or guard table)" for n in sorted(names & _FORBIDDEN_ENGINE_NAMES)]
        bad += [f"{m}: {n} (dynamic access)" for n in sorted(names & _DYNAMIC)]
        bad += [f"{m}: {n} (device convention not allowed here)" for n, ok in _DEVICE_CONVENTION_USES.items()
                if n in names and m not in ok]
    if bad:
        raise AssertionError(f"Forbidden names or constructs in engine modules: {bad}")


# Numerical-method literals (tolerances, brackets, iteration counts, unit factors) allowed in the engine modules.
# Anything else must come from this registry. Scientific notation is allowed for tolerances (|v| <= 1e-4) only.
_ALLOWED_LITERALS = {0, 1, 2, 0.0, 0.5, 1.0, 2.0, 1000.0}
_ALLOWED_LITERALS_BY_MODULE = {
    "eye_model": {3, 16, 100, 8.0},              # SA fixed-point iterations, rays per meridian, CCT unit check, ELP bracket
    "elp": {100, 0.1, 0.2, 0.999},               # equatorial_depth root-finding window and iteration cap
    "formula": {3.0, 0.01},                      # δ search window and uniqueness-scan step (mm)
    "paraxial": {200, 300, 8.0, 30.0, 40.0, 90.0},   # iteration caps; ELP, refraction and power brackets
    "finite": {3, 4, 24, 100, 0.03, 3.0, 5.0, 10.0, 60.0},  # quadratic, ray counts, pupil, start plane, bracket
    "analytic": set(),
    "iol": {4},                                  # the 4 of the quadratic P = S - k·S² (Vivinex surface-power split)
}


def assert_no_unregistered_literals(modules=ENGINE_MODULES) -> None:
    """Scan the engine modules for numeric literals that are not registered. Allowed: the numerical-method values
    above and floating-point tolerances written in scientific notation up to 1e-4. Only top-level
    `if __name__ == "__main__":` blocks are skipped."""
    import ast, io, tokenize
    bad = []
    for m in modules:
        src, _, skip = _parse(m)
        allowed = _ALLOWED_LITERALS | _ALLOWED_LITERALS_BY_MODULE.get(m, set())
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type != tokenize.NUMBER or tok.start[0] in skip:
                continue
            v = ast.literal_eval(tok.string)
            if isinstance(v, float) and "e" in tok.string.lower() and abs(v) <= 1e-4:
                continue
            if isinstance(v, complex) or v not in allowed:
                bad.append(f"{m}.py:{tok.start[0]} {tok.string}")
    if bad:
        raise AssertionError(f"Unregistered numeric literals in engine modules: {bad}")


def provisional_constants(constants=PHYSICS_CONSTANTS):
    """List constants whose value still needs source verification."""
    return [c.name for c in constants if c.provisional]


if __name__ == "__main__":
    assert_no_outcome_fitting()
    print(f"physics constants: {len(PHYSICS_CONSTANTS)}  | no outcome-fitting: OK")
    prov = provisional_constants()
    print(f"provisional (to verify): {prov}")
