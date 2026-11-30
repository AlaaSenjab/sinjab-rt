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
    "elp_axial_coeff", 0.065, "-", "directly-measured post-op lens position vs AL (Casia2, n=87)", True,
    sd=0.0115, notes="FRONT-surface regression slope on AL (0.0648 rounded); sd = OLS standard error (was 0.04). "
                     "Longer eyes seat the IOL deeper (measured anatomy, not refraction).")
ELP_ACD_COEFF = Constant(
    "elp_acd_coeff", 0.66, "-", "directly-measured post-op lens position vs ACD (Casia2, n=87, R²=0.75)", True,
    sd=0.0614, notes="FRONT-surface regression slope on ACD (0.663 rounded); sd = OLS standard error. Not fitted to refraction.")
ELP_LT_COEFF = Constant(
    "elp_lt_coeff", 0.32, "-", "directly-measured post-op lens position vs LT (Casia2, n=87, R²=0.75)", True,
    sd=0.0478, notes="FRONT-surface regression slope on LT (0.319 rounded); sd = OLS standard error. Not fitted to refraction.")
ELP_FRONT_INTERCEPT = Constant(
    "elp_front_intercept", -0.3745, "mm", "OLS intercept of the front-surface regression (Casia2, n=87)", True,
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
# CAUTION: Wang-Koch / Cooke CMAL AL "adjustments" are OUTCOME-FITTED, excluded.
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

# IOLMaster optical-path scaling factor (laser about 780 nm) used to report the displayed AL.
# NOT a first-principles physical constant: Haigis chose 1.3549 so the optical AL agrees with immersion-ultrasound
# AL across a population (calibrated against ultrasound, not refraction). A DEVICE CONVENTION, kept out of
# PHYSICS_CONSTANTS; the engine does not use it directly (plane D uses the published conversion below).
N_GROUP_IOLMASTER = Constant("n_group_iolmaster", 1.3549, "-", "Haigis / Zeiss IOLMaster convention",
                             independently_measured=False, outcome_fitted=False,
                             notes="scaling factor of the prototype's optical path (Haigis DGII 2013: 'not a refractive "
                                   "index ... must not be changed'); biometer convention, NOT physics. Calibrated against "
                                   "immersion ultrasound, not refraction")

# ── Image plane D: invert the IOLMaster's ultrasound-compatible AL conversion (canonical) ─────────────
# The optical biometer measures the optical path length (OPL) to the retinal pigment epithelium and displays
# AL = (OPL/1.3549 - 1.3033)/0.9571 (Haigis 2000; Haigis, DGII Jahresband 2013: calibrated against simultaneous
# segment-wise immersion ultrasound; the IOLMaster 700 reproduces the IOLMaster 500, FDA K143275, Akman 2016).
# Plane D takes the geometric length to the RPE as OPL/1.3549 = 0.9571·AL + 1.3033 and puts the photoreceptor
# image plane RPE_IMAGE_GAP in front of it. The two numbers are the device's published conversion, calibrated
# against ultrasound, not against refraction; they are inverted, not fitted.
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
# Barzanouni 2022 (J Ophthalmic Vis Res; AS-OCT in vivo, 97 eyes, AcrySof SA60AT +11 to +35 D, R^2 = 0.985):
# P = 0.04 * t(um) - 7.56  ->  t(mm) = 0.189 + 0.025 * P.  [replaces an unsourced 0.30 + 0.025*P, 2026-11-29]
IOL_THICKNESS_INTERCEPT = Constant("iol_thickness_intercept", 0.189, "mm",
                                   "Barzanouni 2022 (AS-OCT, n=97, SA60AT): t = (P + 7.56)/0.04 um", True,
                                   notes="central thickness at 0 D; minus lenses use this value (their minimum).")
IOL_THICKNESS_SLOPE = Constant("iol_thickness_slope", 0.025, "mm/D",
                               "Barzanouni 2022 (AS-OCT, n=97, SA60AT): 25 um per dioptre", True)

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


ENGINE_MODULES = ("eye_model", "elp", "formula", "paraxial", "finite", "analytic")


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
            "measured_centre": (ELP_CENTRE_INTERCEPT, ELP_CENTRE_ACD_COEFF, ELP_CENTRE_LT_COEFF, ELP_CENTRE_AL_COEFF)}
    for mode, (b0, ba, bl, bal) in want.items():
        c = elp.COEFFS[mode]
        got = (c["b0"], c["b_ACD"], c["b_LT"], c["b_AL"])
        if got != (float(b0), float(ba), float(bl), float(bal)):
            raise AssertionError(f"{mode} coefficients {got} differ from the registered Constants")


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
            "__dict__", "importlib", "__builtins__"}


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
