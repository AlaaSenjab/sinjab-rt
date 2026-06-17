"""
Provenance-tracked physical constants for the ray-traced eye model.

THE RULE
--------
Every constant carries a source and an `independently_measured` flag. A constant is
*legitimate* only if it is fixed by data INDEPENDENT of refractive outcomes
(optics, cadaver/imaging anatomy, population biometry). A constant tuned to minimize
IOL/refraction prediction error is FORBIDDEN, mark it `independently_measured=False`
and `outcome_fitted=True`, and `assert_no_outcome_fitting()` will refuse to let the
engine import it as physics.

Values flagged provisional require source verification.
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
                         notes="material index varies by IOL; override per model from 25_iol_geometry.md")

# Keratometric index, the FICTION used by keratometers to fold both corneal surfaces
# into one. NOT a physics index; we keep it only to convert legacy K readings.
N_KERATOMETRIC = Constant("n_keratometric", 1.3375, "-", "keratometer calibration convention",
                          True, notes="conversion convention only; do not use as a medium index")

# ── Corneal geometry priors (priors registry 00_PRIORS_REGISTRY.md) ──────────
# Posterior/anterior corneal radius ratio, independent imaging (Ho 2008 n=2429; Cheng 2021 n=7893).
POST_ANT_CORNEAL_RATIO = Constant(
    "post_ant_corneal_ratio", 0.843, "-",
    "Langenbucher cwchord figshare 19636881 (n=11,277, direct Scheimpflug/OCT); cf Ho 2008 / Cheng 2021", True,
    sd=0.0255, sensitivity_range=(0.799, 0.875),
    notes="Measured on 11,277 eyes via direct Scheimpflug/OCT, with Rp/Ra mean 0.843 "
          "and minimal Ra dependence. Valid for virgin corneas; post-LASIK requires measured "
          "posterior radius due to Rp/Ra decoupling.")
LCA_DIOPTERS = Constant(
    "longitudinal_chromatic_aberration", 0.72, "D", "Atchison 2003 (JOSA A; wavefront, n=36)", True,
    sensitivity_range=(0.70, 0.75),
    notes="780nm->550nm focus shift. PHYSICAL (independent). Distinct from the clinical 0.7D "
          "outcome-fitted 'chromatic adjustment' which is FORBIDDEN as physics.")
Q_CORNEA_ANT = Constant(
    "Q_cornea_anterior", -0.26, "-", "Dubbelman 2006 / Navarro 1985", True, sd=0.21,
    sensitivity_range=(-0.47, 0.05), notes="anterior corneal asphericity (prolate)")

# ── Crystalline-lens geometry priors (population; for capsular-bag ELP) ───────
LENS_ANT_RADIUS = Constant("lens_anterior_radius", 10.0, "mm", "Dubbelman 2003 / Rosales 2006 (Scheimpflug)",
                           True, sd=1.0, notes="age-dependent +0.01mm/yr; ~9.9mm at cataract age")
LENS_POST_RADIUS = Constant("lens_posterior_radius", 5.35, "mm", "Rosen & Augusteyn 2006 (cadaver)", True,
                            sd=0.14, notes="age-stable")
LENS_EQ_DIAMETER = Constant("lens_equatorial_diameter", 9.3, "mm", "Rydberg MRI / Rosen 2006 cadaver", True,
                            sd=0.3,
                            notes="NOT predictable from WTW/AL/ACD (r<0.2), a population constant.")
# The measurable bag-mechanics ELP signal: lens equatorial plane (SS-OCT) predicts post-op ACD.
LENS_EQ_PLANE = Constant("lens_equatorial_plane", 4.89, "mm", "Linares 2018 (SS-OCT, n=104)", True,
                         sensitivity_range=(4.81, 4.97),
                         notes="Correlates with post-op ACD (r=0.57-0.63, R2=0.67-0.82). The direct "
                               "physics-based ELP predictor, though requires SS-OCT lens imaging.")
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
          "IOL follows the equatorial plane with slope <1 (0.549). CANNOT be derived from pure geometry, "
          "even with perfect lens imaging this factor must be MEASURED. This is why no first-principles "
          "(pure-geometry) ELP exists. Independent of refraction (measured IOL position).")
ELP_AXIAL_COEFF = Constant(
    "elp_axial_coeff", 0.065, "-", "directly-measured post-op lens position vs AL (n=87)", True,
    sd=0.04, notes="Longer eyes seat the IOL deeper (measured anatomy, not refraction).")

# ── Retinal / axial-length corrections ───────────────────────────────────────
# Offset between measured optical AL (to RPE) and the photoreceptor image plane (OCT layer analysis).
# CAUTION: Wang-Koch / Cooke CMAL AL "adjustments" are OUTCOME-FITTED, excluded.
RETINAL_THICKNESS_OFFSET = Constant(
    "retinal_thickness_offset", 0.14, "mm", "OCT layer analysis 2023 (PMC10070240); Jaffe 2005", True,
    sd=0.011, sensitivity_range=(0.13, 0.16),
    notes="RPE->photoreceptor image plane; AL-dependent (thinner in long myopic eyes, beta=-0.14). "
          "Physical only; NOT the Wang-Koch outcome-fitted AL adjustment.")

# IOLMaster optical-path group index (laser ~780 nm) used to report 'optical' AL.
# NOT a first-principles physical constant, but a device calibration convention: Zeiss/Haigis
# selected 1.3549 to align optical-path AL with immersion-ultrasound AL across a population,
# carrying outcome-regression components. Kept separate from PHYSICS_CONSTANTS.
N_GROUP_IOLMASTER = Constant("n_group_iolmaster", 1.3549, "-", "Haigis / Zeiss IOLMaster convention",
                             independently_measured=False, outcome_fitted=True,
                             notes="group index at 780nm; biometer calibration convention, NOT physics")

# ── Geometry / misc ──────────────────────────────────────────────────────────
VERTEX_DISTANCE = Constant("vertex_distance", 0.012, "m", "clinical standard spectacle vertex", True)

# ── FORBIDDEN-as-physics (outcome-fitted), kept only to document the boundary ─
A_CONSTANT_SN60WF = Constant("A_constant_SN60WF", 118.7, "-", "ULIB/manufacturer (regressed on outcomes)",
                             False, outcome_fitted=True,
                             notes="OUTCOME-FITTED. Do NOT use as physics; principal-plane offset should be "
                                   "derived from IOL geometry specifications instead")


# Registry of everything intended to feed the physics engine.
PHYSICS_CONSTANTS = [
    N_AIR, N_CORNEA, N_AQUEOUS, N_VITREOUS, N_IOL_ACRYLIC, N_KERATOMETRIC, N_LENS,
    POST_ANT_CORNEAL_RATIO, Q_CORNEA_ANT, LCA_DIOPTERS,
    LENS_ANT_RADIUS, LENS_POST_RADIUS, LENS_EQ_DIAMETER, LENS_EQ_PLANE,
    LENS_EQUATORIAL_FRACTION, CAPSULAR_BAG_CONTRACTION, ELP_AXIAL_COEFF,
    RETINAL_THICKNESS_OFFSET, VERTEX_DISTANCE,
]

# Device/biometer conventions, NOT first-principles physics; the engine must never pull these as physics.
DEVICE_CONVENTIONS = [N_GROUP_IOLMASTER]

# Constants that exist only to mark the forbidden boundary (never fed to the engine as physics).
OUTCOME_FITTED_REFERENCE = [A_CONSTANT_SN60WF]

# Names that must NEVER appear in PHYSICS_CONSTANTS (known outcome-fitted / device-convention values).
# A structural backstop so a mislabeled per-constant flag can't silently re-enter the physics set.
_FORBIDDEN_IN_PHYSICS = {"n_group_iolmaster", "A_constant_SN60WF"}


def assert_no_outcome_fitting(constants=PHYSICS_CONSTANTS) -> None:
    """CI guard: refuse any outcome-fitted constant in the physics set.

    Two independent checks: (1) no constant self-declares outcome_fitted / non-independent;
    (2) no known device-convention or outcome-fitted NAME appears in the set, regardless of its flag."""
    bad = [c.name for c in constants if c.outcome_fitted or not c.independently_measured]
    if bad:
        raise AssertionError(
            f"Outcome-fitted / non-independent constants in the physics set (forbidden): {bad}")
    sneaked = [c.name for c in constants if c.name in _FORBIDDEN_IN_PHYSICS]
    if sneaked:
        raise AssertionError(
            f"Known device-convention/outcome-fitted names must not be in the physics set: {sneaked}")


def provisional_constants(constants=PHYSICS_CONSTANTS):
    """List constants whose value still needs source verification (registry/RAG)."""
    return [c.name for c in constants if c.provisional]


if __name__ == "__main__":
    assert_no_outcome_fitting()
    print(f"physics constants: {len(PHYSICS_CONSTANTS)}  | no outcome-fitting: OK")
    prov = provisional_constants()
    print(f"provisional (verify vs registry/RAG): {prov}")
