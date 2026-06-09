"""Reference numbers ported from the Rosetta hbond and lk_ball unit tests.

These are numeric facts (input geometry and the energy / weight values the
Rosetta tests assert), recorded here as data so the REF2015 packaging in
``tmol.score.ref2015`` can be checked against the same ground truth the Rosetta
test suite uses. No Rosetta source code, comment text, or licensed parameter
file is reproduced; only the numbers and a plain description of each case, with
the originating Rosetta test file and line for traceability.

The single-bond hbond energy rows below are evaluated by Rosetta's
``hbond_compute_energy`` for an sp2 backbone-backbone evaluation (eval type 9)
as a function of the A-H distance and the three angle coordinates, with the sp2
chi penalty active. A live numeric cross-check of these against tmol requires a
single-bond hbond evaluation entry point with matching polynomials (the Rosetta
test uses its own sp2 parameter set, which is not the tmol database set), so the
direct value comparison is a maintainer-gated step; the rows are kept here as
the documented oracle and as a guard that they are not silently altered.
"""

# REF2015 weights on the four hydrogen-bond score components. From the Rosetta
# hbond energy test's scorefunction setup the relative weights used in-test are
# sr_bb 0.75, lr_bb 0.5, bb_sc 1.25, sc 1.125 (HBondEnergy.cxxtest.hh:102-105);
# the canonical published ref2015.wts sets all four to 1.0. The 1.0 values are
# what the decomposition assumes (a unit weight per component preserves the
# property that the components sum to the aggregate hbond energy).
REF2015_HBOND_COMPONENT_WEIGHTS = {
    "hbond_sr_bb": 1.0,
    "hbond_lr_bb": 1.0,
    "hbond_bb_sc": 1.0,
    "hbond_sc": 1.0,
}

# In-test (non-REF2015) component weights used by the Rosetta hbond energy unit
# test; kept for provenance only. Source HBondEnergy.cxxtest.hh:102-105.
ROSETTA_TEST_HBOND_COMPONENT_WEIGHTS = {
    "hbond_sr_bb": 0.75,
    "hbond_lr_bb": 0.5,
    "hbond_bb_sc": 1.25,
    "hbond_sc": 1.125,
}

# Single-bond sp2 backbone hbond energy rows, eval type 9 (PBA donor, PBA
# acceptor, sequence-separation "other"), sp2 chi penalty on. Each row is
# (AHdist, cosAHD_like_xD, cosBAH_like_xH, chi, energy). Derivatives from the
# Rosetta golden files are omitted; only the scalar energy is kept here.
# Source: HBonds.cxxtest.hh:143-172 (grid driver) and the golden file
# hbond_compute_energy_sp2.u rows 1, 10, 21; plus the three specific cases in
# HBonds.cxxtest.hh:175-215 / hbond_compute_energy_sp2_specific_cases.u.
ROSETTA_SP2_SINGLE_BOND_ENERGY = (
    # AHdist, xD, xH, chi, energy
    (1.7, 0.9, 0.2, 0.0, -0.726335),
    (1.7, 0.9, 0.6, 3.14159, -1.0067),
    (1.9, 0.9, 0.6, 0.0, -1.26181),
    (1.7, 0.9, -0.07, 0.04, -0.0451521),
)

# Self-consistency oracle for the lk_ball energy method (no magnitude): the
# residue-pair lk_ball energy equals the sum of its backbone-backbone,
# backbone-sidechain (both orders), and sidechain-sidechain parts, to 1e-6.
# Source LK_BallEnergy.cxxtest.hh:168. This is the same decomposition shape the
# hbond four-way split relies on, applied to lk_ball.
LK_BALL_RPE_DECOMPOSITION_TOL = 1.0e-6

# Combined whole-pose start score (fa_atr 0.5 + fa_rep 0.25 + fa_sol 0.125 +
# lk_ball 0.625) on the Rosetta trpcage ideal pose, numeric etable. This is not
# a pure lk_ball value and requires a Rosetta build to reproduce; kept as
# provenance for the maintainer's live oracle. Source
# LK_BallEnergy.cxxtest.hh:228,275,297,319.
LK_BALL_TRPCAGE_COMBINED_START_SCORE = -7.70049544775657
