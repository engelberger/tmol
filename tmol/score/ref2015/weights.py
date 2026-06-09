"""REF2015 weight set and the lk_ball_wtd sub-weight contract.

The numeric weights in this file are the published REF2015 score-function
weights (Park et al., J. Chem. Theory Comput. 2017, 13, 6201; the canonical
``ref2015`` weight set). They are facts about the energy function, recorded here
as data, not transcribed source code.

Scope: only the pairwise contact terms that the hbond and lk_ball packaging in
this package needs. The full REF2015 set also weights one-body and bonded terms
(``fa_dun``, ``rama_prepro``, ``p_aa_pp``, ``omega``, ``fa_intra_*``, ``ref``,
``yhh_planarity``, ``cart_bonded``/``pro_close``); those are out of scope for
the contact decomposition and are intentionally omitted.
"""

# Top-level REF2015 weights for the in-scope two-body contact terms.
# fa_atr/fa_rep/fa_sol/fa_elec share the same functional form as beta_nov2016
# and already track REF2015 closely once the etable is matched; the structural
# work in this package is in hbond (four-way split) and lk_ball (single wtd
# column), which is why those are the terms named below.
#
# The four hbond component weights are 1.0 in the canonical ref2015 weight set.
# This checkout of the Rosetta source does not include the redistributable
# weights file (database/scoring/weights/ref2015.wts is outside the sparse
# checkout), so these specific 1.0 values are the published canonical numbers
# and should be confirmed against a real ref2015.wts on a licensed host before a
# REF2015-equivalence claim is made. A non-unit coefficient on any single hbond
# component would be the only thing that could break the property that the four
# components sum back to the aggregate hbond energy.
REF2015_WEIGHTS = {
    "fa_atr": 1.0,
    "fa_rep": 0.55,
    "fa_sol": 1.0,
    "fa_elec": 1.0,
    "lk_ball_wtd": 1.0,
    "hbond_sr_bb": 1.0,
    "hbond_lr_bb": 1.0,
    "hbond_bb_sc": 1.0,
    "hbond_sc": 1.0,
}

# The four REF2015 hydrogen-bond score components, in a fixed order. A donor /
# acceptor pair contributes its (geometry-only) energy to exactly one of these,
# selected by the backbone/sidechain class of the two polar atoms and, for the
# backbone-backbone case, the sequence separation.
HBOND_COMPONENTS = ("hbond_sr_bb", "hbond_lr_bb", "hbond_bb_sc", "hbond_sc")

# Default scalar sub-weights for the lk_ball_wtd packaging utility, in
# (iso, ball, bridge, bridge_uncpl) order. These select the isotropic and
# anisotropic ("ball") desolvation contributions and drop the two bridge
# contributions, which matches the SHAPE of the REF2015 lk_ball_wtd column:
# REF2015 builds lk_ball_wtd from the isotropic and anisotropic desolvations
# only and never folds in the bridge contributions.
#
# IMPORTANT (parameter-sourcing boundary; read before using for REF2015).
# These scalars are NOT the REF2015 lk_ball_wtd weights. In REF2015 the
# isotropic and anisotropic contributions are combined inside the energy method
# with PER-ATOM-TYPE weights (the Rosetta atom-type-set extra parameters
# LK_BALL_ISO_ATOM_WEIGHT and LK_BALL_ATOM_WEIGHT, with the default tag
# "_RATIO23.0_DEFAULT"), and that per-atom weighting is applied to each atom
# pair BEFORE the contributions are summed over a residue pair. Those per-atom
# weights live in the non-commercial Rosetta database and are deliberately not
# vendored here. A block-pair-level scalar combination therefore cannot
# reproduce the REF2015 lk_ball_wtd exactly; it is a uniform-weight
# approximation. Producing a REF2015-exact lk_ball_wtd requires applying the
# per-atom-type weights at the atom-pair level inside the lk_ball kernel and
# evaluating the desolvation on the REF2015 etable; both are maintainer-sourced.
# See docs/REF2015_HBOND_LKBALL.md for the full sourcing note.
REF2015_LK_BALL_WTD_SUBWEIGHTS = (1.0, 1.0, 0.0, 0.0)
