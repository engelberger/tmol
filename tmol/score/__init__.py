from __future__ import annotations

import toolz.functoolz
import torch
from typing import Optional, TYPE_CHECKING
from tmol.database import ParameterDatabase

if TYPE_CHECKING:
    from .score_function import ScoreFunction


def _non_memoized_beta2016(
    device: torch.device, param_db: Optional[ParameterDatabase] = None
) -> ScoreFunction:
    """Build a beta_nov2016 score function without memoization."""
    from tmol.database import ParameterDatabase
    from .score_function import ScoreFunction
    from .score_types import ScoreType

    if param_db is None:
        param_db = ParameterDatabase.get_default()

    sfxn = ScoreFunction(param_db, device)
    sfxn.set_weight(ScoreType.fa_ljatr, 1.0)
    sfxn.set_weight(ScoreType.fa_ljrep, 0.55)
    sfxn.set_weight(ScoreType.fa_lk, 1.0)
    sfxn.set_weight(ScoreType.fa_elec, 1.0)
    sfxn.set_weight(ScoreType.hbond, 1.0)
    sfxn.set_weight(ScoreType.lk_ball_iso, -0.38)
    sfxn.set_weight(ScoreType.lk_ball, 0.92)
    sfxn.set_weight(ScoreType.lk_bridge, -0.33)
    sfxn.set_weight(ScoreType.lk_bridge_uncpl, -0.33)
    sfxn.set_weight(ScoreType.omega, 0.48)
    sfxn.set_weight(ScoreType.rama, 0.50)
    sfxn.set_weight(ScoreType.disulfide, 1.25)
    sfxn.set_weight(ScoreType.cart_lengths, 0.5)
    sfxn.set_weight(ScoreType.cart_angles, 0.5)
    sfxn.set_weight(ScoreType.cart_torsions, 0.5)
    sfxn.set_weight(ScoreType.cart_impropers, 0.5)
    sfxn.set_weight(ScoreType.cart_hxltorsions, 0.5)
    sfxn.set_weight(ScoreType.dunbrack_rot, 0.76)
    sfxn.set_weight(ScoreType.dunbrack_rotdev, 0.69)
    sfxn.set_weight(ScoreType.dunbrack_semirot, 0.78)
    sfxn.set_weight(ScoreType.ref, 1.0)

    return sfxn


@toolz.functoolz.memoize
def _memoized_beta2016(device: torch.device) -> ScoreFunction:
    """Build and cache a score function keyed by device."""
    return _non_memoized_beta2016(device, None)


def ref2015_component_weights() -> dict:
    """Return the REF2015 weight set for the in-scope two-body contact terms.

    This is the additive REF2015 selection point that sits alongside the
    beta_nov2016 builder above; it does not modify or replace the beta_nov2016
    default. The dictionary names the REF2015 top-level weights for the LJ,
    solvation, electrostatic, lk_ball_wtd, and the four hydrogen-bond component
    terms (hbond_sr_bb, hbond_lr_bb, hbond_bb_sc, hbond_sc).

    REF2015 differs from beta_nov2016 not by these top-level weights (the
    comparable ones match) but by the refit LJ / solvation etable and by the
    per-pair decomposition of the hbond and lk_ball terms. The hbond
    four-component split and the lk_ball_wtd packaging are provided by
    ``tmol.score.ref2015`` and operate on the existing tmol terms. A score
    function that reproduces REF2015 end to end additionally requires the
    REF2015 LJ / solvation etable and hydrogen-bond polynomial parameter tier,
    which is not shipped with tmol (the shipped parameter database is the
    beta_nov2016 tier); that parameter tier is maintainer-sourced. See
    ``docs/REF2015_HBOND_LKBALL.md`` and ``tmol.score.ref2015``.
    """
    from .ref2015 import REF2015_WEIGHTS

    return dict(REF2015_WEIGHTS)


def beta2016_score_function(
    device: torch.device, param_db: Optional[ParameterDatabase] = None
) -> ScoreFunction:
    """Return a ScoreFunction implementing the beta_nov2016 score function
    of Rosetta3.

    Args:
        device: Target torch device.
        param_db: Optional parameter database. If omitted, uses the process
            default parameter database and a memoized score function.

    Returns:
        Configured `ScoreFunction`.

    When `param_db` is provided, this creates a fresh score function
    (no memoization — caller owns database lifecycle).

    See:
    https://pubs.acs.org/doi/10.1021/acs.jctc.6b0081 and
    https://pubs.acs.org/doi/full/10.1021/acs.jctc.7b00125
    """
    if param_db is not None:
        return _non_memoized_beta2016(device, param_db)
    return _memoized_beta2016(device)
