"""REF2015 energy-function packaging for the hbond and lk_ball terms.

This package is additive. It provides the REF2015 weight set, a per-residue-pair
hydrogen-bond decomposition into the four REF2015 score components
(``hbond_sr_bb``, ``hbond_lr_bb``, ``hbond_bb_sc``, ``hbond_sc``), and a
``lk_ball_wtd`` packaging of the four tmol lk_ball sub-terms. Nothing in this
package alters the default ``beta_nov2016`` score function or the existing term
implementations; it reuses them through their public scoring modules.

See ``docs/REF2015_HBOND_LKBALL.md`` for the design, the parameter-sourcing
boundary, and the measured agreement against a REF2015 oracle.
"""

from .weights import (
    REF2015_WEIGHTS,
    REF2015_LK_BALL_WTD_SUBWEIGHTS,
    HBOND_COMPONENTS,
)
from .hbond_decomposition import HBondComponentScores, Ref2015HBondDecomposition
from .lk_ball_wtd import lk_ball_wtd_from_subterms, LK_BALL_SUBTERM_ORDER

__all__ = [
    "REF2015_WEIGHTS",
    "REF2015_LK_BALL_WTD_SUBWEIGHTS",
    "HBOND_COMPONENTS",
    "HBondComponentScores",
    "Ref2015HBondDecomposition",
    "lk_ball_wtd_from_subterms",
    "LK_BALL_SUBTERM_ORDER",
]
