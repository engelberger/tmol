"""Package the tmol lk_ball sub-terms toward a single lk_ball_wtd column.

tmol emits four lk_ball sub-terms (lk_ball_iso, lk_ball, lk_bridge,
lk_bridge_uncpl). REF2015 reports a single ``lk_ball_wtd`` value per residue
pair. REF2015 assembles that value inside its energy method as

    lk_ball_wtd = sum over atom pairs of
        w_iso(atom type) * lk_desolv_isotropic
      + w_aniso(atom type) * lk_desolv_anisotropic

where ``lk_desolv_anisotropic`` is the isotropic desolvation scaled by an
orientation factor (the "ball" version), the bridge contributions are not
included, and ``w_iso`` / ``w_aniso`` are per-atom-type weights drawn from the
Rosetta atom-type set. The two desolvation primitives correspond to tmol's
``lk_ball_iso`` and ``lk_ball`` sub-terms respectively.

Two facts make a REF2015-exact lk_ball_wtd a maintainer-sourced quantity rather
than something this module can compute on its own:

  1. The per-atom-type weights ``w_iso`` and ``w_aniso`` are non-redistributable
     Rosetta atom-type-set parameters and are not vendored here.

  2. The per-atom-type weighting is applied to each atom pair before the
     contributions are summed over a residue pair, so it cannot be applied
     exactly to tmol's already-summed per-residue-pair sub-term tensors.

This module therefore provides the weighted-combination SHAPE of lk_ball_wtd
(isotropic plus anisotropic, no bridge) as a utility. With uniform scalar
sub-weights it is a per-residue-pair approximation of the REF2015 packaging, not
an exact reproduction; see ``REF2015_LK_BALL_WTD_SUBWEIGHTS`` and
``docs/REF2015_HBOND_LKBALL.md`` for the parameter-sourcing boundary and the
maintainer-gated path to an exact value.
"""

from typing import Sequence

import torch

from .weights import REF2015_LK_BALL_WTD_SUBWEIGHTS

# The order tmol's lk_ball term emits its sub-terms in, both as the leading
# dimension of the block-pair output tensor and as the entries of the sub-weight
# tuple consumed here. This mirrors the enum in
# tmol/score/lk_ball/potentials/lk_ball.hh
# (w_lk_ball_iso, w_lk_ball, w_lk_bridge, w_lk_bridge_uncpl) and the order of
# tmol/score/terms/lk_ball_creator.py score_types().
LK_BALL_SUBTERM_ORDER = ("lk_ball_iso", "lk_ball", "lk_bridge", "lk_bridge_uncpl")


def lk_ball_wtd_from_subterms(
    subterms: torch.Tensor,
    weights: Sequence[float] = REF2015_LK_BALL_WTD_SUBWEIGHTS,
) -> torch.Tensor:
    """Combine the four lk_ball sub-terms into a single lk_ball_wtd-shaped tensor.

    The default weights select the isotropic and anisotropic desolvations and
    drop the two bridge contributions, matching the shape of the REF2015
    lk_ball_wtd column. With uniform scalar weights this is an approximation of
    the REF2015 packaging, which uses per-atom-type weights applied before the
    per-residue-pair sum; see the module docstring and
    ``REF2015_LK_BALL_WTD_SUBWEIGHTS``.

    Args:
        subterms: A tensor whose leading dimension has size 4 and indexes the
            sub-terms in ``LK_BALL_SUBTERM_ORDER``. This is exactly the layout
            of the tmol lk_ball block-pair (or whole-pose) score output, shape
            ``(4, ...)``.
        weights: Four scalar sub-weights in (iso, ball, bridge, bridge_uncpl)
            order. Defaults to the REF2015-shaped packaging (iso and ball only).

    Returns:
        A tensor with the leading sub-term dimension contracted away, i.e. shape
        ``subterms.shape[1:]``, holding the combined value per element.
    """
    if subterms.shape[0] != 4:
        raise ValueError(
            "lk_ball sub-term tensor must have a leading dimension of 4 "
            f"(iso, ball, bridge, bridge_uncpl); got shape {tuple(subterms.shape)}"
        )
    if len(weights) != 4:
        raise ValueError(
            "lk_ball_wtd needs four sub-weights in (iso, ball, bridge, "
            f"bridge_uncpl) order; got {len(weights)}"
        )

    w = torch.as_tensor(weights, dtype=subterms.dtype, device=subterms.device)
    # Contract the leading sub-term axis: sum_k w[k] * subterms[k].
    return torch.tensordot(w, subterms, dims=([0], [0]))
