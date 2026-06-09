import pytest
import torch

from tmol.io import pose_stack_from_pdb
from tmol.score.lk_ball.lk_ball_energy_term import LKBallEnergyTerm
from tmol.score.terms.lk_ball_creator import LKBallTermCreator
from tmol.score.ref2015 import (
    REF2015_LK_BALL_WTD_SUBWEIGHTS,
    lk_ball_wtd_from_subterms,
    LK_BALL_SUBTERM_ORDER,
)


def _lk_ball_subterms(pdb, default_database, torch_device):
    pose = pose_stack_from_pdb(pdb, torch_device)
    term = LKBallEnergyTerm(param_db=default_database, device=torch_device)
    for bt in pose.packed_block_types.active_block_types:
        term.setup_block_type(bt)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)
    module = term.render_block_pair_scoring_module(pose)
    return module(pose.coords.detach())


def test_subterm_order_matches_tmol_creator():
    """The packaging sub-term order matches the tmol lk_ball score-type order."""
    creator_names = [st.name for st in LKBallTermCreator.score_types()]
    assert tuple(creator_names) == LK_BALL_SUBTERM_ORDER


def test_default_subweights_select_iso_and_ball():
    """The REF2015-shaped default keeps iso and ball, drops both bridge terms."""
    assert REF2015_LK_BALL_WTD_SUBWEIGHTS == (1.0, 1.0, 0.0, 0.0)


def test_from_subterms_contracts_leading_axis():
    subterms = torch.arange(4 * 2 * 3, dtype=torch.float64).reshape(4, 2, 3)
    out = lk_ball_wtd_from_subterms(subterms, (1.0, 1.0, 0.0, 0.0))
    assert tuple(out.shape) == (2, 3)
    expected = subterms[0] + subterms[1]
    assert torch.allclose(out, expected)


def test_from_subterms_weighted_combination():
    subterms = torch.randn(4, 5, 5, dtype=torch.float64)
    weights = (0.3, -0.7, 0.0, 0.0)
    out = lk_ball_wtd_from_subterms(subterms, weights)
    expected = 0.3 * subterms[0] - 0.7 * subterms[1]
    assert torch.allclose(out, expected)


def test_from_subterms_all_ones_is_plain_sum():
    subterms = torch.randn(4, 6, 6, dtype=torch.float64)
    out = lk_ball_wtd_from_subterms(subterms, (1.0, 1.0, 1.0, 1.0))
    assert torch.allclose(out, subterms.sum(0))


def test_from_subterms_rejects_wrong_leading_dim():
    with pytest.raises(ValueError):
        lk_ball_wtd_from_subterms(torch.zeros(3, 2, 2))


def test_from_subterms_rejects_wrong_weight_count():
    with pytest.raises(ValueError):
        lk_ball_wtd_from_subterms(torch.zeros(4, 2, 2), (1.0, 1.0, 0.0))


def test_end_to_end_block_pair_packaging(ubq_pdb, default_database, torch_device):
    """The packaging runs on real tmol lk_ball block-pair output.

    The lk_ball term emits a four-channel block-pair tensor; the packaging
    contracts the leading channel axis to a single per-residue-pair value, and
    with all-ones weights it reproduces the plain channel sum exactly (a
    self-consistency check on the contraction).
    """
    subterms = _lk_ball_subterms(ubq_pdb, default_database, torch_device)
    assert subterms.shape[0] == 4

    wtd = lk_ball_wtd_from_subterms(subterms)
    assert tuple(wtd.shape) == tuple(subterms.shape[1:])

    all_ones = lk_ball_wtd_from_subterms(subterms, (1.0, 1.0, 1.0, 1.0))
    assert float((all_ones - subterms.sum(0)).abs().max()) == 0.0

    # The default packaging is iso + ball only; check it matches that explicit
    # combination on the real tensor.
    iso_plus_ball = subterms[0] + subterms[1]
    assert float((wtd - iso_plus_ball).abs().max()) == 0.0
