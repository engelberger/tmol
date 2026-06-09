import torch

from tmol.io import pose_stack_from_pdb
from tmol.pose.pose_stack_builder import PoseStackBuilder
from tmol.tests.data.pdb import data as pdb_data
from tmol.score.ref2015 import REF2015_WEIGHTS
from tmol.score.ref2015.hbond_decomposition import (
    Ref2015HBondDecomposition,
    HBondComponentScores,
    _SR_BB_MIN_SEP,
    _SR_BB_MAX_SEP,
)

from tmol.tests.score.ref2015.rosetta_reference_values import (
    REF2015_HBOND_COMPONENT_WEIGHTS,
    ROSETTA_SP2_SINGLE_BOND_ENERGY,
)


def _decompose(pdb, default_database, torch_device):
    pose = pose_stack_from_pdb(pdb, torch_device)
    dec = Ref2015HBondDecomposition(default_database, torch_device).setup(pose)
    components = dec.decompose(pose)
    aggregate = dec.aggregate(pose)
    return dec, pose, components, aggregate


def test_components_sum_to_aggregate_bitwise(ubq_pdb, default_database, torch_device):
    """The four REF2015 hbond components reconstruct the aggregate exactly.

    This is the central correctness gate. The decomposition removes bonds by
    pushing their distance polynomial above the kernel truncation threshold, so
    no spurious fade contribution leaks in and the components sum to the
    unmodified aggregate hbond energy bit for bit.
    """
    _, _, components, aggregate = _decompose(ubq_pdb, default_database, torch_device)

    comp = components[0]
    recomposed = comp.hbond_sr_bb + comp.hbond_lr_bb + comp.hbond_bb_sc + comp.hbond_sc
    agg = aggregate[0]

    max_abs = float((agg - recomposed).abs().max())
    assert max_abs == 0.0, f"per-pair reconstruction error {max_abs} (expected 0)"
    # The stored total mirrors the recomposition.
    assert float((comp.total - recomposed).abs().max()) == 0.0


def test_components_sum_to_aggregate_small(default_database, torch_device):
    """Same exact-reconstruction gate on a second, smaller fixed structure."""
    pdb = pdb_data["bysize_015_res_1lu6"]
    _, _, components, aggregate = _decompose(pdb, default_database, torch_device)
    comp = components[0]
    recomposed = comp.hbond_sr_bb + comp.hbond_lr_bb + comp.hbond_bb_sc + comp.hbond_sc
    assert float((aggregate[0] - recomposed).abs().max()) == 0.0


def test_sr_lr_partition_backbone_backbone(ubq_pdb, default_database, torch_device):
    """sr_bb and lr_bb partition the backbone-backbone energy and never overlap.

    A backbone-backbone bond is assigned to exactly one of sr_bb / lr_bb, so the
    two never have support at the same residue pair, and their sum is the full
    backbone-backbone block.
    """
    dec, pose, components, _ = _decompose(ubq_pdb, default_database, torch_device)
    comp = components[0]

    both_nonzero = (comp.hbond_sr_bb != 0) & (comp.hbond_lr_bb != 0)
    assert not bool(both_nonzero.any()), "a pair landed in both sr_bb and lr_bb"


def test_sr_window_matches_rosetta_rule(ubq_pdb, default_database, torch_device):
    """sr_bb support is confined to the 1..4 same-chain sequence window.

    Rosetta classifies a backbone-backbone bond as short range only when the two
    residues are one to four positions apart on the same chain; everything else
    (including cross-chain) is long range. The short-range component must be zero
    outside that window.
    """
    dec, pose, components, _ = _decompose(ubq_pdb, default_database, torch_device)
    comp = components[0]

    n_blocks = comp.hbond_sr_bb.shape[-1]
    chain_id = pose.chain_id[0, :n_blocks].to(torch.int64)
    idx = torch.arange(n_blocks, device=torch_device)
    sep = (idx[:, None] - idx[None, :]).abs()
    same_chain = chain_id[:, None] == chain_id[None, :]
    in_window = same_chain & (sep >= _SR_BB_MIN_SEP) & (sep <= _SR_BB_MAX_SEP)

    leaked = (comp.hbond_sr_bb != 0) & (~in_window)
    assert not bool(leaked.any()), "sr_bb has energy outside the 1..4 same-chain window"


def test_decompose_leaves_term_unchanged(ubq_pdb, default_database, torch_device):
    """Decomposition restores the term's parameter tables, so it is repeatable.

    The removal passes edit a copy of the polynomial table and restore the
    original in a finally block; a second decomposition and a follow-up
    aggregate must therefore be identical to the first.
    """
    dec, pose, components_a, aggregate_a = _decompose(
        ubq_pdb, default_database, torch_device
    )
    components_b = dec.decompose(pose)
    aggregate_b = dec.aggregate(pose)

    assert float((aggregate_a[0] - aggregate_b[0]).abs().max()) == 0.0
    for name in ("hbond_sr_bb", "hbond_lr_bb", "hbond_bb_sc", "hbond_sc"):
        a = getattr(components_a[0], name)
        b = getattr(components_b[0], name)
        assert float((a - b).abs().max()) == 0.0


def test_multi_pose_decomposition(default_database, torch_device):
    """Each pose in a stack decomposes to its own aggregate exactly."""
    pdb = pdb_data["bysize_015_res_1lu6"]
    p1 = pose_stack_from_pdb(pdb, torch_device)
    pn = PoseStackBuilder.from_poses([p1, p1, p1], device=torch_device)

    dec = Ref2015HBondDecomposition(default_database, torch_device).setup(pn)
    components = dec.decompose(pn)
    aggregate = dec.aggregate(pn)

    assert len(components) == 3
    for pose_ind, comp in enumerate(components):
        recomposed = (
            comp.hbond_sr_bb + comp.hbond_lr_bb + comp.hbond_bb_sc + comp.hbond_sc
        )
        assert float((aggregate[pose_ind] - recomposed).abs().max()) == 0.0


def test_setup_required_before_decompose(default_database, torch_device, ubq_pdb):
    pose = pose_stack_from_pdb(ubq_pdb, torch_device)
    dec = Ref2015HBondDecomposition(default_database, torch_device)
    try:
        dec.decompose(pose)
    except RuntimeError:
        pass
    else:
        raise AssertionError("decompose without setup should raise RuntimeError")


def test_reference_component_weights_are_unit(default_database, torch_device):
    """The REF2015 component weights are 1.0 and agree with the package table."""
    for name, value in REF2015_HBOND_COMPONENT_WEIGHTS.items():
        assert value == 1.0
        assert REF2015_WEIGHTS[name] == value


def test_ported_sp2_rows_intact():
    """Guard the ported Rosetta single-bond energy numbers against silent drift."""
    expected = {
        (1.7, 0.9, 0.2, 0.0): -0.726335,
        (1.7, 0.9, 0.6, 3.14159): -1.0067,
        (1.9, 0.9, 0.6, 0.0): -1.26181,
        (1.7, 0.9, -0.07, 0.04): -0.0451521,
    }
    got = {row[:4]: row[4] for row in ROSETTA_SP2_SINGLE_BOND_ENERGY}
    assert got == expected


def test_component_scores_as_dict(ubq_pdb, default_database, torch_device):
    _, _, components, _ = _decompose(ubq_pdb, default_database, torch_device)
    d = components[0].as_dict()
    assert set(d.keys()) == {"hbond_sr_bb", "hbond_lr_bb", "hbond_bb_sc", "hbond_sc"}
    assert isinstance(components[0], HBondComponentScores)
    for v in d.values():
        assert isinstance(v, torch.Tensor)
