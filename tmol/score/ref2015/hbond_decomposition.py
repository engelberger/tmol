"""REF2015 four-way decomposition of the hydrogen-bond energy.

tmol's hbond term reports a single aggregate energy per residue pair. REF2015
reports the same hydrogen bonds split across four score components:

    hbond_sr_bb   backbone donor and backbone acceptor, short sequence range
    hbond_lr_bb   backbone donor and backbone acceptor, long sequence range
    hbond_bb_sc   exactly one of donor / acceptor on the backbone
    hbond_sc      both donor and acceptor on the side chain

The per-bond energy itself does not depend on this classification; it is purely
geometric. The decomposition only chooses which component each bond's energy is
assigned to. That assignment depends on two things:

  1. The backbone / side-chain class of the donor and of the acceptor. In the
     Rosetta hydrogen-bond model the protein backbone amide donor and the
     protein backbone carbonyl acceptor are distinguished chemical types
     (hbdon_PBA and hbacc_PBA); every other donor / acceptor type is on a side
     chain. A bond is backbone-backbone only when both the donor and the
     acceptor are of the backbone type. tmol carries the same chemical-type
     distinction in its hbond database, so backbone-ness is read directly from
     the donor / acceptor type.

  2. For the backbone-backbone case, the sequence separation between the two
     residues. A backbone-backbone bond is short range when the two residues
     are one to four positions apart along the same chain and long range
     otherwise; a backbone-backbone bond between residues on different chains is
     long range.

This module computes the decomposition without modifying the hbond term or its
compiled kernel. It evaluates the existing block-pair scoring module four times,
once per (donor class, acceptor class) block, and on each pass it removes the
bonds that do not belong to that block so that only the wanted bonds contribute.

How a class of bonds is removed matters. The kernel computes each bond's energy
as a geometric polynomial sum multiplied by the per-pair donor and acceptor
weights, and then applies a per-bond truncate-and-fade: an energy above 0.1 is
set to zero, and an energy in (-0.1, 0.1] is replaced by a smooth quadratic.
A consequence of the fade is that a bond whose energy is driven to exactly zero
does NOT contribute zero; the fade maps zero to -0.025. So zeroing a bond's
donor or acceptor weight does not remove the bond, it converts it into a
spurious -0.025 contribution. To remove a bond cleanly we instead force its
distance polynomial to a large positive value, which drives the bond energy
above the 0.1 truncation threshold so the fade sets it to exactly zero. The four
removal passes then partition the total hydrogen-bond energy bond for bond, and
the four components sum back to the unmodified aggregate, which the test suite
asserts to be bit-identical.
"""

from typing import Dict, List, Optional, Sequence

import attr
import torch

from tmol.database import ParameterDatabase
from tmol.pose.pose_stack import PoseStack
from tmol.score.hbond.hbond_energy_term import HBondEnergyTerm
from tmol.score.hbond.params import HBondParamResolver

from .weights import HBOND_COMPONENTS

# Rosetta chemical-type names for the protein backbone amide donor and the
# protein backbone carbonyl acceptor. Every other hbond donor / acceptor type in
# the database is a side-chain polar group.
_BACKBONE_DONOR_TYPE = "hbdon_PBA"
_BACKBONE_ACCEPTOR_TYPE = "hbacc_PBA"

# REF2015 short-range backbone-backbone sequence-separation window: residues i
# and j are short range when 1 <= |i - j| <= 4 on the same chain.
_SR_BB_MIN_SEP = 1
_SR_BB_MAX_SEP = 4

# Layout of the compacted hbond pair-polynomial table, last dimension. Each
# (donor type, acceptor type) row stores three polynomials back to back, each as
# eleven coefficients, one pad, a two-entry input range and a two-entry output
# bound. The A-H distance polynomial comes first, so its range minimum and bound
# minimum sit at these offsets. See tmol/score/hbond/params.py
# CompactedHBondDatabase.from_database for the concatenation order.
_AHDIST_RANGE_MIN = 12
_AHDIST_BOUND_MIN = 14

# Value used to push a removed bond's A-H distance polynomial well above the
# kernel's 0.1 truncation threshold. Any real A-H distance is far below the
# range minimum, so the polynomial returns the bound minimum for every removed
# bond, the bond energy lands above the truncation threshold, and the per-bond
# fade sets it to exactly zero.
_REMOVE_RANGE_MIN = 1.0e30
_REMOVE_BOUND_MIN = 1.0e6


@attr.s(auto_attribs=True, frozen=True)
class HBondComponentScores:
    """The four REF2015 hbond components for one pose, plus the total.

    Each component tensor is indexed ``[block_i, block_j]`` over the residues of
    the pose and holds the summed hydrogen-bond energy assigned to that
    component for that residue pair. The block-pair kernel populates a single
    triangle of the block-by-block matrix, and the four components follow that
    same triangle convention.
    """

    hbond_sr_bb: torch.Tensor
    hbond_lr_bb: torch.Tensor
    hbond_bb_sc: torch.Tensor
    hbond_sc: torch.Tensor
    total: torch.Tensor

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "hbond_sr_bb": self.hbond_sr_bb,
            "hbond_lr_bb": self.hbond_lr_bb,
            "hbond_bb_sc": self.hbond_bb_sc,
            "hbond_sc": self.hbond_sc,
        }


class Ref2015HBondDecomposition:
    """Emit REF2015's per-residue-pair hbond decomposition from a tmol pose.

    The decomposition reuses the standard tmol ``HBondEnergyTerm`` and its
    compiled block-pair kernel unchanged. Construct one instance per parameter
    database / device, call :meth:`setup` once for a pose, then :meth:`decompose`
    to obtain the four components for each pose in the stack.
    """

    def __init__(self, param_db: ParameterDatabase, device: torch.device):
        self.device = device
        self.term = HBondEnergyTerm(param_db=param_db, device=device)

        resolver = HBondParamResolver.from_database(
            param_db.chemical, param_db.scoring.hbond, device
        )
        # The donor / acceptor type ordering of the resolver is the same axis
        # ordering as the compacted pair-parameter table, so these indices line
        # up with dimension 0 (donor) and dimension 1 (acceptor) of that table.
        (self._backbone_donor_ind,) = resolver.donor_type_index.get_indexer(
            [_BACKBONE_DONOR_TYPE]
        )
        (self._backbone_acceptor_ind,) = resolver.acceptor_type_index.get_indexer(
            [_BACKBONE_ACCEPTOR_TYPE]
        )
        if self._backbone_donor_ind < 0 or self._backbone_acceptor_ind < 0:
            raise ValueError(
                "hbond database is missing the protein backbone donor "
                f"({_BACKBONE_DONOR_TYPE}) or acceptor "
                f"({_BACKBONE_ACCEPTOR_TYPE}) type required for the REF2015 "
                "backbone / side-chain split"
            )
        self._n_donor_types = len(resolver.donor_type_index)
        self._n_acceptor_types = len(resolver.acceptor_type_index)

        # Donor / acceptor type indices that are NOT the backbone type, i.e. the
        # side-chain classes.
        self._sidechain_donor_inds = [
            t for t in range(self._n_donor_types) if t != self._backbone_donor_ind
        ]
        self._sidechain_acceptor_inds = [
            t for t in range(self._n_acceptor_types) if t != self._backbone_acceptor_ind
        ]
        self._is_setup = False

    def setup(self, pose_stack: PoseStack) -> "Ref2015HBondDecomposition":
        """Run the term's one-time block-type and pose setup for ``pose_stack``."""
        for block_type in pose_stack.packed_block_types.active_block_types:
            self.term.setup_block_type(block_type)
        self.term.setup_packed_block_types(pose_stack.packed_block_types)
        self.term.setup_poses(pose_stack)
        self._is_setup = True
        return self

    def _score_subset(
        self,
        module,
        coords: torch.Tensor,
        base_tables,
        keep_donor_backbone: bool,
        keep_acceptor_backbone: bool,
    ) -> torch.Tensor:
        """Block-pair hbond energy for one donor-class by acceptor-class block.

        Keeps only the bonds whose donor is the chosen donor class and whose
        acceptor is the chosen acceptor class; every other bond is removed by
        forcing its A-H distance polynomial above the truncation threshold.
        """
        base_pair, base_poly, base_global = base_tables
        poly = base_poly.clone()

        # Donor types to remove: everything that is not the kept donor class.
        if keep_donor_backbone:
            remove_donor_inds: Sequence[int] = self._sidechain_donor_inds
        else:
            remove_donor_inds = [self._backbone_donor_ind]
        # Acceptor types to remove: everything that is not the kept acceptor class.
        if keep_acceptor_backbone:
            remove_acceptor_inds: Sequence[int] = self._sidechain_acceptor_inds
        else:
            remove_acceptor_inds = [self._backbone_acceptor_ind]

        for di in remove_donor_inds:
            poly[di, :, _AHDIST_RANGE_MIN] = _REMOVE_RANGE_MIN
            poly[di, :, _AHDIST_BOUND_MIN] = _REMOVE_BOUND_MIN
        for ai in remove_acceptor_inds:
            poly[:, ai, _AHDIST_RANGE_MIN] = _REMOVE_RANGE_MIN
            poly[:, ai, _AHDIST_BOUND_MIN] = _REMOVE_BOUND_MIN

        # Inject the edited polynomial table through the term's per-dtype cache
        # so the existing scoring module picks it up on the next forward without
        # any kernel change.
        self.term._param_tables_by_dtype[coords.dtype] = (
            base_pair,
            poly,
            base_global,
        )
        out = module(coords)
        # out is (1, n_poses, max_n_blocks, max_n_blocks) for the single hbond
        # score type; drop the leading score-type axis.
        return out[0]

    def _sr_bb_mask(self, pose_stack: PoseStack, pose_ind: int, n_blocks: int):
        """Boolean ``[n_blocks, n_blocks]`` short-range backbone-backbone mask."""
        chain_id = pose_stack.chain_id[pose_ind, :n_blocks].to(torch.int64)
        block_index = torch.arange(n_blocks, device=self.device)
        same_chain = chain_id[:, None] == chain_id[None, :]
        sep = (block_index[:, None] - block_index[None, :]).abs()
        return same_chain & (sep >= _SR_BB_MIN_SEP) & (sep <= _SR_BB_MAX_SEP)

    def decompose(
        self, pose_stack: PoseStack, coords: Optional[torch.Tensor] = None
    ) -> List[HBondComponentScores]:
        """Return the REF2015 hbond components for each pose in ``pose_stack``.

        Args:
            pose_stack: The pose(s) to score; :meth:`setup` must have run for it.
            coords: Optional coordinates to score; defaults to the pose stack's
                own coordinates.

        Returns:
            A list of :class:`HBondComponentScores`, one per pose.
        """
        if not self._is_setup:
            raise RuntimeError(
                "Ref2015HBondDecomposition.setup(pose_stack) must be called "
                "before decompose()"
            )

        if coords is None:
            coords = pose_stack.coords
        coords = coords.detach()

        module = self.term.render_block_pair_scoring_module(pose_stack)
        # Build (and cache) the unmodified parameter tables once; every removal
        # pass is a copy of the polynomial table with a few cells edited.
        base_tables = self.term._param_tables(coords.dtype)
        try:
            bb_bb = self._score_subset(module, coords, base_tables, True, True)
            bb_donor_sc_acc = self._score_subset(
                module, coords, base_tables, True, False
            )
            sc_donor_bb_acc = self._score_subset(
                module, coords, base_tables, False, True
            )
            sc_sc = self._score_subset(module, coords, base_tables, False, False)
        finally:
            # Restore the unmodified tables so the term is left exactly as found.
            self.term._param_tables_by_dtype[coords.dtype] = base_tables

        bb_sc = bb_donor_sc_acc + sc_donor_bb_acc
        total = bb_bb + bb_sc + sc_sc

        n_poses = bb_bb.shape[0]
        n_blocks = bb_bb.shape[-1]
        results = []
        for pose_ind in range(n_poses):
            sr_mask = self._sr_bb_mask(pose_stack, pose_ind, n_blocks).to(bb_bb.dtype)
            bb_bb_p = bb_bb[pose_ind]
            results.append(
                HBondComponentScores(
                    hbond_sr_bb=bb_bb_p * sr_mask,
                    hbond_lr_bb=bb_bb_p * (1.0 - sr_mask),
                    hbond_bb_sc=bb_sc[pose_ind],
                    hbond_sc=sc_sc[pose_ind],
                    total=total[pose_ind],
                )
            )
        return results

    def aggregate(
        self, pose_stack: PoseStack, coords: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """The unmodified single aggregate hbond energy per residue pair.

        Returned shape is ``(n_poses, max_n_blocks, max_n_blocks)``. The four
        decomposed components sum to this value pair for pair.
        """
        if not self._is_setup:
            raise RuntimeError(
                "Ref2015HBondDecomposition.setup(pose_stack) must be called "
                "before aggregate()"
            )
        if coords is None:
            coords = pose_stack.coords
        coords = coords.detach()
        module = self.term.render_block_pair_scoring_module(pose_stack)
        return module(coords)[0]


# Re-export the component name tuple for callers assembling output columns.
HBOND_COMPONENT_NAMES = HBOND_COMPONENTS
