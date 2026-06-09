# REF2015 hydrogen-bond decomposition and lk_ball_wtd packaging

This document describes an additive `tmol.score.ref2015` package that lets tmol
emit two REF2015-style per-residue-pair quantities on top of its existing energy
terms:

1. the REF2015 four-component hydrogen-bond decomposition
   (`hbond_sr_bb`, `hbond_lr_bb`, `hbond_bb_sc`, `hbond_sc`), and
2. the REF2015 `lk_ball_wtd` packaging of the anisotropic-solvation sub-terms.

The package is additive and backward compatible. It does not change the default
`beta_nov2016` score function, the existing `hbond` or `lk_ball` term
implementations, or any compiled kernel. The `beta_nov2016` path is bit
unchanged; its term baselines and the existing hbond / lk_ball term tests pass
exactly.

## Why a decomposition is needed

tmol's `hbond` term reports a single aggregate energy per residue pair. The
REF2015 score function reports the same hydrogen bonds split across four
components, distinguished by which polar atoms are on the protein backbone and,
for backbone-backbone bonds, by the sequence separation of the two residues.
tmol's `lk_ball` term, conversely, exposes four sub-terms
(`lk_ball_iso`, `lk_ball`, `lk_bridge`, `lk_bridge_uncpl`), where REF2015 reports
a single `lk_ball_wtd` value per residue pair. Reproducing the REF2015 per-pair
assignment for these two terms is what this package adds.

## The hydrogen-bond four-way split

### Classification rule

Each hydrogen bond contributes its energy to exactly one component. The
assignment is purely a classification of the bond; the per-bond energy itself is
unchanged. The rule, as implemented in `Ref2015HBondDecomposition`, is:

- A donor or acceptor is a backbone polar atom when it has the protein backbone
  amide-donor chemical type (`hbdon_PBA`) or the protein backbone carbonyl
  acceptor chemical type (`hbacc_PBA`). Every other donor / acceptor type is on a
  side chain.
- A bond is backbone-backbone only when both its donor and its acceptor are of
  the backbone type. Backbone-backbone bonds go to `hbond_sr_bb` or
  `hbond_lr_bb`.
- A backbone-backbone bond is short range (`hbond_sr_bb`) when the two residues
  are one to four positions apart along the same chain, and long range
  (`hbond_lr_bb`) otherwise. A backbone-backbone bond between residues on
  different chains is long range.
- A bond with exactly one backbone polar atom (backbone donor with side-chain
  acceptor, or side-chain donor with backbone acceptor) goes to `hbond_bb_sc`.
- A bond with neither polar atom on the backbone goes to `hbond_sc`.

### How the split is computed exactly

The decomposition reuses the existing hbond block-pair scoring module. It
evaluates the module four times, once for each (donor class, acceptor class)
block, removing on each pass the bonds that do not belong to that block, then
splits the backbone-backbone block into short and long range using the
sequence-separation rule above.

The mechanism used to remove a class of bonds is the load-bearing detail. The
hbond kernel computes each bond's energy as a geometric polynomial sum
multiplied by the per-pair donor and acceptor weights, and then applies a
per-bond truncate-and-fade: a bond energy above `0.1` is set to zero, and a bond
energy in `(-0.1, 0.1]` is replaced by a smooth quadratic. A consequence of the
fade is that a bond whose energy is driven to exactly zero does not contribute
zero, because the fade maps zero to `-0.025`. So zeroing a bond's donor or
acceptor weight does not remove the bond; it converts the bond into a spurious
`-0.025` contribution, and a weight-masked decomposition does not sum back to the
aggregate.

To remove a bond cleanly, the decomposition instead forces the bond's A-H
distance polynomial to a large positive value. This drives the bond energy above
the `0.1` truncation threshold, so the fade sets the bond to exactly zero with no
residual. With this mechanism the four removal passes partition the total
hydrogen-bond energy bond for bond, and the four components sum back to the
unmodified aggregate exactly. The test suite asserts this reconstruction is bit
identical.

### Usage

```python
from tmol.io import pose_stack_from_pdb
from tmol.score.ref2015.hbond_decomposition import Ref2015HBondDecomposition

pose = pose_stack_from_pdb(pdb, device)
dec = Ref2015HBondDecomposition(param_db, device).setup(pose)
components = dec.decompose(pose)        # one HBondComponentScores per pose
aggregate = dec.aggregate(pose)         # the unmodified per-pair hbond energy
```

Each `HBondComponentScores` holds the four per-residue-pair component tensors
plus their `total`, which equals the aggregate pair for pair.

## The lk_ball_wtd packaging

### The REF2015 assembly

In REF2015 the `lk_ball_wtd` value of a residue pair is assembled inside the
LK-ball energy method, not as a scorefunction-weighted sum of separately
reported sub-terms. For each ordered heavy-atom pair the method computes an
isotropic Lazaridis-Karplus desolvation and an anisotropic ("ball") desolvation,
which is the isotropic value scaled by an orientation factor, and accumulates

```
lk_ball_wtd += w_iso(atom type) * lk_iso + w_aniso(atom type) * lk_aniso
```

where `w_iso` and `w_aniso` are per-atom-type weights from the atom-type set, and
the bridge contributions are not included. tmol's `lk_ball_iso` and `lk_ball`
sub-terms correspond to the isotropic and anisotropic desolvations respectively.

### Parameter-sourcing boundary

Two facts make a REF2015-exact `lk_ball_wtd` a maintainer-sourced quantity
rather than something this package can compute on its own:

1. The per-atom-type weights `w_iso` and `w_aniso` are atom-type-set parameters
   that are not vendored here.
2. The per-atom-type weighting is applied to each atom pair before the
   contributions are summed over a residue pair, so it cannot be applied exactly
   to tmol's already-summed per-residue-pair sub-term tensors.

In addition, tmol's isotropic and anisotropic desolvation primitives are
evaluated on the shipped `beta_nov2016` etable, not the REF2015 etable.

The package therefore provides the weighted-combination shape of `lk_ball_wtd`
(isotropic plus anisotropic, no bridge) as a utility,
`lk_ball_wtd_from_subterms`. With uniform scalar sub-weights this is a
per-residue-pair approximation of the REF2015 packaging, not an exact
reproduction. A REF2015-exact `lk_ball_wtd` requires applying the per-atom-type
weights at the atom-pair level inside the lk_ball kernel and evaluating the
desolvation on the REF2015 etable; both the per-atom-type weights and the
REF2015 etable are maintainer-sourced.

### Usage

```python
from tmol.score.ref2015.lk_ball_wtd import lk_ball_wtd_from_subterms

# subterms: the (4, ...) lk_ball block-pair output
#           (lk_ball_iso, lk_ball, lk_bridge, lk_bridge_uncpl)
wtd = lk_ball_wtd_from_subterms(subterms)   # default: iso + ball, no bridge
```

## Selecting the REF2015 weight set

`tmol.score.ref2015_component_weights()` returns the REF2015 top-level weights
for the in-scope two-body contact terms (LJ, solvation, electrostatics,
`lk_ball_wtd`, and the four hydrogen-bond components). It sits alongside the
`beta_nov2016` builder and does not modify it. A downstream energy provider
selects the REF2015 packaging by using this weight set together with the
`tmol.score.ref2015` decomposition and packaging on the existing tmol terms.

REF2015 and `beta_nov2016` share the comparable top-level weights; they differ in
the refit LJ / solvation etable and in the per-pair decomposition of the hbond
and lk_ball terms. A score function that reproduces REF2015 end to end therefore
additionally requires the REF2015 LJ / solvation etable and hydrogen-bond
polynomial parameter tier, which is not shipped with tmol (the shipped parameter
database is the `beta_nov2016` tier). That parameter tier is maintainer-sourced.

## Measured agreement

The agreement that can be checked without a licensed reference is the internal
self-consistency of the decomposition: on a fixed structure the four hbond
components sum to the unmodified tmol aggregate hbond energy bit for bit (maximum
per-residue-pair difference zero), verified for the bundled ubiquitin structure
and a second small bundled structure, for single and multiple poses. The lk_ball
packaging is checked for the correct contraction of the four-channel sub-term
tensor and for agreement with the explicit sub-term combination.

A direct comparison against a live REF2015 reference (per-residue-pair hbond
components and `lk_ball_wtd` from a Rosetta build of the score app or from a
licensed Rosetta scoring host) is a maintainer-gated step, because that
reference cannot be produced in this environment. The same is true of the
REF2015 etable and the per-atom-type lk_ball weights named above. Where a
parameter value could not be sourced cleanly it is documented here and in the
package rather than substituted.

## Reference reading

The classification and assembly rules above were derived by reading the public
Rosetta source for ground-truth understanding (the math and the numeric test
oracles), not by copying it. Relevant locations:

- Hydrogen-bond component assignment and the weight-type bucketing:
  `source/src/core/scoring/hbonds/hbonds.cc` (the accumulation switch around
  lines 716-738), `HBEvalTuple.cc` (the evaluation tuple, lines 56-59), and the
  backbone polar chemical types `hbdon_PBA` / `hbacc_PBA` in
  `hbonds/types.hh` (lines 71, 96).
- The short-range versus long-range backbone-backbone sequence window and the
  cross-chain rule: `source/src/core/scoring/hbonds/hbonds_geom.cc`
  (lines 820-831, 882).
- The LK-ball assembly of `lk_ball_wtd` from the isotropic and anisotropic
  desolvations with per-atom-type weights:
  `source/src/core/scoring/lkball/LK_BallEnergy.cc` (the score-type registration
  around lines 459-466 and the per-atom-pair accumulation around lines
  1522-1546), and the per-atom-type weight setup in
  `lkball/LK_BallInfo.cc` (lines 511-565).
- The hbond and lk_ball unit tests used as numeric oracles:
  `source/test/core/scoring/hbonds/HBonds.cxxtest.hh`,
  `source/test/core/scoring/hbonds/HBondEnergy.cxxtest.hh`, and
  `source/test/core/scoring/lkball/LK_BallEnergy.cxxtest.hh`. The numbers ported
  from these tests are kept as data in
  `tmol/tests/score/ref2015/rosetta_reference_values.py`, with the originating
  file and line recorded for each value.

## License

This package is original Apache-2.0 code. No Rosetta source code, comment text,
docstring, or licensed parameter file is reproduced anywhere in it or in the
tests. The Rosetta source was read only to understand the math and to record the
numeric unit-test oracles (numbers are facts, not copyrightable code). Parameter
values that belong to the non-redistributable Rosetta database tier (the REF2015
etable, the hydrogen-bond polynomial set, and the per-atom-type lk_ball weights)
are not vendored; they are documented as maintainer-sourced.
