"""Find clusters of chains in each frame and identify the condensate.

Two chains are in the same cluster if they are linked by a path of
bead-bead contacts, where a contact is any bead pair closer than
``bead_cutoff`` (chosen from g(r) in ``rdf.py``). Think of people
holding hands: A holds B and B holds C, so A and C are in the same
group even though they are not touching.

In each frame the **largest cluster** is taken to be the condensate
(dense phase); everything else is the dilute phase.

The per-frame calculation is split into small steps so each can be
checked on its own:

1. :func:`find_bead_pairs` -- which beads are touching?
2. :func:`label_bead_components` -- which beads are connected?
3. :func:`assign_chain_labels` -- which cluster is each chain in?
4. :func:`find_largest_cluster` -- which cluster is the condensate?
5. :func:`count_phase_composition` -- what is in each phase?

:func:`run_clustering` runs these steps over every frame. Its output
``chain_membership`` is what the contact-map and contact-dynamics
analyses use.

**Chains vs. units.** Some systems are built from fixed complexes that
move together, e.g. one protein + one DNA + one αKG. For those, the
meaningful phase population is the number of *units*, not chains.
:func:`build_unit_index`, :func:`check_unit_integrity` and
:func:`count_units_in_largest` handle this. Systems without fixed units
are counted per chain, with the per-population breakdown saved by
:func:`save_composition_csv`.

**Handing results to the contact analyses.**
:func:`save_condensate_membership` writes ``chain_membership`` to an
``.npz`` file together with everything needed to match it to the
trajectory later (exact frames, chain order). The contact notebooks read
it with :func:`load_condensate_membership`, which checks that match,
instead of re-running the clustering.

"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Union

import MDAnalysis as mda
import numpy as np
import pandas as pd
from MDAnalysis.lib.nsgrid import FastNS
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════════
# Per-frame steps
# ══════════════════════════════════════════════════════════════════════

def find_bead_pairs(
    positions: np.ndarray,
    box: np.ndarray,
    cutoff: float,
) -> np.ndarray:
    """Find every pair of beads closer than ``cutoff`` in one frame.

    Uses the MDAnalysis ``FastNS`` grid search with periodic boundaries.
    Each pair is listed once, smaller index first.

    :param positions: Bead coordinates, shape ``(n_beads, 3)``, in Å
        (``universe.atoms.positions``).
    :type positions: np.ndarray
    :param box: Box dimensions ``[Lx, Ly, Lz, alpha, beta, gamma]``
        (``universe.dimensions``).
    :type box: np.ndarray
    :param cutoff: Contact distance in Å (``bead_cutoff``).
    :type cutoff: float
    :return: Array of shape ``(n_pairs, 2)`` with the bead indices of
        each touching pair; empty if there are none.
    :rtype: np.ndarray
    """
    nsr = FastNS(cutoff=cutoff, coords=positions, box=box, pbc=True)
    return nsr.self_search().get_pairs()


def label_bead_components(pairs: np.ndarray, n_beads: int) -> np.ndarray:
    """Group beads into connected networks (connected components).

    The bead pairs are treated as the edges of an undirected graph.
    Beads that can reach each other through any path of contacts get the
    same label; an isolated bead gets a label of its own.

    :param pairs: Touching bead pairs from :func:`find_bead_pairs`,
        shape ``(n_pairs, 2)``.
    :type pairs: np.ndarray
    :param n_beads: Total number of beads in the frame.
    :type n_beads: int
    :return: Component label of each bead, shape ``(n_beads,)``.
    :rtype: np.ndarray
    """
    # The adjacency matrix must be symmetric: add each pair both ways
    row = np.concatenate([pairs[:, 0], pairs[:, 1]])
    col = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(row), dtype=np.int32)
    adjacency = csr_matrix((data, (row, col)), shape=(n_beads, n_beads))

    _, bead_labels = connected_components(adjacency, directed=False)
    return bead_labels


def assign_chain_labels(
    bead_labels: np.ndarray,
    all_atomgroups: List[mda.AtomGroup],
) -> np.ndarray:
    """Assign each chain to the cluster most of its beads are in.

    This is a majority vote over the chain's beads. Bonded beads sit much
    closer than any sensible cutoff, so in practice all beads of a chain
    share one label and the vote is unanimous.

    :param bead_labels: Component label of each bead, from
        :func:`label_bead_components`.
    :type bead_labels: np.ndarray
    :param all_atomgroups: One AtomGroup per chain, from
        ``system.flatten_atomgroups``.
    :type all_atomgroups: List[mda.AtomGroup]
    :return: Cluster label of each chain (int32); ``-1`` for a chain with
        no beads.
    :rtype: np.ndarray
    """
    chain_labels = np.full(len(all_atomgroups), -1, dtype=np.int32)

    for unit_idx, ag in enumerate(all_atomgroups):
        beads = bead_labels[ag.indices]
        if len(beads) == 0:     # empty AtomGroup — leave as -1
            continue
        chain_labels[unit_idx] = np.bincount(beads).argmax()

    return chain_labels


def cluster_frame(
    positions: np.ndarray,
    box: np.ndarray,
    cutoff: float,
    all_atomgroups: List[mda.AtomGroup],
) -> np.ndarray:
    """Assign every chain to a cluster for one frame.

    Runs :func:`find_bead_pairs`, :func:`label_bead_components` and
    :func:`assign_chain_labels` in turn. If no beads touch at all, every
    chain is its own cluster (labels ``0, 1, 2, ...``).

    :param positions: Bead coordinates, shape ``(n_beads, 3)``, in Å.
    :type positions: np.ndarray
    :param box: Box dimensions ``[Lx, Ly, Lz, alpha, beta, gamma]``.
    :type box: np.ndarray
    :param cutoff: Contact distance in Å (``bead_cutoff``).
    :type cutoff: float
    :param all_atomgroups: One AtomGroup per chain.
    :type all_atomgroups: List[mda.AtomGroup]
    :return: Cluster label of each chain (int32).
    :rtype: np.ndarray
    """
    pairs = find_bead_pairs(positions, box, cutoff)

    if len(pairs) == 0:
        return np.arange(len(all_atomgroups), dtype=np.int32)

    bead_labels = label_bead_components(pairs, len(positions))
    return assign_chain_labels(bead_labels, all_atomgroups)


def find_largest_cluster(
    chain_labels: np.ndarray,
) -> Tuple[np.integer, List[np.integer], np.ndarray]:
    """Identify the largest cluster and list all cluster sizes.

    Chains labelled ``-1`` (empty AtomGroups) are ignored. If two
    clusters tie for largest, the one with the lower label is chosen.

    :param chain_labels: Cluster label of each chain, from
        :func:`cluster_frame`.
    :type chain_labels: np.ndarray
    :return: ``(largest_label, cluster_sizes, valid_mask)``: the label of
        the largest cluster; the number of chains in every cluster,
        sorted largest first (``cluster_sizes[0]`` is the condensate);
        and a boolean mask of chains with a valid label.
    :rtype: Tuple[np.integer, List[np.integer], np.ndarray]
    """
    valid_mask = chain_labels >= 0
    valid_labels = chain_labels[valid_mask]

    counts = np.bincount(valid_labels)
    largest_label = counts.argmax()

    cluster_sizes = sorted(
        [counts[label] for label in np.unique(valid_labels)],
        reverse=True)

    return largest_label, cluster_sizes, valid_mask


def count_phase_composition(
    categories: np.ndarray,
    in_largest: np.ndarray,
    unique_categories: List[str],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Count chains of each category in the condensate and dilute phase.

    Works for any per-chain category: molecule type (``"protein"``,
    ``"ligand"``) or population label (``"protein_pop0"``).

    :param categories: Category of each chain (chains with a valid
        cluster label only).
    :type categories: np.ndarray
    :param in_largest: Boolean mask, same length as ``categories``; True
        where the chain is in the largest cluster.
    :type in_largest: np.ndarray
    :param unique_categories: Categories to count, in reporting order.
    :type unique_categories: List[str]
    :return: ``(condensate, dilute)``: dictionaries mapping each category
        to its chain count in the condensate and in the dilute phase.
    :rtype: Tuple[Dict[str, int], Dict[str, int]]
    """
    condensate = {}
    dilute = {}
    for category in unique_categories:
        mask = categories == category
        condensate[category] = np.sum(mask & in_largest)
        dilute[category] = np.sum(mask & ~in_largest)
    return condensate, dilute


# ══════════════════════════════════════════════════════════════════════
# Full trajectory
# ══════════════════════════════════════════════════════════════════════

def count_chains_per_category(categories: np.ndarray) -> Dict[str, int]:
    """Count the total number of chains in each category.

    Categories are listed in order of first appearance.

    :param categories: Category of each chain, e.g. ``all_mol_types`` or
        ``all_type_labels``.
    :type categories: np.ndarray
    :return: Mapping from category to number of chains.
    :rtype: Dict[str, int]
    """
    return {category: np.sum(categories == category)
            for category in dict.fromkeys(categories)}


def run_clustering(
    universe: mda.Universe,
    frame_slice: slice,
    bead_cutoff: float,
    all_atomgroups: List[mda.AtomGroup],
    all_mol_types: np.ndarray,
    all_type_labels: np.ndarray,
    show_progress: bool = True,
) -> dict:
    """Cluster every frame in the window and record condensate data.

    All counts here are per **chain**. The returned dictionary uses the
    variable names of the original notebooks, so its entries can be
    unpacked and used unchanged:

    * ``"largest_cluster_size"`` -- int32 ``(n_frames,)``: chains in the
      largest cluster
    * ``"chain_membership"`` -- bool ``(n_frames, n_chains)``: True where
      the chain is in the largest cluster in that frame
    * ``"all_cluster_sizes"`` -- list (one entry per frame) of cluster
      sizes in chains, largest first
    * ``"condensate_counts"``, ``"dilute_counts"`` -- dict: molecule type
      → int32 ``(n_frames,)`` chain counts in each phase
    * ``"condensate_pop_counts"``, ``"dilute_pop_counts"`` -- the same,
      per population label
    * ``"chain_labels"`` -- int32 ``(n_frames, n_chains)``: cluster label
      of every chain in every frame (used by
      :func:`check_unit_integrity`)

    :param universe: Universe loaded from the ``.psf`` and ``.dcd``
        files.
    :type universe: mda.Universe
    :param frame_slice: Frames to analyse, from
        ``system.trajectory_slicer``.
    :type frame_slice: slice
    :param bead_cutoff: Contact distance in Å, from
        ``rdf.choose_bead_cutoff``.
    :type bead_cutoff: float
    :param all_atomgroups: One AtomGroup per chain, from
        ``system.flatten_atomgroups``.
    :type all_atomgroups: List[mda.AtomGroup]
    :param all_mol_types: Molecule type of each chain.
    :type all_mol_types: np.ndarray
    :param all_type_labels: Population label of each chain.
    :type all_type_labels: np.ndarray
    :param show_progress: If True, show a tqdm progress bar.
    :type show_progress: bool
    :return: Dictionary of results (see above).
    :rtype: dict
    """
    n_frames = len(universe.trajectory[frame_slice])
    n_chains = len(all_atomgroups)
    unique_labels = list(dict.fromkeys(all_type_labels))
    unique_mol_types = list(dict.fromkeys(all_mol_types))

    # ── Storage ───────────────────────────────────────────────────
    largest_cluster_size = np.zeros(n_frames, dtype=np.int32)
    chain_membership = np.zeros((n_frames, n_chains), dtype=bool)
    chain_labels_all = np.zeros((n_frames, n_chains), dtype=np.int32)
    all_cluster_sizes = []

    condensate_counts = {t: np.zeros(n_frames, dtype=np.int32)
                         for t in unique_mol_types}
    dilute_counts = {t: np.zeros(n_frames, dtype=np.int32)
                     for t in unique_mol_types}
    condensate_pop_counts = {label: np.zeros(n_frames, dtype=np.int32)
                             for label in unique_labels}
    dilute_pop_counts = {label: np.zeros(n_frames, dtype=np.int32)
                         for label in unique_labels}

    # ── Frame loop ────────────────────────────────────────────────
    for frame_count, ts in enumerate(tqdm(universe.trajectory[frame_slice],
                                          desc="Connected components",
                                          total=n_frames,
                                          disable=not show_progress)):

        chain_labels = cluster_frame(universe.atoms.positions,
                                     universe.dimensions,
                                     bead_cutoff,
                                     all_atomgroups)

        largest_label, cluster_sizes, valid_mask = \
            find_largest_cluster(chain_labels)
        in_largest = chain_labels[valid_mask] == largest_label

        largest_cluster_size[frame_count] = cluster_sizes[0]
        chain_membership[frame_count] = chain_labels == largest_label
        chain_labels_all[frame_count] = chain_labels
        all_cluster_sizes.append(cluster_sizes)

        # Composition per molecule type (e.g. protein, ligand)
        in_c, out_c = count_phase_composition(all_mol_types[valid_mask],
                                              in_largest, unique_mol_types)
        for t in unique_mol_types:
            condensate_counts[t][frame_count] = in_c[t]
            dilute_counts[t][frame_count] = out_c[t]

        # Composition per population (e.g. protein_pop0, protein_pop1)
        in_c, out_c = count_phase_composition(all_type_labels[valid_mask],
                                              in_largest, unique_labels)
        for label in unique_labels:
            condensate_pop_counts[label][frame_count] = in_c[label]
            dilute_pop_counts[label][frame_count] = out_c[label]

    return {
        "largest_cluster_size": largest_cluster_size,
        "chain_membership": chain_membership,
        "all_cluster_sizes": all_cluster_sizes,
        "condensate_counts": condensate_counts,
        "dilute_counts": dilute_counts,
        "condensate_pop_counts": condensate_pop_counts,
        "dilute_pop_counts": dilute_pop_counts,
        "chain_labels": chain_labels_all,
    }


# ══════════════════════════════════════════════════════════════════════
# Units (fixed complexes that move together)
# ══════════════════════════════════════════════════════════════════════

def build_unit_index(
    unit_composition: Dict[str, int],
    all_mol_types: np.ndarray,
    all_type_labels: np.ndarray,
) -> np.ndarray:
    """List which chains make up each unit.

    Unit ``k`` is formed by the ``k``-th chain of each molecule type in
    ``unit_composition`` (in the order of ``all_mol_types``), the same
    pairing the contact-map notebook uses. Columns follow the order of
    the dictionary, so the first molecule type listed (e.g.
    ``"protein"``) decides whether a unit is in the condensate.

    Supported: every count equal to 1 (1:1:... complexes) and a single
    population per molecule type. Anything else stops with an error
    rather than guessing how chains are grouped.

    :param unit_composition: Chains of each molecule type in one unit,
        e.g. ``{"protein": 1, "dna": 1, "ligand": 1}``.
    :type unit_composition: Dict[str, int]
    :param all_mol_types: Molecule type of each chain.
    :type all_mol_types: np.ndarray
    :param all_type_labels: Population label of each chain.
    :type all_type_labels: np.ndarray
    :raises ValueError: If a count is not 1; if a molecule type is missing
        from the system or has more than one population; if the system
        contains molecule types not in ``unit_composition``; or if the
        molecule types have different numbers of chains.
    :return: Integer array of shape ``(n_units, n_types)``; row ``k``
        holds the chain indices of unit ``k``.
    :rtype: np.ndarray
    """
    not_one = {t: n for t, n in unit_composition.items() if n != 1}
    if not_one:
        raise ValueError(f"❌ Only 1:1 unit compositions are supported; "
                         f"got {not_one}. Chain grouping for other "
                         f"ratios is not defined.")

    system_types = set(all_mol_types)
    missing = set(unit_composition) - system_types
    if missing:
        raise ValueError(f"❌ Unit types {missing} not found in this "
                         f"system (types present: {system_types})")
    unaccounted = system_types - set(unit_composition)
    if unaccounted:
        raise ValueError(f"❌ System contains types {unaccounted} that "
                         f"are not in the unit composition — add them or "
                         f"set the composition to None")

    columns = []
    for mol_type in unit_composition:
        mask = all_mol_types == mol_type
        populations = set(all_type_labels[mask])
        if len(populations) > 1:
            raise ValueError(f"❌ '{mol_type}' has several populations "
                             f"{populations}; unit grouping is ambiguous")
        columns.append(np.where(mask)[0])

    lengths = {t: len(c) for t, c in zip(unit_composition, columns)}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"❌ Unequal chain counts per type {lengths} — "
                         f"cannot form 1:1 units")

    return np.column_stack(columns)


def check_unit_integrity(
    chain_labels: np.ndarray,
    unit_index: np.ndarray,
    verbose: bool = True,
) -> np.ndarray:
    """Check that the chains of every unit are in the same cluster.

    Units are built to move together, so a split unit points to a
    problem with the set-up (e.g. a broken restraint) or with the unit
    definition.

    :param chain_labels: Cluster label of every chain in every frame,
        shape ``(n_frames, n_chains)`` (``results["chain_labels"]`` from
        :func:`run_clustering`).
    :type chain_labels: np.ndarray
    :param unit_index: Chains of each unit, from :func:`build_unit_index`.
    :type unit_index: np.ndarray
    :param verbose: If True, print the outcome of the check.
    :type verbose: bool
    :return: Array of shape ``(n_splits, 2)`` with the
        ``(frame_position, unit)`` of every split unit; empty if all
        units stayed together. ``frame_position`` counts frames within
        the analysis window (0 = first analysed frame).
    :rtype: np.ndarray
    """
    # labels[f, k, m] = cluster label of member m of unit k in frame f
    labels = chain_labels[:, unit_index]
    split = (labels != labels[:, :, :1]).any(axis=2)
    splits = np.argwhere(split)

    if len(splits) == 0:
        if verbose:
            print(f"✅ All {unit_index.shape[0]} units stayed together in "
                  f"all {chain_labels.shape[0]} frames")
    else:
        n_frames_hit = len(np.unique(splits[:, 0]))
        print(f"⚠️  {len(splits)} split units across {n_frames_hit} "
              f"frames — unit members were in different clusters")
        print(f"   First cases (frame_position, unit): "
              f"{splits[:5].tolist()}")

    return splits


def count_units_in_largest(
    chain_membership: np.ndarray,
    unit_index: np.ndarray,
) -> np.ndarray:
    """Count the units in the largest cluster, frame by frame.

    A unit counts as in the condensate if its first-listed chain (e.g.
    the protein) is. Use :func:`check_unit_integrity` to confirm the
    other members are always with it.

    :param chain_membership: Condensate membership per chain, shape
        ``(n_frames, n_chains)``, from :func:`run_clustering`.
    :type chain_membership: np.ndarray
    :param unit_index: Chains of each unit, from :func:`build_unit_index`.
    :type unit_index: np.ndarray
    :return: Units in the largest cluster per frame (int32).
    :rtype: np.ndarray
    """
    anchor_chains = unit_index[:, 0]
    return chain_membership[:, anchor_chains].sum(axis=1).astype(np.int32)


# ══════════════════════════════════════════════════════════════════════
# Summary statistics
# ══════════════════════════════════════════════════════════════════════

def summarize_cluster_sizes(
    largest_sizes: np.ndarray,
    all_cluster_sizes: List[List[int]],
    n_total: int,
    chains_per_unit: int = 1,
) -> dict:
    """Compute condensate, dilute-phase and small-cluster statistics.

    The dilute phase is everything outside the largest cluster. Its
    clusters are split into monomers (1 unit), dimers (2), trimers (3)
    and oligomers (4 or more). With ``chains_per_unit > 1`` cluster sizes
    are converted from chains to units first, so a lone protein-DNA-αKG
    complex counts as a monomer, not a trimer.

    Returned keys:

    * ``"mean_condensate"``, ``"std_condensate"``, ``"min_condensate"``,
      ``"max_condensate"`` -- statistics of ``largest_sizes``
    * ``"mean_dilute"``, ``"std_dilute"``, ``"min_dilute"``,
      ``"max_dilute"`` -- statistics of ``n_total - largest_sizes``
    * ``"condensate_fraction"`` -- mean condensate size / ``n_total``
    * ``"mean_monomers"``, ``"mean_dimers"``, ``"mean_trimers"``,
      ``"mean_oligomers"`` -- mean number of such clusters per frame
    * ``"mean_oligomer_chains"`` -- mean number of units (or chains) in
      oligomers

    :param largest_sizes: Largest-cluster size per frame, in units or in
        chains.
    :type largest_sizes: np.ndarray
    :param all_cluster_sizes: Cluster sizes in chains per frame, largest
        first, from :func:`run_clustering`.
    :type all_cluster_sizes: List[List[int]]
    :param n_total: Total number of units (or chains) in the system.
    :type n_total: int
    :param chains_per_unit: Chains in one unit; 1 when counting chains.
    :type chains_per_unit: int
    :return: Dictionary of statistics (see above).
    :rtype: dict
    """
    dilute_per_frame = n_total - largest_sizes

    monomers, dimers, trimers = [], [], []
    oligomers, oligomer_chains = [], []

    for sizes in all_cluster_sizes:
        # index 0 is the condensate; convert chains → units
        dilute_sizes = [s // chains_per_unit for s in sizes[1:]]
        monomers.append(sum(1 for s in dilute_sizes if s == 1))
        dimers.append(sum(1 for s in dilute_sizes if s == 2))
        trimers.append(sum(1 for s in dilute_sizes if s == 3))
        oligo_clusters = [s for s in dilute_sizes if s >= 4]
        oligomers.append(len(oligo_clusters))
        oligomer_chains.append(sum(oligo_clusters))

    return {
        "mean_condensate": largest_sizes.mean(),
        "std_condensate": largest_sizes.std(),
        "min_condensate": largest_sizes.min(),
        "max_condensate": largest_sizes.max(),
        "mean_dilute": dilute_per_frame.mean(),
        "std_dilute": dilute_per_frame.std(),
        "min_dilute": dilute_per_frame.min(),
        "max_dilute": dilute_per_frame.max(),
        "condensate_fraction": largest_sizes.mean() / n_total,
        "mean_monomers": np.mean(monomers),
        "mean_dimers": np.mean(dimers),
        "mean_trimers": np.mean(trimers),
        "mean_oligomers": np.mean(oligomers),
        "mean_oligomer_chains": np.mean(oligomer_chains),
    }


def report_cluster_statistics(
    stats: dict,
    results: dict,
    n_total: int,
    count_label: str = "chains",
) -> None:
    """Print the condensate and dilute-phase summary.

    Warns if the mean largest cluster holds under half of the system,
    which suggests phase separation is incomplete or absent.

    :param stats: Output of :func:`summarize_cluster_sizes`.
    :type stats: dict
    :param results: Output of :func:`run_clustering` (for the per-type
        and per-population chain counts).
    :type results: dict
    :param n_total: Total number of units (or chains) in the system.
    :type n_total: int
    :param count_label: Word used in the printout, ``"units"`` or
        ``"chains"``.
    :type count_label: str
    """
    if stats["condensate_fraction"] < 0.5:
        print(f"⚠️  Mean largest cluster is only "
              f"{100 * stats['condensate_fraction']:.0f}% of the system")
        print("   Phase separation may be incomplete or absent")
        print("   Interpret condensate/dilute statistics with caution")
        print()

    print("=== Per-Frame Cluster Statistics ===")
    print()
    print("Condensate (largest cluster):")
    print(f"  Mean : {stats['mean_condensate']:.1f} / {n_total} "
          f"{count_label} "
          f"({100 * stats['mean_condensate'] / n_total:.0f}%)")
    print(f"  Std  : {stats['std_condensate']:.1f} {count_label}")
    print(f"  Min  : {stats['min_condensate']} {count_label}")
    print(f"  Max  : {stats['max_condensate']} {count_label}")
    print()
    print("Dilute phase:")
    print(f"  Mean : {stats['mean_dilute']:.1f} / {n_total} "
          f"{count_label} "
          f"({100 * stats['mean_dilute'] / n_total:.0f}%)")
    print(f"  Std  : {stats['std_dilute']:.1f} {count_label}")
    print(f"  Min  : {stats['min_dilute']} {count_label}")
    print(f"  Max  : {stats['max_dilute']} {count_label}")
    print()

    # Chain counts per population (always per chain)
    print("Condensate composition, chains per population (mean ± std):")
    for label, counts in results["condensate_pop_counts"].items():
        n_pop = counts[0] + results["dilute_pop_counts"][label][0]
        print(f"  {label:<16} : {counts.mean():.1f} ± {counts.std():.1f}"
              f" / {n_pop} ({100 * counts.mean() / n_pop:.0f}%)")
    print()

    print(f"Dilute phase cluster breakdown (mean per frame, "
          f"in {count_label}):")
    print(f"  Monomers  (1)   : {stats['mean_monomers']:.1f} clusters  "
          f"→ {stats['mean_monomers']:.1f}")
    print(f"  Dimers    (2)   : {stats['mean_dimers']:.1f} clusters  "
          f"→ {stats['mean_dimers'] * 2:.1f}")
    print(f"  Trimers   (3)   : {stats['mean_trimers']:.1f} clusters  "
          f"→ {stats['mean_trimers'] * 3:.1f}")
    print(f"  Oligomers (4+)  : {stats['mean_oligomers']:.1f} clusters  "
          f"→ {stats['mean_oligomer_chains']:.1f}")


# ══════════════════════════════════════════════════════════════════════
# Saving
# ══════════════════════════════════════════════════════════════════════

def _add_columns_to_csv(
    new_data: pd.DataFrame,
    output_path: Path,
    verbose: bool,
) -> None:
    """Create a CSV or add/overwrite columns in it, matched on ``frame``.

    * file does not exist -- written as is
    * column already in the file -- **overwritten** (warning printed)
    * new column -- added by matching the ``frame`` column

    .. warning::
       Behaviour copied from the original notebook. When adding a new
       column, frames beyond those already in the file are dropped;
       overwriting a column with a different number of frames raises a
       pandas error.

    :param new_data: Table with a ``frame`` column plus the data columns.
    :type new_data: pd.DataFrame
    :param output_path: CSV file to create or update.
    :type output_path: Path
    :param verbose: If True, print what was written.
    :type verbose: bool
    """
    data_columns = [c for c in new_data.columns if c != "frame"]

    if not output_path.exists():
        new_data.to_csv(output_path, index=False)
        if verbose:
            print(f"✅ Created: {output_path} with {data_columns}")
        return

    existing = pd.read_csv(output_path)
    for column in data_columns:
        if column in existing.columns:
            print(f"⚠️  {column} already exists — overwriting")
            existing[column] = new_data[column].values
        else:
            existing = existing.merge(new_data[["frame", column]],
                                      on="frame", how="left")
            if verbose:
                print(f"✅ Appended: {column} → {output_path}")
    existing.to_csv(output_path, index=False)


def save_largest_cluster_csv(
    largest_sizes: np.ndarray,
    output_path: Union[str, Path],
    column_name: str,
    n_total: int,
    verbose: bool = True,
) -> Path:
    """Save the largest-cluster size per frame as one column of a CSV.

    One CSV collects several replicates side by side: a ``frame`` column
    plus one column per run (e.g. ``"apo_rep1"``). See
    :func:`_add_columns_to_csv` for how existing files are updated.

    :param largest_sizes: Largest-cluster size per frame, in units (fixed
        complexes) or in chains (no fixed units).
    :type largest_sizes: np.ndarray
    :param output_path: CSV file to create or update. Parent folders are
        created if needed.
    :type output_path: Union[str, Path]
    :param column_name: Column name for this run, e.g. ``"apo_rep1"``.
    :type column_name: str
    :param n_total: Total units (or chains) in the system, used for the
        printed "Always full" check.
    :type n_total: int
    :param verbose: If True, print what was written and a short summary.
    :type verbose: bool
    :return: Path of the CSV file.
    :rtype: Path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_fr = len(largest_sizes)
    new_data = pd.DataFrame({"frame": np.arange(n_fr),
                             column_name: largest_sizes})
    _add_columns_to_csv(new_data, output_path, verbose)

    if verbose:
        frames_below = np.sum(largest_sizes < n_total)
        print()
        print(f"=== {column_name} ===")
        print(f"Min          : {largest_sizes.min()}")
        print(f"Max          : {largest_sizes.max()}")
        print(f"Mean         : {largest_sizes.mean():.2f}")
        print(f"Std          : {largest_sizes.std():.3f}")
        print(f"Always full  : "
              f"{'Yes ✅' if largest_sizes.min() == n_total else 'No ⚠️'}")
        print(f"Frames below : {frames_below} "
              f"({100 * frames_below / n_fr:.1f}%)")

    return output_path


def save_composition_csv(
    condensate_pop_counts: Dict[str, np.ndarray],
    output_path: Union[str, Path],
    column_prefix: str,
    verbose: bool = True,
) -> Path:
    """Save chains per population in the largest cluster, frame by frame.

    Used for systems without fixed units, where one "chains in the
    condensate" number mixes different molecules. Adds one column per
    population, named ``"<column_prefix>_<population>"`` (e.g.
    ``"mix_rep1_protein_pop0"``). Dilute-phase counts follow as the
    population total minus these values.

    :param condensate_pop_counts: Population label → chains in the
        largest cluster per frame (``results["condensate_pop_counts"]``).
    :type condensate_pop_counts: Dict[str, np.ndarray]
    :param output_path: CSV file to create or update. Parent folders are
        created if needed.
    :type output_path: Union[str, Path]
    :param column_prefix: Prefix identifying this run, e.g.
        ``"mix_rep1"``.
    :type column_prefix: str
    :param verbose: If True, print what was written.
    :type verbose: bool
    :return: Path of the CSV file.
    :rtype: Path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_fr = len(next(iter(condensate_pop_counts.values())))
    table = {"frame": np.arange(n_fr)}
    for label, counts in condensate_pop_counts.items():
        table[f"{column_prefix}_{label}"] = counts

    _add_columns_to_csv(pd.DataFrame(table), output_path, verbose)
    return output_path


# ══════════════════════════════════════════════════════════════════════
# Condensate membership file (hand-over to the contact analyses)
# ══════════════════════════════════════════════════════════════════════

def _json_default(value: object) -> object:
    """Convert numpy scalars and paths so ``json.dumps`` can store them.

    :param value: Object that ``json`` cannot serialise on its own.
    :type value: object
    :raises TypeError: If ``value`` is not a numpy scalar or a path.
    :return: Plain Python equivalent (int, float, bool or str).
    :rtype: object
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot store {type(value).__name__} in run_info")


def _chain_layout(
    all_atomgroups: List[mda.AtomGroup],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the first bead index and bead count of every chain.

    Together these pin down exactly which beads each chain index refers
    to, so two notebooks can confirm they use the same chain order.

    :param all_atomgroups: One AtomGroup per chain.
    :type all_atomgroups: List[mda.AtomGroup]
    :return: ``(chain_first_bead, chain_n_beads)``: int arrays of length
        ``n_chains``; ``chain_first_bead`` is ``-1`` for an empty chain.
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    first_bead = np.array([ag.indices[0] if ag.n_atoms > 0 else -1
                           for ag in all_atomgroups], dtype=np.int64)
    n_beads = np.array([ag.n_atoms for ag in all_atomgroups],
                       dtype=np.int64)
    return first_bead, n_beads


def save_condensate_membership(
    output_path: Union[str, Path],
    chain_membership: np.ndarray,
    frame_indices: np.ndarray,
    all_atomgroups: List[mda.AtomGroup],
    all_mol_types: np.ndarray,
    all_type_labels: np.ndarray,
    run_info: dict,
    verbose: bool = True,
) -> Path:
    """Save condensate membership for use by the contact analyses.

    Writes a compressed ``.npz`` file (numpy's own format; no pickle)
    with these entries:

    * ``chain_membership`` -- bool ``(n_frames, n_chains)``: True where
      the chain is in the largest cluster
    * ``frame_indices`` -- int ``(n_frames,)``: the trajectory frame
      number of each row, so rows can be matched to frames exactly
    * ``mol_types``, ``type_labels`` -- molecule type and population
      label of each chain (column order)
    * ``chain_first_bead``, ``chain_n_beads`` -- first bead index and
      bead count of each chain, pinning down which beads each column is
    * ``run_info_json`` -- ``run_info`` stored as JSON text

    :param output_path: File to write; should end in ``.npz``. Parent
        folders are created if needed. An existing file is overwritten.
    :type output_path: Union[str, Path]
    :param chain_membership: Membership array from :func:`run_clustering`.
    :type chain_membership: np.ndarray
    :param frame_indices: Trajectory frame number of each row, e.g.
        ``np.arange(len(universe.trajectory))[frame_slice]``.
    :type frame_indices: np.ndarray
    :param all_atomgroups: One AtomGroup per chain, in column order.
    :type all_atomgroups: List[mda.AtomGroup]
    :param all_mol_types: Molecule type of each chain.
    :type all_mol_types: np.ndarray
    :param all_type_labels: Population label of each chain.
    :type all_type_labels: np.ndarray
    :param run_info: Record of how the file was made, e.g. system,
        replicate, temperature, prod/eq, ``bead_cutoff``, unit
        composition and input file names. Values must be plain numbers,
        strings, booleans, None, paths, numpy scalars, or lists/dicts
        of these.
    :type run_info: dict
    :param verbose: If True, print what was written.
    :type verbose: bool
    :raises ValueError: If the shape of ``chain_membership`` does not
        match the number of frames and chains given.
    :return: Path of the written file.
    :rtype: Path
    """
    expected = (len(frame_indices), len(all_atomgroups))
    if chain_membership.shape != expected:
        raise ValueError(f"❌ chain_membership has shape "
                         f"{chain_membership.shape}, expected {expected} "
                         f"(frames, chains)")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    first_bead, n_beads = _chain_layout(all_atomgroups)
    np.savez_compressed(
        output_path,
        chain_membership=chain_membership,
        frame_indices=np.asarray(frame_indices, dtype=np.int64),
        mol_types=np.asarray(all_mol_types, dtype=str),
        type_labels=np.asarray(all_type_labels, dtype=str),
        chain_first_bead=first_bead,
        chain_n_beads=n_beads,
        run_info_json=np.array(json.dumps(run_info,
                                          default=_json_default)),
    )

    if verbose:
        print(f"✅ Saved condensate membership: {output_path}")
        print(f"   {expected[0]} frames × {expected[1]} chains "
              f"(frames {frame_indices[0]}–{frame_indices[-1]})")

    return output_path


def load_condensate_membership(
    membership_path: Union[str, Path],
    frame_indices: np.ndarray,
    all_atomgroups: List[mda.AtomGroup],
    all_mol_types: np.ndarray,
    all_type_labels: np.ndarray,
    verbose: bool = True,
) -> dict:
    """Load a condensate membership file and check it fits this analysis.

    The file must describe **the same frames and the same chains, in the
    same order** as the calling notebook; otherwise membership rows or
    columns would be paired with the wrong frame or molecule. All of
    the following are checked, and every mismatch is reported:

    * trajectory frame numbers
    * molecule type and population label of every chain
    * first bead index and bead count of every chain

    Tip: the contact loop can visit exactly the saved frames with
    ``universe.trajectory[result["frame_indices"]]``.

    :param membership_path: ``.npz`` file written by
        :func:`save_condensate_membership`.
    :type membership_path: Union[str, Path]
    :param frame_indices: Trajectory frame numbers the calling notebook
        will analyse.
    :type frame_indices: np.ndarray
    :param all_atomgroups: The calling notebook's chains, in its order.
    :type all_atomgroups: List[mda.AtomGroup]
    :param all_mol_types: Molecule type of each of those chains.
    :type all_mol_types: np.ndarray
    :param all_type_labels: Population label of each of those chains.
    :type all_type_labels: np.ndarray
    :param verbose: If True, print the stored run record.
    :type verbose: bool
    :raises FileNotFoundError: If ``membership_path`` does not exist.
    :raises ValueError: If frames or chains do not match the file.
    :return: Dictionary with ``"chain_membership"``,
        ``"frame_indices"`` and ``"run_info"`` (the stored record as a
        dict).
    :rtype: dict
    """
    membership_path = Path(membership_path)
    if not membership_path.exists():
        raise FileNotFoundError(f"❌ Membership file not found: "
                                f"{membership_path}")

    with np.load(membership_path, allow_pickle=False) as data:
        saved = {key: data[key] for key in data.files}
    run_info = json.loads(str(saved["run_info_json"]))

    first_bead, n_beads = _chain_layout(all_atomgroups)
    checks = [
        ("frame numbers", saved["frame_indices"], frame_indices),
        ("molecule types", saved["mol_types"], all_mol_types),
        ("population labels", saved["type_labels"], all_type_labels),
        ("chain first beads", saved["chain_first_bead"], first_bead),
        ("chain bead counts", saved["chain_n_beads"], n_beads),
    ]
    problems = [name for name, stored, current in checks
                if not np.array_equal(stored, current)]
    if problems:
        raise ValueError(f"❌ {membership_path.name} does not match this "
                         f"analysis — different {', '.join(problems)}. "
                         f"Check system, replicate, frame window and "
                         f"the .pkl file.")

    if verbose:
        print(f"✅ Loaded {membership_path.name} — frames and chains match")
        for key, value in run_info.items():
            print(f"   {key:<18}: {value}")

    return {
        "chain_membership": saved["chain_membership"],
        "frame_indices": saved["frame_indices"],
        "run_info": run_info,
    }
