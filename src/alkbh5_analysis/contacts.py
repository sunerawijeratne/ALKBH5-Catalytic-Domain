"""Inter-chain contacts between molecules in the condensate.

Two analyses use these functions:

* **Contact maps** (``pipeline/contact_maps.ipynb``): how often each
  bead (residue) of one chain touches each bead of another chain,
  averaged over frames. Protein-protein (:func:`compute_protein_contact_map`)
  and whole-unit (:func:`compute_unit_contact_map`) versions.
  
* **Contact dynamics** (``pipeline/contact_dynamics.ipynb``): for each
  pair of chains, a True/False series of whether they touch in each
  frame (:func:`compute_contact_timeseries`,
  :func:`compute_unit_timeseries`), from which contact lifetimes are
  computed downstream.

Only chains in the condensate are considered. Condensate membership
comes from the clustering step (``chain_membership``, loaded from the
``.npz`` file written by ``clustering.save_condensate_membership``).

**Contact definition.** Beads *i* and *j* touch if their distance
(minimum image, periodic boundaries) is at most

.. code-block:: text

    cutoff(i, j) = 1.2 × (σ_i + σ_j) / 2

where σ is the bead diameter from :data:`BEAD_SIGMAS`. Two chains are
in contact in a frame if **any** of their bead pairs touch.

"""

from itertools import combinations
from typing import Dict, List, Tuple

import MDAnalysis as mda
import numpy as np
from MDAnalysis.analysis.distances import distance_array
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════════
# Bead sizes and contact cutoffs
# ══════════════════════════════════════════════════════════════════════

#: Bead diameters σ in Å, keyed by bead name (leading ``_`` removed).
#:
#: * Protein: one-letter amino-acid codes. These match the residue
#:   diameters used by the HPS / CALVADOS family of models (e.g. Tesei &
#:   Lindorff-Larsen, 2023)
#: * Nucleic acid: ``N`` + base letter (``NA``, ``NC``, ``NG``, ``NT``,
#:   ``NU``) -- source to be confirmed.
#: * Ligand: ``AkG`` (α-ketoglutarate bead) -- source to be confirmed.
BEAD_SIGMAS = {
    # Protein
    "R": 6.56, "D": 5.58, "N": 5.68, "E": 5.92, "K": 6.36,
    "H": 6.08, "Q": 6.02, "S": 5.18, "C": 5.48, "G": 4.50,
    "T": 5.62, "A": 5.04, "M": 6.18, "Y": 6.46, "V": 5.86,
    "W": 6.78, "L": 6.18, "I": 6.18, "P": 5.56, "F": 6.36,
    # Nucleic
    "NC": 8.22, "NG": 8.51, "NT": 8.00, "NA": 8.44, "NU": 8.17,
    # Ligand
    "AkG": 6.37
}


def get_sequence_sigmas(atomgroup: mda.AtomGroup) -> np.ndarray:
    """Look up the diameter σ of every bead in one chain.

    Bead names are read from the topology; a leading underscore is
    removed before lookup (e.g. ``"_A"`` → ``"A"``).

    :param atomgroup: One chain.
    :type atomgroup: mda.AtomGroup
    :raises ValueError: If a bead name is not in :data:`BEAD_SIGMAS`.
    :return: σ of each bead in Å, shape ``(n_beads,)``.
    :rtype: np.ndarray
    """
    sigmas = []
    for name in atomgroup.names:
        bead = name.lstrip("_")
        if bead not in BEAD_SIGMAS:
            raise ValueError(f"❌ Unknown bead type '{bead}' — "
                             f"add to BEAD_SIGMAS")
        sigmas.append(BEAD_SIGMAS[bead])
    return np.array(sigmas)


def compute_cutoff_matrix(
    ag1: mda.AtomGroup,
    ag2: mda.AtomGroup,
    scale_factor: float = 1.2,
) -> np.ndarray:
    """Build the bead-pair contact cutoffs between two chains.

    ``cutoff[i, j] = scale_factor * (sigma_i + sigma_j) / 2``

    :param ag1: First chain.
    :type ag1: mda.AtomGroup
    :param ag2: Second chain.
    :type ag2: mda.AtomGroup
    :param scale_factor: Multiplier on the mean bead diameter.
    :type scale_factor: float
    :return: Cutoffs in Å, shape ``(len(ag1), len(ag2))``.
    :rtype: np.ndarray
    """
    sigmas_1 = get_sequence_sigmas(ag1)
    sigmas_2 = get_sequence_sigmas(ag2)
    return scale_factor * (sigmas_1[:, None] + sigmas_2[None, :]) / 2


def cache_chain_indices(
    all_atomgroups: List[mda.AtomGroup],
    chain_indices: np.ndarray,
) -> Dict[int, np.ndarray]:
    """Store the bead indices of selected chains for fast lookup.

    Looking up ``AtomGroup.indices`` inside the frame loop is slow;
    copying them once beforehand avoids repeated attribute lookups.

    :param all_atomgroups: One AtomGroup per chain.
    :type all_atomgroups: List[mda.AtomGroup]
    :param chain_indices: Chain indices to cache, e.g. all protein
        chains.
    :type chain_indices: np.ndarray
    :return: Mapping chain index → array of its bead indices.
    :rtype: Dict[int, np.ndarray]
    """
    return {idx: all_atomgroups[idx].indices.copy()
            for idx in chain_indices}


# ══════════════════════════════════════════════════════════════════════
# Contact dynamics — per-pair contact time series
# ══════════════════════════════════════════════════════════════════════

def compute_contact_timeseries(
    universe: mda.Universe,
    frame_slice: slice,
    chain_membership: np.ndarray,
    protein_indices: np.ndarray,
    protein_cached_indices: Dict[int, np.ndarray],
    cutoff_mat: np.ndarray,
    show_progress: bool = True,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Record, frame by frame, which protein chain pairs are in contact.

    In each frame, every pair of protein chains that are **both in the
    condensate** is checked: the pair is in contact if any bead pair is
    within ``cutoff_mat``. Only inter-chain contacts (i ≠ j) are
    considered, and each pair once (i < j).

    A pair's time series is created the first time both chains are in
    the condensate; pairs that never share the condensate are not
    stored, which saves memory. Frames where a stored pair is not
    co-present stay False.

    :param universe: Universe loaded from the ``.psf`` and ``.dcd``
        files.
    :type universe: mda.Universe
    :param frame_slice: Frames to analyse; must be the frames that
        ``chain_membership`` was computed for.
    :type frame_slice: slice
    :param chain_membership: Condensate membership, shape
        ``(n_frames, n_chains)``.
    :type chain_membership: np.ndarray
    :param protein_indices: Chain indices of the protein chains.
    :type protein_indices: np.ndarray
    :param protein_cached_indices: Bead indices per protein chain, from
        :func:`cache_chain_indices`.
    :type protein_cached_indices: Dict[int, np.ndarray]
    :param cutoff_mat: Protein-protein bead cutoffs, from
        :func:`compute_cutoff_matrix`.
    :type cutoff_mat: np.ndarray
    :param show_progress: If True, show a tqdm progress bar.
    :type show_progress: bool
    :return: Mapping ``(i, j)`` → bool array ``(n_frames,)``; True where
        chains i and j are in contact.
    :rtype: Dict[Tuple[int, int], np.ndarray]
    """
    n_frames = len(universe.trajectory[frame_slice])

    # Pre-allocated distance matrix, reused for every pair
    dist_matrix = np.empty(cutoff_mat.shape, dtype=np.float64)

    contact_timeseries = {}

    for frame_count, ts in enumerate(tqdm(
            universe.trajectory[frame_slice],
            desc="Contact timeseries",
            total=n_frames,
            disable=not show_progress)):

        pos = universe.atoms.positions
        in_condensate = chain_membership[frame_count]

        # ── Condensate protein chains this frame ──────────
        condensate_protein_idx = protein_indices[
            in_condensate[protein_indices]]

        if len(condensate_protein_idx) < 2:
            continue

        # ── All unique inter-chain pairs (i < j) ──────────
        for i, j in combinations(condensate_protein_idx, 2):

            # First time this pair co-occurs in the condensate
            if (i, j) not in contact_timeseries:
                contact_timeseries[(i, j)] = np.zeros(
                    n_frames, dtype=bool)

            pos_i = pos[protein_cached_indices[i]]
            pos_j = pos[protein_cached_indices[j]]

            # PBC-corrected pairwise distances
            distance_array(pos_i, pos_j,
                           box=universe.dimensions,
                           result=dist_matrix)

            # Any bead pair within cutoff → chains in contact
            contact_timeseries[(i, j)][frame_count] = np.any(
                dist_matrix <= cutoff_mat)

    return contact_timeseries


def setup_unit_contacts(
    system: str,
    all_atomgroups: List[mda.AtomGroup],
    all_mol_types: np.ndarray,
    registry: Dict[str, dict],
    protein_indices: np.ndarray,
    protein_length: int,
    cutoff_mat: np.ndarray,
    verbose: bool = True,
) -> dict:
    """Prepare unit-wise contact detection (protein + ligand + DNA).

    A *unit* is the complex associated with each protein chain:

    * ``"apo"`` / ``"apo_*"`` -- protein only (228 beads); the unit
      contacts are then the protein-protein contacts
    * ``"holo"`` -- protein (228) + ligand (1) = 229 beads
    * ``"holo_wDNA"`` -- protein (228) + ligand (1) + DNA (5) = 234 beads

    Within a unit, beads are ordered ``[protein | ligand | DNA]``; the
    unit cutoff matrix is assembled block by block in that order, and
    :func:`compute_unit_timeseries` concatenates positions the same way.
    Unit ``k`` is formed by the ``k``-th protein, ``k``-th ligand and
    ``k``-th DNA chain.

    Returned keys: ``"n_unit"`` (beads per unit), ``"unit_cutoff"``
    (``(n_unit, n_unit)`` cutoffs), and ``"ligand_indices"``,
    ``"ligand_cached_indices"``, ``"dna_indices"``,
    ``"dna_cached_indices"`` (None where not present).

    :param system: System name; selects the unit composition as above.
    :type system: str
    :param all_atomgroups: One AtomGroup per chain.
    :type all_atomgroups: List[mda.AtomGroup]
    :param all_mol_types: Molecule type of each chain.
    :type all_mol_types: np.ndarray
    :param registry: Molecule registry from
        ``system.build_molecule_registry``.
    :type registry: Dict[str, dict]
    :param protein_indices: Chain indices of the protein chains.
    :type protein_indices: np.ndarray
    :param protein_length: Beads per protein chain.
    :type protein_length: int
    :param cutoff_mat: Protein-protein bead cutoffs.
    :type cutoff_mat: np.ndarray
    :param verbose: If True, print the unit composition.
    :type verbose: bool
    :raises ValueError: If ``system`` is not apo, holo or holo_wDNA.
    :return: Dictionary described above.
    :rtype: dict
    """
    setup = {"ligand_indices": None, "ligand_cached_indices": None,
             "dna_indices": None, "dna_cached_indices": None}

    if system == "apo" or system.startswith("apo_"):
        # ── Apo: unit = protein only ──────────────────────
        setup["n_unit"] = protein_length
        setup["unit_cutoff"] = cutoff_mat

        if verbose:
            print("Unit composition : protein only")
            print(f"  Protein        : {protein_length} beads")
            print(f"  Total per unit : {protein_length} beads")
            print()
            print("→ unit_timeseries will be assigned from")
            print("  contact_timeseries (Block 22C)")
            print()
            print(f"Unit cutoff matrix : {cutoff_mat.shape}")
            print("✅ Setup complete")
        return setup

    if system not in ("holo", "holo_wDNA"):
        raise ValueError(f"❌ Unknown system '{system}' — unit setup "
                         f"is defined for apo*, holo and holo_wDNA")

    # ── Holo / Holo_wDNA: unit includes ligand (+ DNA) ────

    # Ligand chain indices
    ligand_indices = np.where(all_mol_types == "ligand")[0]
    ligand_length = registry["ligand_pop0"]["lengths"][0]
    setup["ligand_indices"] = ligand_indices
    setup["ligand_cached_indices"] = cache_chain_indices(all_atomgroups,
                                                         ligand_indices)

    if system == "holo_wDNA":
        # DNA chain indices
        dna_indices = np.where(all_mol_types == "dna")[0]
        dna_length = registry["dna_pop0"]["lengths"][0]
        setup["dna_indices"] = dna_indices
        setup["dna_cached_indices"] = cache_chain_indices(all_atomgroups,
                                                          dna_indices)

    # ── Cutoff blocks from one sample chain of each type ──
    sample_prot_ag = all_atomgroups[protein_indices[0]]
    sample_lig_ag = all_atomgroups[ligand_indices[0]]

    cutoff_prot_prot = compute_cutoff_matrix(
        sample_prot_ag, sample_prot_ag)   # (228×228)
    cutoff_lig_prot = compute_cutoff_matrix(
        sample_lig_ag, sample_prot_ag)    # (1×228)
    cutoff_lig_lig = compute_cutoff_matrix(
        sample_lig_ag, sample_lig_ag)     # (1×1)

    if system == "holo_wDNA":
        sample_dna_ag = all_atomgroups[dna_indices[0]]
        cutoff_dna_prot = compute_cutoff_matrix(
            sample_dna_ag, sample_prot_ag)  # (5×228)
        cutoff_dna_lig = compute_cutoff_matrix(
            sample_dna_ag, sample_lig_ag)   # (5×1)
        cutoff_dna_dna = compute_cutoff_matrix(
            sample_dna_ag, sample_dna_ag)   # (5×5)

    # ── Full unit-unit cutoff matrix ──────────────────────
    # Bead order within unit: [protein | ligand | DNA]
    # This order must match the position concatenation in
    # compute_unit_timeseries
    if system == "holo":
        np_ = protein_length   # 228
        nl = ligand_length     # 1
        n_unit = np_ + nl      # 229
        unit_cutoff = np.zeros((n_unit, n_unit))

        unit_cutoff[:np_, :np_] = cutoff_prot_prot   # protein-protein
        unit_cutoff[np_:, :np_] = cutoff_lig_prot    # ligand-protein
        unit_cutoff[:np_, np_:] = cutoff_lig_prot.T  # protein-ligand
        unit_cutoff[np_:, np_:] = cutoff_lig_lig     # ligand-ligand

    else:   # holo_wDNA
        np_ = protein_length   # 228
        nl = ligand_length     # 1
        nd = dna_length        # 5
        n_unit = np_ + nl + nd  # 234
        unit_cutoff = np.zeros((n_unit, n_unit))

        # protein-protein
        unit_cutoff[:np_, :np_] = cutoff_prot_prot
        # ligand-protein / protein-ligand
        unit_cutoff[np_:np_+nl, :np_] = cutoff_lig_prot
        unit_cutoff[:np_, np_:np_+nl] = cutoff_lig_prot.T
        # ligand-ligand
        unit_cutoff[np_:np_+nl, np_:np_+nl] = cutoff_lig_lig
        # dna-protein / protein-dna
        unit_cutoff[np_+nl:, :np_] = cutoff_dna_prot
        unit_cutoff[:np_, np_+nl:] = cutoff_dna_prot.T
        # dna-ligand / ligand-dna
        unit_cutoff[np_+nl:, np_:np_+nl] = cutoff_dna_lig
        unit_cutoff[np_:np_+nl, np_+nl:] = cutoff_dna_lig.T
        # dna-dna
        unit_cutoff[np_+nl:, np_+nl:] = cutoff_dna_dna

    setup["n_unit"] = n_unit
    setup["unit_cutoff"] = unit_cutoff

    if verbose:
        print("Unit composition   :")
        print(f"  Protein          : {protein_length} beads")
        print(f"  Ligand           : {ligand_length} beads")
        if system == "holo_wDNA":
            print(f"  DNA              : {dna_length} beads")
        print(f"  Total per unit   : {n_unit} beads")
        print()
        print(f"Unit cutoff matrix : {unit_cutoff.shape}")
        print(f"Cutoff range       : "
              f"{unit_cutoff[unit_cutoff > 0].min():.2f} – "
              f"{unit_cutoff.max():.2f} Å")
        print()
        print("✅ Setup complete")

    return setup


def compute_unit_timeseries(
    universe: mda.Universe,
    frame_slice: slice,
    chain_membership: np.ndarray,
    system: str,
    protein_indices: np.ndarray,
    protein_cached_indices: Dict[int, np.ndarray],
    contact_timeseries: Dict[Tuple[int, int], np.ndarray],
    unit_setup: dict,
    show_progress: bool = True,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Record, frame by frame, which unit pairs are in contact.

    Same as :func:`compute_contact_timeseries`, but each chain is
    replaced by its whole unit (protein + ligand + DNA, depending on the
    system). A unit is in the condensate if its protein chain is. Pairs
    are keyed by the **protein** chain indices, consistent with
    ``contact_timeseries`` and ``chain_membership``.

    For apo systems the unit is the protein alone, so
    ``contact_timeseries`` is returned unchanged (the same object).

    :param universe: Universe loaded from the ``.psf`` and ``.dcd``
        files.
    :type universe: mda.Universe
    :param frame_slice: Frames to analyse; must be the frames that
        ``chain_membership`` was computed for.
    :type frame_slice: slice
    :param chain_membership: Condensate membership, shape
        ``(n_frames, n_chains)``.
    :type chain_membership: np.ndarray
    :param system: System name (``"apo*"``, ``"holo"``, ``"holo_wDNA"``).
    :type system: str
    :param protein_indices: Chain indices of the protein chains.
    :type protein_indices: np.ndarray
    :param protein_cached_indices: Bead indices per protein chain.
    :type protein_cached_indices: Dict[int, np.ndarray]
    :param contact_timeseries: Protein-protein result from
        :func:`compute_contact_timeseries` (returned as is for apo).
    :type contact_timeseries: Dict[Tuple[int, int], np.ndarray]
    :param unit_setup: Output of :func:`setup_unit_contacts`.
    :type unit_setup: dict
    :param show_progress: If True, show a tqdm progress bar.
    :type show_progress: bool
    :return: Mapping ``(p_i, p_j)`` → bool array ``(n_frames,)``; True
        where the units of protein chains p_i and p_j are in contact.
    :rtype: Dict[Tuple[int, int], np.ndarray]
    """
    if system == "apo" or system.startswith("apo_"):
        # Unit = protein only → identical to contact_timeseries
        return contact_timeseries

    n_frames = len(universe.trajectory[frame_slice])
    n_unit = unit_setup["n_unit"]
    unit_cutoff = unit_setup["unit_cutoff"]
    ligand_indices = unit_setup["ligand_indices"]
    ligand_cached_indices = unit_setup["ligand_cached_indices"]
    dna_indices = unit_setup["dna_indices"]
    dna_cached_indices = unit_setup["dna_cached_indices"]

    # Pre-allocated distance matrix, reused for every pair
    dist_matrix_unit = np.empty((n_unit, n_unit), dtype=np.float64)

    unit_timeseries = {}

    for frame_count, ts in enumerate(tqdm(
            universe.trajectory[frame_slice],
            desc="Unit timeseries",
            total=n_frames,
            disable=not show_progress)):

        pos = universe.atoms.positions
        in_condensate = chain_membership[frame_count]

        # ── Condensate protein chains this frame ──────────
        # Unit membership is determined by the protein chain
        condensate_protein_idx = protein_indices[
            in_condensate[protein_indices]]

        if len(condensate_protein_idx) < 2:
            continue

        # ── All unique unit pairs ─────────────────────────
        for p_i, p_j in combinations(condensate_protein_idx, 2):

            # Unit index k = position of the protein in protein_indices
            k_i = np.where(protein_indices == p_i)[0][0]
            k_j = np.where(protein_indices == p_j)[0][0]

            pair = (p_i, p_j)
            if pair not in unit_timeseries:
                unit_timeseries[pair] = np.zeros(n_frames, dtype=bool)

            # ── Unit i bead positions: [protein | ligand | DNA] ──
            # Must match the unit_cutoff block structure
            pos_i = pos[protein_cached_indices[p_i]]
            if system in ["holo", "holo_wDNA"]:
                pos_i = np.concatenate([
                    pos_i,
                    pos[ligand_cached_indices[ligand_indices[k_i]]]])
            if system == "holo_wDNA":
                pos_i = np.concatenate([
                    pos_i,
                    pos[dna_cached_indices[dna_indices[k_i]]]])

            # ── Unit j bead positions ─────────────────────
            pos_j = pos[protein_cached_indices[p_j]]
            if system in ["holo", "holo_wDNA"]:
                pos_j = np.concatenate([
                    pos_j,
                    pos[ligand_cached_indices[ligand_indices[k_j]]]])
            if system == "holo_wDNA":
                pos_j = np.concatenate([
                    pos_j,
                    pos[dna_cached_indices[dna_indices[k_j]]]])

            # PBC-corrected distance matrix (n_unit × n_unit)
            distance_array(pos_i, pos_j,
                           box=universe.dimensions,
                           result=dist_matrix_unit)

            # Any bead pair within cutoff → units in contact
            unit_timeseries[pair][frame_count] = np.any(
                dist_matrix_unit <= unit_cutoff)

    return unit_timeseries


# ══════════════════════════════════════════════════════════════════════
# Contact maps — time-averaged bead-bead contact frequencies
# ══════════════════════════════════════════════════════════════════════

def compute_protein_contact_map(
    universe: mda.Universe,
    frame_slice: slice,
    chain_membership: np.ndarray,
    protein_indices: np.ndarray,
    protein_cached_indices: Dict[int, np.ndarray],
    cutoff_mat: np.ndarray,
    show_progress: bool = True,
) -> dict:
    """Compute the time-averaged inter-chain residue contact map.

    Per frame: take the protein chains in the condensate, form all
    unique inter-chain pairs, mark every residue pair within
    ``cutoff_mat`` and add these marks to a running total. The total is
    divided by the number of frames that had at least one pair, giving
    the mean number of chain pairs showing each residue contact per
    frame, then symmetrised.

    Returned keys:

    * ``"contact_map_raw"`` -- summed contacts
    * ``"contact_map_normalized"`` -- per-frame, symmetrised map
    * ``"n_frames_counted"`` -- frames with at least one pair
    * ``"total_pair_frames"`` -- chain-pair observations (diagnostic)

    :param universe: Universe loaded from the ``.psf`` and ``.dcd``
        files.
    :type universe: mda.Universe
    :param frame_slice: Frames to analyse; must be the frames that
        ``chain_membership`` was computed for.
    :type frame_slice: slice
    :param chain_membership: Condensate membership, shape
        ``(n_frames, n_chains)``.
    :type chain_membership: np.ndarray
    :param protein_indices: Chain indices of the protein chains.
    :type protein_indices: np.ndarray
    :param protein_cached_indices: Bead indices per protein chain.
    :type protein_cached_indices: Dict[int, np.ndarray]
    :param cutoff_mat: Protein-protein bead cutoffs.
    :type cutoff_mat: np.ndarray
    :param show_progress: If True, show a tqdm progress bar.
    :type show_progress: bool
    :raises RuntimeError: If no frame had two condensate protein chains.
    :return: Dictionary described above.
    :rtype: dict
    """
    n_frames = len(universe.trajectory[frame_slice])

    contact_map_raw = np.zeros(cutoff_mat.shape, dtype=np.float64)
    dist_matrix = np.empty(cutoff_mat.shape, dtype=np.float64)
    n_frames_counted = 0      # frames with at least one pair
    total_pair_frames = 0     # diagnostic only

    for frame_count, ts in enumerate(tqdm(
            universe.trajectory[frame_slice],
            desc="Contact map",
            total=n_frames,
            disable=not show_progress)):

        # ── Step 1 — condensate protein chains this frame ─
        in_condensate = chain_membership[frame_count]
        condensate_protein_idx = protein_indices[
            in_condensate[protein_indices]
        ]

        # ── Step 2 — all unique inter-chain pairs ─────────
        pair_list = list(combinations(condensate_protein_idx, 2))

        if len(pair_list) == 0:
            continue

        total_pair_frames += len(pair_list)
        n_frames_counted += 1

        # ── Step 3-4 — distances and contacts ─────────────
        pos = universe.atoms.positions

        for i, j in pair_list:
            pos_i = pos[protein_cached_indices[i]]
            pos_j = pos[protein_cached_indices[j]]

            distance_array(pos_i, pos_j,
                           box=universe.dimensions,
                           result=dist_matrix)

            # Binarize and accumulate
            contact_map_raw += (dist_matrix <= cutoff_mat)

    if n_frames_counted == 0:
        raise RuntimeError("❌ No frames processed — "
                           "check chain_membership and protein_mask")

    # ── Normalize by frames, then symmetrize ──────────────
    contact_map_normalized = contact_map_raw / n_frames_counted
    contact_map_normalized = (contact_map_normalized +
                              contact_map_normalized.T) / 2

    return {
        "contact_map_raw": contact_map_raw,
        "contact_map_normalized": contact_map_normalized,
        "n_frames_counted": n_frames_counted,
        "total_pair_frames": total_pair_frames,
    }


def build_unit_layout(
    unit_mol_types: List[str],
    all_atomgroups: List[mda.AtomGroup],
    all_mol_types: np.ndarray,
    registry: Dict[str, dict],
    verbose: bool = True,
) -> dict:
    """Describe the bead layout of one unit for the unit contact map.

    The unit is built from one chain of each type in ``unit_mol_types``,
    concatenated **in that order** (e.g. ``["dna", "protein",
    "ligand"]`` → DNA beads 0-4, protein 5-232, ligand 233). Complex
    ``k`` is formed by the ``k``-th chain of each type.

    Returned keys:

    * ``"type_indices"`` -- molecule type → chain indices of that type
    * ``"unit_length"`` -- beads per unit
    * ``"block_slices"`` -- molecule type → slice of its beads in the
      unit
    * ``"n_complexes"`` -- number of units
    * ``"cached_indices"`` -- molecule type → {chain index: bead indices}
    * ``"unit_cutoff_mat"`` -- ``(unit_length, unit_length)`` cutoffs,
      ``1.2 × (σ_i + σ_j) / 2``

    :param unit_mol_types: Molecule types in one unit, in bead order.
    :type unit_mol_types: List[str]
    :param all_atomgroups: One AtomGroup per chain.
    :type all_atomgroups: List[mda.AtomGroup]
    :param all_mol_types: Molecule type of each chain.
    :type all_mol_types: np.ndarray
    :param registry: Molecule registry from
        ``system.build_molecule_registry``.
    :type registry: Dict[str, dict]
    :param verbose: If True, print the layout.
    :type verbose: bool
    :return: Dictionary described above.
    :rtype: dict
    """
    # ── Indices of each molecule type in all_atomgroups ───
    # Preserves trajectory order within each type
    type_indices = {
        mol_type: np.where(all_mol_types == mol_type)[0]
        for mol_type in unit_mol_types
    }

    # ── Unit length = sum of all chain lengths in one unit ─
    unit_length = sum(
        registry[f"{mol_type}_pop0"]["lengths"][0]
        for mol_type in unit_mol_types
    )

    # ── Block slices — where each mol type sits in the unit ─
    block_slices = {}
    cursor = 0
    for mol_type in unit_mol_types:
        mol_len = registry[f"{mol_type}_pop0"]["lengths"][0]
        block_slices[mol_type] = slice(cursor, cursor + mol_len)
        cursor += mol_len

    # ── Number of units = n copies of the complex ─────────
    # All mol types have equal chain count in this system
    n_complexes = len(type_indices[unit_mol_types[0]])

    # ── Cache atom indices per molecule type ──────────────
    cached_indices = {
        mol_type: cache_chain_indices(all_atomgroups,
                                      type_indices[mol_type])
        for mol_type in unit_mol_types
    }

    # ── Unit-wise cutoff matrix ───────────────────────────
    # Representative unit: one chain of each type, in unit order
    sample_unit_ags = [
        all_atomgroups[type_indices[mol_type][0]]
        for mol_type in unit_mol_types
    ]
    sample_sigmas = np.concatenate([
        get_sequence_sigmas(ag) for ag in sample_unit_ags
    ])
    unit_cutoff_mat = 1.2 * (
        sample_sigmas[:, None] + sample_sigmas[None, :]
    ) / 2

    if verbose:
        print(f"Unit composition    : {unit_mol_types}")
        print(f"Unit length         : {unit_length} beads")
        print(f"N complexes         : {n_complexes}")
        print(f"Unit map shape      : ({unit_length}, {unit_length})")
        print(f"Unit cutoff range   : {unit_cutoff_mat.min():.2f} – "
              f"{unit_cutoff_mat.max():.2f} Å")
        print()
        print("Block slices:")
        for mol_type, sl in block_slices.items():
            print(f"  {mol_type:<10} : beads {sl.start} – {sl.stop - 1}")

    return {
        "type_indices": type_indices,
        "unit_length": unit_length,
        "block_slices": block_slices,
        "n_complexes": n_complexes,
        "cached_indices": cached_indices,
        "unit_cutoff_mat": unit_cutoff_mat,
    }


def compute_unit_contact_map(
    universe: mda.Universe,
    frame_slice: slice,
    chain_membership: np.ndarray,
    unit_mol_types: List[str],
    unit_layout: dict,
    show_progress: bool = True,
) -> dict:
    """Compute the time-averaged contact map between whole units.

    Same procedure as :func:`compute_protein_contact_map`, but on units
    (e.g. DNA + protein + ligand). A unit is in the condensate if its
    protein chain is. Two normalisations are returned:

    * ``"unit_map_per_frame"`` -- summed contacts / frames counted
      (mean number of unit pairs showing the contact per frame)
    * ``"unit_map_per_pair"`` -- per-frame map / mean unit pairs per
      frame (contact probability per unit pair)

    Both are symmetrised. Also returned: ``"unit_map_raw"``,
    ``"n_unit_frames"`` (frames with at least one pair),
    ``"total_unit_pairs"`` and ``"mean_unit_pairs_per_frame"``.

    :param universe: Universe loaded from the ``.psf`` and ``.dcd``
        files.
    :type universe: mda.Universe
    :param frame_slice: Frames to analyse; must be the frames that
        ``chain_membership`` was computed for.
    :type frame_slice: slice
    :param chain_membership: Condensate membership, shape
        ``(n_frames, n_chains)``.
    :type chain_membership: np.ndarray
    :param unit_mol_types: Molecule types in one unit, in bead order
        (must include ``"protein"``).
    :type unit_mol_types: List[str]
    :param unit_layout: Output of :func:`build_unit_layout`.
    :type unit_layout: dict
    :param show_progress: If True, show a tqdm progress bar.
    :type show_progress: bool
    :raises RuntimeError: If no frame had two condensate units.
    :return: Dictionary described above.
    :rtype: dict
    """
    n_frames = len(universe.trajectory[frame_slice])
    type_indices = unit_layout["type_indices"]
    cached_indices = unit_layout["cached_indices"]
    unit_length = unit_layout["unit_length"]
    unit_cutoff_mat = unit_layout["unit_cutoff_mat"]

    unit_map_raw = np.zeros((unit_length, unit_length), dtype=np.float64)
    unit_dist_matrix = np.empty((unit_length, unit_length),
                                dtype=np.float64)
    n_unit_frames = 0
    total_unit_pairs = 0    # pair-frame observations, for per-pair map

    # complex k = type_indices[mol_type][k] for each mol_type
    complex_indices = np.arange(unit_layout["n_complexes"])

    for frame_count, ts in enumerate(tqdm(
            universe.trajectory[frame_slice],
            desc="Unit contact map",
            total=n_frames,
            disable=not show_progress)):

        pos = universe.atoms.positions

        # ── Step 1 — condensate units this frame ──────────
        # A unit is in the condensate if its protein chain is
        protein_in_condensate = chain_membership[frame_count][
            type_indices["protein"]
        ]
        condensate_complex_idx = complex_indices[protein_in_condensate]

        # ── Step 2 — all unique inter-unit pairs ──────────
        pair_list = list(combinations(condensate_complex_idx, 2))

        if len(pair_list) == 0:
            continue

        n_unit_frames += 1
        total_unit_pairs += len(pair_list)

        # ── Step 3-5 — distances and contacts ─────────────
        for k, l in pair_list:  # noqa: E741

            # Bead positions of units k and l, in unit order
            pos_k = np.concatenate([
                pos[cached_indices[mol_type][type_indices[mol_type][k]]]
                for mol_type in unit_mol_types
            ])
            pos_l = np.concatenate([
                pos[cached_indices[mol_type][type_indices[mol_type][l]]]
                for mol_type in unit_mol_types
            ])

            distance_array(pos_k, pos_l,
                           box=universe.dimensions,
                           result=unit_dist_matrix)

            # Binarize and accumulate
            unit_map_raw += (unit_dist_matrix <= unit_cutoff_mat)

    if n_unit_frames == 0:
        raise RuntimeError("❌ No frames processed — "
                           "check chain_membership and type_indices")

    # ── Normalize by n_frames → per_frame map ─────────────
    unit_map_per_frame = unit_map_raw / n_unit_frames
    unit_map_per_frame = (unit_map_per_frame +
                          unit_map_per_frame.T) / 2

    # ── Normalize by mean pairs per frame → per_pair map ──
    mean_unit_pairs_per_frame = total_unit_pairs / n_unit_frames
    unit_map_per_pair = unit_map_per_frame / mean_unit_pairs_per_frame
    unit_map_per_pair = (unit_map_per_pair +
                         unit_map_per_pair.T) / 2

    return {
        "unit_map_raw": unit_map_raw,
        "unit_map_per_frame": unit_map_per_frame,
        "unit_map_per_pair": unit_map_per_pair,
        "n_unit_frames": n_unit_frames,
        "total_unit_pairs": total_unit_pairs,
        "mean_unit_pairs_per_frame": mean_unit_pairs_per_frame,
    }


# ══════════════════════════════════════════════════════════════════════
# Coarse-graining contact maps to domains
# ══════════════════════════════════════════════════════════════════════

def build_unit_region_bounds(
    unit_mol_types: List[str],
    block_slices: Dict[str, slice],
    domains: List[tuple],
    verbose: bool = True,
) -> Tuple[List[Tuple[int, int]], List[str]]:
    """Map domain boundaries onto the bead layout of one unit.

    Protein domains (defined in protein sequence positions) are shifted
    by the protein's offset within the unit; DNA and ligand each become
    one region, labelled ``"DNA"`` and ``"AKG"``.

    :param unit_mol_types: Molecule types in one unit, in bead order.
    :type unit_mol_types: List[str]
    :param block_slices: Molecule type → slice of its beads in the unit,
        from :func:`build_unit_layout`.
    :type block_slices: Dict[str, slice]
    :param domains: Protein domains as ``(start, end, color, label)``
        tuples, 0-based and end-exclusive.
    :type domains: List[tuple]
    :param verbose: If True, print the regions.
    :type verbose: bool
    :return: ``(unit_region_bounds, unit_domain_labels)``: the
        ``(start, end)`` bead range and the label of every region.
    :rtype: Tuple[List[Tuple[int, int]], List[str]]
    """
    protein_offset = block_slices["protein"].start
    unit_region_bounds = []
    unit_domain_labels = []

    for mol_type in unit_mol_types:
        sl = block_slices[mol_type]
        if mol_type == "protein":
            for (start, end, color, label) in domains:
                unit_region_bounds.append(
                    (start + protein_offset,
                     end + protein_offset)
                )
                unit_domain_labels.append(label)
        elif mol_type == "dna":
            unit_region_bounds.append((sl.start, sl.stop))
            unit_domain_labels.append("DNA")
        elif mol_type == "ligand":
            unit_region_bounds.append((sl.start, sl.stop))
            unit_domain_labels.append("AKG")

    if verbose:
        print(f"Unit region bounds ({len(unit_region_bounds)} domains):")
        for i, ((s, e), lbl) in enumerate(
                zip(unit_region_bounds, unit_domain_labels)):
            print(f"  {i:>2} : beads {s:>3} – {e:>3}  {lbl}")

    return unit_region_bounds, unit_domain_labels


def cg_contact_matrix(
    region_bounds: list,
    contact_map: np.ndarray,
    method: str = "mean",
) -> np.ndarray:
    """Coarse-grain a residue-level contact map to domain level.

    For each pair of domains (i, j), the corresponding block of the
    residue-level map is reduced to a single value. Always operates on
    raw (non-log) contact maps; log transformation and shifting are
    applied after coarse-graining if needed.

    :param region_bounds: ``(start, end)`` tuples, 0-based and
        end-exclusive; must cover all residues in the contact map.
    :type region_bounds: list
    :param contact_map: Residue-level contact map, shape
        ``(n_residues, n_residues)``.
    :type contact_map: np.ndarray
    :param method: ``"mean"`` (average contact frequency; comparable
        across domains of different sizes; default) or ``"sum"`` (total
        frequency; larger domains get proportionally higher values).
    :type method: str
    :raises ValueError: If ``method`` is not ``"mean"`` or ``"sum"``.
    :return: Domain-level contact map, shape ``(n_regions, n_regions)``.
    :rtype: np.ndarray
    """
    n_regions = len(region_bounds)
    coarse_matrix = np.zeros((n_regions, n_regions), dtype=np.float64)

    for i, (start_i, end_i) in enumerate(region_bounds):
        for j, (start_j, end_j) in enumerate(region_bounds):
            block = contact_map[start_i:end_i, start_j:end_j]
            if method == "mean":
                coarse_matrix[i, j] = np.mean(block)
            elif method == "sum":
                coarse_matrix[i, j] = np.sum(block)
            else:
                raise ValueError(
                    f"❌ Unknown method '{method}' — use 'mean' or 'sum'."
                )

    return coarse_matrix
