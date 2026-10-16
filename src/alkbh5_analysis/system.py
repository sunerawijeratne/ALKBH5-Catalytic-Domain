r"""Load a coarse-grained system and record which beads belong to which chain.

Every analysis (RDF, clustering, contact maps, contact dynamics) starts
from the same question: *which beads make up which molecule?* The
functions here answer it from two inputs:

* the ``.pkl`` topology file written when the simulation box was built
  (chain start indices, lengths, types and sequences), and
* an MDAnalysis ``Universe`` loaded from the ``.psf`` + ``.dcd`` files.

Typical order of use (see ``pipeline/clustering.ipynb``)::

    chain_beg, chain_lengths, chain_types, chain_seqs, metadata = \
        read_pkl_file(pkl_path, type_translation=TYPE_TRANSLATION)
    registry   = build_molecule_registry(chain_types, chain_lengths, chain_seqs)
    atomgroups = chain_selector(universe, chain_beg, chain_lengths, registry)
    all_atomgroups, all_type_labels, all_mol_types = \
        flatten_atomgroups(atomgroups, registry)
    bead_to_unit, n_mapped = build_bead_to_unit(all_atomgroups,
                                                universe.atoms.n_atoms)
"""

import pickle
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import MDAnalysis as mda
import numpy as np

# ══════════════════════════════════════════════════════════════════════
# Reading the topology (.pkl) file
# ══════════════════════════════════════════════════════════════════════

def read_pkl_file(
    pkl_file: Union[str, Path],
    type_translation: Optional[Dict[str, str]] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, list, list, list, dict]:
    """Read chain information from a system ``.pkl`` file.

    Two file formats are supported:

    * old format, 4 elements: ``[chain_beg, chain_lengths, chain_types,
      chain_seqs]``
    * new format, 5 elements: the same plus a ``metadata`` dict.

    If ``type_translation`` is given, the short type codes stored in the
    file (e.g. ``"P"``) are replaced by readable names (e.g.
    ``"protein"``). Codes missing from the dictionary are kept as they
    are and a warning is printed.

    :param pkl_file: Path to the ``.pkl`` file.
    :type pkl_file: Union[str, Path]
    :param type_translation: Optional mapping from type codes in the file
        to internal names, e.g. ``{"P": "protein", "G": "dna",
        "L": "ligand"}``. Defaults to None (no translation).
    :type type_translation: Optional[Dict[str, str]]
    :param verbose: If True, print a short summary of the file contents.
    :type verbose: bool
    :raises FileNotFoundError: If ``pkl_file`` does not exist.
    :raises ValueError: If the four per-chain lists have different
        lengths.
    :return: A 5-tuple ``(chain_beg, chain_lengths, chain_types,
        chain_seqs, metadata)``:

        * ``chain_beg`` -- 0-based index of the first bead of each chain
        * ``chain_lengths`` -- number of beads in each chain
        * ``chain_types`` -- molecule type of each chain (translated if
          ``type_translation`` was given)
        * ``chain_seqs`` -- bead sequence of each chain
        * ``metadata`` -- extra information (empty dict for old files)
    :rtype: Tuple[np.ndarray, list, list, list, dict]
    """
    if not Path(pkl_file).exists():
        raise FileNotFoundError(f"❌ PKL not found: {pkl_file}")

    with open(pkl_file, "rb") as f:
        data = pickle.load(f)

    chain_beg = np.asarray(data[0])
    chain_lengths = data[1]
    chain_types = data[2]
    chain_seqs = data[3]
    metadata = data[4] if len(data) > 4 else {}

    # ── Translate type codes if provided ──────────────────
    if type_translation:
        unrecognized = set(chain_types) - set(type_translation.keys())
        if unrecognized:
            print(f"⚠️  Unrecognized type codes: {unrecognized} "
                  f"— add them to TYPE_TRANSLATION")
        chain_types = [type_translation.get(t, t) for t in chain_types]
        if verbose:
            print(f"ℹ️  Type codes translated: {type_translation}")

    # ── Validate: one entry per chain in every list ───────
    n = len(chain_beg)
    for name, values in [("chain_lengths", chain_lengths),
                         ("chain_types", chain_types),
                         ("chain_seqs", chain_seqs)]:
        if len(values) != n:
            raise ValueError(f"❌ {name} length mismatch "
                             f"({len(values)} entries, expected {n})")

    # ── Report ────────────────────────────────────────────
    if verbose:
        print(f"Chains      : {n}")
        print(f"Composition : {dict(Counter(chain_types))}")
        if metadata.get("source_file"):
            print(f"Source      : {Path(metadata['source_file']).name}")
        if not metadata:
            print("ℹ️  Old pkl format — no metadata available")

    return chain_beg, chain_lengths, chain_types, chain_seqs, metadata


# ══════════════════════════════════════════════════════════════════════
# Grouping chains and selecting their beads
# ══════════════════════════════════════════════════════════════════════

def build_molecule_registry(
    chain_types: list,
    chain_lengths: list,
    chain_seqs: list,
    verbose: bool = True,
) -> Dict[str, dict]:
    """Group chains into populations by molecule type and sequence.

    Two chains belong to the same population when they have the same type
    *and* the same bead sequence. Populations are labelled
    ``"<type>_pop<k>"`` in the order they are first met, e.g.
    ``"protein_pop0"``, ``"dna_pop0"``. A second protein sequence (for
    example a mutant) would become ``"protein_pop1"``.

    Each registry entry has the keys:

    * ``"mol_type"`` -- molecule type, e.g. ``"protein"``
    * ``"indices"`` -- chain indices (positions in the ``.pkl`` lists)
    * ``"lengths"`` -- bead count of each of those chains
    * ``"sequence"`` -- the shared bead sequence
    * ``"uniform_length"`` -- True if all chains have the same length
    * ``"unique_lengths"`` -- set of the distinct lengths
    * ``"n_chains"`` -- number of chains in the population

    :param chain_types: Molecule type of each chain, e.g.
        ``["dna", "protein", ...]``.
    :type chain_types: list
    :param chain_lengths: Number of beads in each chain.
    :type chain_lengths: list
    :param chain_seqs: Bead sequence of each chain.
    :type chain_seqs: list
    :param verbose: If True, print a table of the populations found.
    :type verbose: bool
    :return: Registry dictionary keyed by population label.
    :rtype: Dict[str, dict]
    """
    # ── First pass: assign population labels ─────────────
    pop_labels = {}     # (type, seq) → "protein_pop0" etc.
    type_counter = {}   # type → number of populations seen so far

    for mol_type, seq in zip(chain_types, chain_seqs):
        key = (mol_type, seq)
        if key not in pop_labels:
            count = type_counter.get(mol_type, 0)
            pop_labels[key] = f"{mol_type}_pop{count}"
            type_counter[mol_type] = count + 1

    # ── Second pass: populate registry ───────────────────
    registry = {}

    for i, (mol_type, length, seq) in enumerate(
            zip(chain_types, chain_lengths, chain_seqs)):

        label = pop_labels[(mol_type, seq)]

        if label not in registry:
            registry[label] = {
                "mol_type": mol_type,
                "indices": [],
                "lengths": [],
                "sequence": seq,
            }

        registry[label]["indices"].append(i)
        registry[label]["lengths"].append(length)

    # ── Post-process ──────────────────────────────────────
    for label, data in registry.items():
        unique_lengths = set(data["lengths"])
        data["uniform_length"] = len(unique_lengths) == 1
        data["unique_lengths"] = unique_lengths
        data["n_chains"] = len(data["indices"])

        if not data["uniform_length"]:
            print(f"⚠️  {label} has variable chain lengths: "
                  f"{unique_lengths} — check pkl file")

    # ── Report ────────────────────────────────────────────
    if verbose:
        print()
        print("Molecule registry:")
        print(f"  {'Population':<16} {'Type':<10} {'Chains':>6} "
              f"{'Length':>8}  {'Sequence (first 10 beads)'}")
        print(f"  {'-'*16} {'-'*10} {'-'*6} {'-'*8}  {'-'*24}")

        for label, data in registry.items():
            length_str = (f"{list(data['unique_lengths'])[0]:>8}"
                          if data["uniform_length"]
                          else f"{'variable':>8}")
            seq_preview = (data["sequence"][:10] + "..."
                           if len(data["sequence"]) > 10
                           else data["sequence"])
            print(f"  {label:<16} {data['mol_type']:<10} "
                  f"{data['n_chains']:>6} {length_str}  {seq_preview}")

    return registry


def chain_selector(
    universe: mda.Universe,
    chain_beg: np.ndarray,
    chain_lengths: list,
    registry: Dict[str, dict],
    verbose: bool = True,
) -> Dict[str, List[mda.AtomGroup]]:
    """Build one MDAnalysis AtomGroup per chain, grouped by population.

    Chain ``k`` is the contiguous block of beads
    ``chain_beg[k] : chain_beg[k] + length``, where ``length`` is taken
    from the registry. A warning is printed for every chain whose
    selection is empty or has an unexpected number of beads; this
    usually means the ``.pkl`` file does not match the trajectory.

    :param universe: Universe loaded from the ``.psf`` and ``.dcd``
        files.
    :type universe: mda.Universe
    :param chain_beg: 0-based index of the first bead of each chain.
    :type chain_beg: np.ndarray
    :param chain_lengths: Number of beads per chain. Not used (lengths
        are read from ``registry``); kept so existing calls keep working.
    :type chain_lengths: list
    :param registry: Output of :func:`build_molecule_registry`.
    :type registry: Dict[str, dict]
    :param verbose: If True, print a table of the selections.
    :type verbose: bool
    :return: Dictionary with the same keys as ``registry``; each value is
        a list of AtomGroups, one per chain, e.g.
        ``{"protein_pop0": [ag0, ag1, ...], ...}``.
    :rtype: Dict[str, List[mda.AtomGroup]]
    """
    atomgroups = {}
    n_empty = 0
    n_mismatch = 0

    for label, data in registry.items():
        atomgroups[label] = []

        for chain_idx, expected_length in zip(data["indices"],
                                              data["lengths"]):
            # chain_beg is 0-indexed; end_idx is inclusive
            start_idx = chain_beg[chain_idx]
            end_idx = chain_beg[chain_idx] + expected_length - 1

            ag = universe.atoms[start_idx: end_idx + 1]

            # ── Validate ──────────────────────────────────
            if ag.n_atoms == 0:
                print(f"⚠️  {label} chain {chain_idx}: empty selection "
                      f"(indices {start_idx}:{end_idx})")
                n_empty += 1
            elif ag.n_atoms != expected_length:
                print(f"⚠️  {label} chain {chain_idx}: "
                      f"expected {expected_length} beads, "
                      f"got {ag.n_atoms} "
                      f"(indices {start_idx}:{end_idx})")
                n_mismatch += 1

            atomgroups[label].append(ag)

    # ── Report ────────────────────────────────────────────
    if verbose:
        print("Atom group selection:")
        print(f"  {'Population':<16} {'Chains':>6}  {'Beads/chain':>11}")
        print(f"  {'-'*16} {'-'*6}  {'-'*11}")

        for label, ags in atomgroups.items():
            bead_counts = set(ag.n_atoms for ag in ags if ag.n_atoms > 0)
            beads_str = (f"{list(bead_counts)[0]:>11}"
                         if len(bead_counts) == 1
                         else f"{'variable':>11}")
            print(f"  {label:<16} {len(ags):>6}  {beads_str}")

    if n_empty > 0:
        print(f"\n❌ {n_empty} empty selections — "
              f"check chain_beg indexing in pkl vs universe")
    if n_mismatch > 0:
        print(f"⚠️  {n_mismatch} size mismatches — "
              f"check chain_beg and chain_lengths in pkl")
    if verbose and n_empty == 0 and n_mismatch == 0:
        print("\n✅ All selections valid")

    return atomgroups


def flatten_atomgroups(
    atomgroups: Dict[str, List[mda.AtomGroup]],
    registry: Dict[str, dict],
    verbose: bool = True,
) -> Tuple[List[mda.AtomGroup], np.ndarray, np.ndarray]:
    """Turn the per-population AtomGroups into three parallel arrays.

    Downstream code refers to chains by a single integer, the *unit
    index*. Position ``k`` in all three outputs describes the same chain.
    Chains are ordered population by population (in registry order),
    then by chain index within each population.

    :param atomgroups: Output of :func:`chain_selector`.
    :type atomgroups: Dict[str, List[mda.AtomGroup]]
    :param registry: Output of :func:`build_molecule_registry`.
    :type registry: Dict[str, dict]
    :param verbose: If True, print the number of chains per population.
    :type verbose: bool
    :return: ``(all_atomgroups, all_type_labels, all_mol_types)``:

        * ``all_atomgroups`` -- list of AtomGroups, one per chain
        * ``all_type_labels`` -- population label of each chain, e.g.
          ``"protein_pop0"``
        * ``all_mol_types`` -- molecule type of each chain, e.g.
          ``"protein"``
    :rtype: Tuple[List[mda.AtomGroup], np.ndarray, np.ndarray]
    """
    all_atomgroups = []
    all_type_labels = []
    all_mol_types = []

    for label, ags in atomgroups.items():
        mol_type = registry[label]["mol_type"]

        all_atomgroups.extend(ags)
        all_type_labels.extend([label] * len(ags))
        all_mol_types.extend([mol_type] * len(ags))

    all_type_labels = np.array(all_type_labels)
    all_mol_types = np.array(all_mol_types)

    # ── Report ────────────────────────────────────────────
    if verbose:
        print("\nFlattened molecule array:")
        print(f"  Total chains : {len(all_atomgroups)}")
        print()
        print(f"  {'Population':<16} {'Type':<10} {'Chains':>6}")
        print(f"  {'-'*16} {'-'*10} {'-'*6}")

        for label, count in Counter(all_type_labels).items():
            mol_type = registry[label]["mol_type"]
            print(f"  {label:<16} {mol_type:<10} {count:>6}")

    return all_atomgroups, all_type_labels, all_mol_types


# ══════════════════════════════════════════════════════════════════════
# Trajectory window and bead → chain mapping
# ══════════════════════════════════════════════════════════════════════

def trajectory_slicer(
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    stride: int = 1,
) -> slice:
    """Build the frame window used to index ``universe.trajectory``.

    ``universe.trajectory[trajectory_slicer(0, 2000, 10)]`` visits frames
    0, 10, 20, ..., 1990.

    :param start_frame: First frame to analyse.
    :type start_frame: int
    :param end_frame: Frame to stop *before*; None runs to the last
        frame.
    :type end_frame: Optional[int]
    :param stride: Step between analysed frames (1 = every frame).
    :type stride: int
    :return: Python slice ``slice(start_frame, end_frame, stride)``.
    :rtype: slice
    """
    return slice(start_frame, end_frame, stride)


def build_bead_to_unit(
    all_atomgroups: List[mda.AtomGroup],
    n_beads: int,
) -> Tuple[np.ndarray, np.integer]:
    """Label every bead in the system with the chain (unit) it belongs to.

    Like annotating each well of a plate with its sample ID: afterwards,
    ``bead_to_unit[i]`` tells you which chain bead ``i`` is part of.
    Beads that belong to no chain (e.g. ions, if present) are labelled
    ``-1``.

    :param all_atomgroups: One AtomGroup per chain, from
        :func:`flatten_atomgroups`.
    :type all_atomgroups: List[mda.AtomGroup]
    :param n_beads: Total number of beads in the universe
        (``universe.atoms.n_atoms``).
    :type n_beads: int
    :raises ValueError: If two chains claim the same bead (overlapping
        index ranges in the ``.pkl`` file).
    :return: ``(bead_to_unit, n_mapped)``: an int32 array of length
        ``n_beads`` holding the unit index of each bead (or ``-1``), and
        the number of beads that belong to a chain.
    :rtype: Tuple[np.ndarray, np.integer]
    """
    bead_to_unit = np.full(n_beads, -1, dtype=np.int32)

    for unit_idx, ag in enumerate(all_atomgroups):
        bead_to_unit[ag.indices] = unit_idx

    # If chains overlap, later chains overwrite earlier ones and fewer
    # beads end up mapped than the chains contain in total.
    n_mapped = np.sum(bead_to_unit >= 0)
    if n_mapped != sum(ag.n_atoms for ag in all_atomgroups):
        raise ValueError("❌ Mapped bead count doesn't match atomgroup "
                         "sizes — check for overlapping indices in "
                         "chain_beg")

    return bead_to_unit, n_mapped


def describe_system(
    all_atomgroups: List[mda.AtomGroup],
    all_type_labels: np.ndarray,
    all_mol_types: np.ndarray,
    n_beads: int,
    n_mapped: int,
    verbose: bool = True,
) -> str:
    """Summarise the system composition, e.g. ``"100 protein + 100 ligand"``.

    :param all_atomgroups: One AtomGroup per chain.
    :type all_atomgroups: List[mda.AtomGroup]
    :param all_type_labels: Population label of each chain.
    :type all_type_labels: np.ndarray
    :param all_mol_types: Molecule type of each chain.
    :type all_mol_types: np.ndarray
    :param n_beads: Total number of beads in the universe.
    :type n_beads: int
    :param n_mapped: Number of beads that belong to a chain, from
        :func:`build_bead_to_unit`.
    :type n_mapped: int
    :param verbose: If True, print a table of chains per population.
    :type verbose: bool
    :return: Human-readable composition string.
    :rtype: str
    """
    type_counts = dict(Counter(all_mol_types))
    system_type = " + ".join(f"{count} {mol_type}"
                             for mol_type, count in type_counts.items())

    if verbose:
        print(f"System type      : {system_type}")
        print(f"Total units      : {len(all_atomgroups)}")
        print(f"Total beads      : {n_beads}")
        print(f"Mapped beads     : {n_mapped}")
        print(f"Unmapped beads   : {n_beads - n_mapped} "
              f"(ions, solvent, untracked)")
        print()
        print(f"  {'Population':<16} {'Type':<10} "
              f"{'Chains':>6}  {'Beads/chain':>11}")
        print(f"  {'-'*16} {'-'*10} {'-'*6}  {'-'*11}")

        for label in dict.fromkeys(all_type_labels):
            mask = all_type_labels == label
            mol_type = all_mol_types[mask][0]
            n_chains = np.sum(mask)
            bead_counts = set(all_atomgroups[i].n_atoms
                              for i in np.where(mask)[0])
            beads_str = (str(list(bead_counts)[0])
                         if len(bead_counts) == 1
                         else "variable")
            print(f"  {label:<16} {mol_type:<10} "
                  f"{n_chains:>6}  {beads_str:>11}")

    return system_type
