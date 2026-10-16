"""
utils.py

Loading functions for ALKBH5 contact analysis .pkl files.

Three-tier loading pattern:
    load_contact_timeseries()      -> one system, one temperature (all reps)
    load_all_contact_timeseries()  -> all systems, one temperature
    load_all_data()                -> all systems, all temperatures
"""

import pickle
from pathlib import Path

import numpy as np


def load_contact_timeseries(base_path: Path,
                             system: str,
                             temp: str) -> dict:
    """
    Load all replicates of contact timeseries for a
    given system and temperature.

    Parameters
    ----------
    param base_path : Path
        Directory where pkl files are stored
    system    : str
        e.g. "apo", "holo", "holo_wDNA"
    temp      : str
        e.g. "400" (no K suffix)

    Returns
    -------
    replicates : dict
        {
            "rep1" : {
                "contact_timeseries" : dict
                "unit_timeseries"    : dict
                "chain_membership"   : np.array
                "metadata"           : dict
            },
            "rep2" : {...},
            "rep3" : {...}
        }
    """
    base_path = Path(base_path)

    # ── Find all matching files ───────────────────────────
    pattern = (f"contact_timeseries_"
               f"{system}_rep*_{temp}.pkl")
    files = sorted(base_path.glob(pattern))

    if len(files) == 0:
        raise FileNotFoundError(
            f"❌ No files found matching: {pattern}\n"
            f"   in directory: {base_path}")

    # ── Load each replicate ───────────────────────────────
    replicates = {}

    for filepath in files:

        # ── Extract rep label ─────────────────────────────
        # e.g. contact_timeseries_apo_rep1_400.pkl → rep1
        stem = filepath.stem
        rep_part = [p for p in stem.split("_")
                    if p.startswith("rep")][0]

        with open(filepath, "rb") as f:
            data = pickle.load(f)

        replicates[rep_part] = data

        print(f"✅ Loaded : {filepath.name}")
        print(f"   System           : "
              f"{data['metadata']['system']}")
        print(f"   Replicate        : "
              f"{data['metadata']['replicate']}")
        print(f"   Temp             : "
              f"{data['metadata']['temp']}")
        print(f"   PP pairs         : "
              f"{len(data['contact_timeseries']):,}")
        print(f"   Unit pairs       : "
              f"{len(data['unit_timeseries']):,}")
        print(f"   Frames           : "
              f"{data['metadata']['n_frames']}")
        print(f"   Frame duration   : "
              f"{data['metadata']['frame_duration_ns']:.4f} ns")
        print(f"   Total time       : "
              f"{data['metadata']['total_time_ns']:.1f} ns")
        print(f"   Unit composition : "
              f"{data['metadata']['unit_composition']}")
        print()

    print(f"Loaded {len(replicates)} replicates "
          f"for {system} at {temp}")
    return replicates


def load_all_contact_timeseries(
        base_path: Path,
        systems: list,
        temp: str) -> dict:
    """
    Load contact timeseries for all systems
    at a given temperature.

    Parameters
    ----------
    base_path : Path
        Directory where pkl files are stored
    systems   : list of str
        e.g. ["apo", "holo", "holo_wDNA"]
    temp      : str
        e.g. "400"

    Returns
    -------
    all_data : dict
        {
            "apo"      : { "rep1": {...}, ... },
            "holo"     : { "rep1": {...}, ... },
            "holo_wDNA": { "rep1": {...}, ... }
        }
    """
    base_path = Path(base_path)
    all_data = {}

    for system in systems:
        print(f"{'='*50}")
        print(f"System : {system}")
        print(f"{'='*50}")
        try:
            all_data[system] = load_contact_timeseries(
                base_path=base_path,
                system=system,
                temp=temp)
        except FileNotFoundError as e:
            print(f"⚠️  Skipping {system} : {e}")
            all_data[system] = None
        print()

    return all_data


def load_all_data(base_path: Path,
                   systems: list,
                   temperatures: list) -> dict:
    """
    Load contact timeseries for all systems and all
    temperatures into a single nested dictionary.

    This is the same loop as the notebook's
    "BLOCK — LOAD ALL DATA", lifted into a function so it
    can be called with one line instead of copy-pasted per
    notebook. Logic is unchanged from the original block.

    Structure:
        all_data[temp][system][rep] = {
            "contact_timeseries": ...,
            "unit_timeseries":    ...,
            "chain_membership":   ...,
            "metadata":           ...
        }

    Parameters
    ----------
    base_path    : Path
        Directory containing per-temperature subfolders,
        e.g. base_path / "400" / "Contact_Dynamics"
    systems      : list of str
        e.g. ["apo", "holo", "holo_wDNA"]
    temperatures : list of str
        e.g. ["350", "380", "400"]

    Returns
    -------
    all_data : dict
        all_data[temp][system][rep] -> replicate data dict
        (or None for a system with no matching files)
    """
    base_path = Path(base_path)
    all_data = {}

    for temp in temperatures:

        print(f"\n{'#'*50}")
        print(f"# Loading temperature: {temp}K")
        print(f"{'#'*50}\n")

        target_path = base_path / f"{temp}" / "Contact_Dynamics"

        all_data[temp] = load_all_contact_timeseries(
            base_path=target_path,
            systems=systems,
            temp=temp)

    return all_data


def get_protein_indices(contact_timeseries: dict) -> list:
    """
    Derive the sorted list of protein chain indices from a
    contact_timeseries dict's pair keys.

    This is the canonical way protein indices are derived
    throughout the package — pair indices in
    contact_timeseries ARE the protein chain indices by
    construction. Previously reimplemented independently at
    four separate call sites across the ACF, duration, and
    simultaneous-contacts notebooks; consolidated here so
    there is exactly one implementation to trust.

    Parameters
    ----------
    contact_timeseries : dict
        (i,j) → bool array (n_frames,)

    Returns
    -------
    prot_indices : list of int
    """
    return sorted(set(
        idx for pair in contact_timeseries.keys()
        for idx in pair))


def mean_chains_in_condensate(chain_membership: np.ndarray,
                               prot_indices: list) -> float:
    """
    Mean number of protein chains present in the condensate,
    averaged across all frames.

    Consolidates a computation that appeared independently in
    the test-replicate check, duration notebook's
    compute_events_per_chain, and both simultaneous-contacts
    metric functions.

    Parameters
    ----------
    chain_membership : np.ndarray
        shape (n_frames, n_total_indices); truthy where that
        chain index is present in the condensate at that frame
    prot_indices     : list of int
        Protein chain indices (columns of chain_membership)

    Returns
    -------
    mean_chains : float
    """
    return chain_membership[:, prot_indices].sum(axis=1).mean()


def summarize_loaded_data(all_data: dict,
                           systems: list,
                           temperatures: list) -> None:
    """
    Print the load summary table.

    This is the "── Verification ──" block that followed
    BLOCK — LOAD ALL DATA in the notebook, lifted verbatim
    into a function so it can be called optionally.

    Parameters
    ----------
    all_data     : dict
        Output of load_all_data()
    systems      : list of str
    temperatures : list of str
    """
    print(f"\n=== Load Summary ===\n")
    print(f"{'Temp':<8} {'System':<14} {'Reps':>5} "
          f"{'PP pairs':>10} {'Unit pairs':>12} "
          f"{'Frames':>8}")
    print("-" * 65)

    for temp in temperatures:
        for system in systems:
            data = all_data[temp][system]

            if data is None:
                print(f"{temp:<8} {system:<14} "
                      f"{'not found':>35}")
                continue

            n_reps = len(data)
            first = data[list(data.keys())[0]]
            n_pp = len(first["contact_timeseries"])
            n_unit = len(first["unit_timeseries"])
            n_fr = first["metadata"]["n_frames"]

            print(f"{temp:<8} {system:<14} {n_reps:>5} "
                  f"{n_pp:>10,} {n_unit:>12,} "
                  f"{n_fr:>8,}")
        print()

def load_all_data_from_all_datasets(data_dir: Path,
                                    systems: list,
                                    temperatures: list) -> dict:
    """Load contact time series from every dataset folder in ``data_dir``.

    Calls :func:`load_all_data` on each dataset folder (e.g.
    ``original``, ``mutants``) and merges the results. A system not
    found in any folder is ``None``, as in :func:`load_all_data`.

    :param data_dir: Folder containing the dataset folders
        (``data/processed``)
    :type data_dir: Path
    :param systems: System names to load
    :type systems: list
    :param temperatures: Temperatures as strings, e.g. ``["350", "380"]``
    :type temperatures: list
    :raises ValueError: If a system is found in more than one dataset
        folder at the same temperature
    :return: ``all_data[temp][system][rep]``, same structure as
        :func:`load_all_data`
    :rtype: dict
    """
    dataset_dirs = sorted(p for p in Path(data_dir).iterdir()
                          if p.is_dir() and not p.name.startswith("."))
    all_data = {temp: {system: None for system in systems}
                for temp in temperatures}
    # Remember where each system was found, to catch duplicates
    found_in = {}

    for folder in dataset_dirs:
        print(f"\n📁 Dataset folder: {folder.name}")
        data = load_all_data(folder, systems, temperatures)
        for temp in temperatures:
            for system in systems:
                reps = data[temp][system]
                if reps is None:
                    continue
                if (temp, system) in found_in:
                    raise ValueError(
                        f"❌ {system} at {temp} found in both "
                        f"'{found_in[(temp, system)]}' and '{folder.name}'")
                found_in[(temp, system)] = folder.name
                all_data[temp][system] = reps

    return all_data

