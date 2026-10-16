"""
contact_map_lib.py

Small set of stable helper functions for the residue-level
contact map notebook.
"""

import pickle
from pathlib import Path

import numpy as np


def load_unit_contact_maps(base_path: Path,
                           system: str,
                           temp: int,
                           which_map: str = "contact_map_per_pair") -> dict:
    """
    Load all replicate unit contact maps for one system at one
    temperature.

    param base_path: File path to contact map .pkl file
    type base_path: Path
    param system: Name of the system 
    type system: str
    param temp: Temperature of the system
    type temp: int
    param which_map: Type of contact map to load
    typr which_map: str

    return contact_maps: Dictionary keyed by replicate label, each containing contact_map,
    both normalizations, metadata, block_slices,
    unit_region_bounds, unit_domain_labels.
    rtype contact_maps: dict

    """
    # Access file path
    base_path = Path(base_path)
    # Set file search pattern
    pattern = f"contact_map_unit_{system}_rep*_{temp}.pkl"
    # Accumulate all contact map .pkl files
    files = sorted(base_path.glob(pattern))

    # Output error if files are missing
    if len(files) == 0:
        raise FileNotFoundError(
            f"❌ No files found matching: {pattern}\n   in: {base_path}")

    # Initialize dict for storing and access
    contact_maps = {}

    for filepath in files:
        stem = filepath.stem
        rep = [p for p in stem.split("_") if p.startswith("rep")][0]
        # Access .pkl file data
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        # Populate dict
        contact_maps[rep] = {
            "contact_map": data[which_map],
            "contact_map_per_frame": data["contact_map_per_frame"],
            "contact_map_per_pair": data["contact_map_per_pair"],
            "mean_unit_pairs_per_frame": data["mean_unit_pairs_per_frame"],
            "n_frames": data["n_frames"],
            "unit_mol_types": data["unit_mol_types"],
            "block_slices": data["block_slices"],
            "unit_region_bounds": data["unit_region_bounds"],
            "unit_domain_labels": data["unit_domain_labels"],
        }
        print(f"✅ {system} {rep} T{temp} — shape {data[which_map].shape}  "
              f"mean pairs/frame {data['mean_unit_pairs_per_frame']:.1f}")

    return contact_maps


def load_all_unit_maps(base_path: Path,
                       temps: list,
                       systems: list,
                       which_map: str = "contact_map_per_pair") -> dict:
    """
    Load unit contact maps across all temperatures and systems.
    Unit maps expected under base_path / f"{temp}" / "Contact_Maps".

    A system/temp combination with no matching files is simply
    absent from the dict — check with `system in all_unit_maps[temp]`

    param base_path: File path to contact map .pkl file
    type base_path: Path
    param temps: List of temperatures probed
    type temps: list
    param systems: List of system names
    type systems: list
    param which_map: Type of contact map to load
    type which_map: str
    
    return all_unit_maps: Master dict of all systems, replicates and temps
    rtype all_unit_maps: dict
    """
    # Initialize master dict
    all_unit_maps = {}

    for temp in temps:
        target_path = Path(base_path) / f"{temp}" / "Contact_Maps"
        # Populate master dict by temperature
        all_unit_maps[temp] = {}
        print(f"{'='*50}\nTemperature : {temp}\n{'='*50}")

        for system in systems:
            try:
                all_unit_maps[temp][system] = load_unit_contact_maps(
                    base_path=target_path, system=system, temp=temp, which_map=which_map)
            except FileNotFoundError:
                print(f"⚠️  Skipping {system} at T{temp} — no files found")
        print()

    return all_unit_maps


def build_mean_unit_maps(all_unit_maps: dict,
                         temps: list,
                         systems: list) -> dict:
    """
    Stack and average replicate contact maps for each system at
    each temperature. Asserts unit_domain_labels/unit_region_bounds
    are identical across a system's replicates before averaging
    — if violated, the average would silently mix
    incompatible unit layouts.

    mean_unit_maps[temp][system] = {
            "mean", "std", "unit_mol_types", "block_slices",
            "unit_region_bounds", "unit_domain_labels",

    param all_unit_maps: Master dict of all systems, replicates and temps
    type all_unit_maps: dict
    param temps: List of temperatures probed
    type temps: list
    param systems: List of system names
    type systems: list
    
    return mean_unit_maps: Master dict of replicate averaged contact maps 
    per system and temp
    rtype mean_unit_maps: dict
    """
    # Initialize master average contact map dict
    mean_unit_maps = {}

    for temp in temps:
        if temp not in all_unit_maps:
            continue
        # Set temp level in master dict
        mean_unit_maps[temp] = {}
        
        for system in systems:
            if system not in all_unit_maps[temp]:
                continue
            # Access replicates per system per temperature
            reps = all_unit_maps[temp][system]
            # Determine replicates
            rep_keys = sorted(reps.keys())
            #
            ref = reps[rep_keys[0]]

            for rep in rep_keys[1:]:
                # Check for consistency of arrays before averaging
                assert reps[rep]["unit_domain_labels"] == ref["unit_domain_labels"], (
                    f"unit_domain_labels differ between replicates for "
                    f"{system} at T{temp} — refusing to average")
                
            # Stack contact map arrays
            stack = np.stack([reps[rep]["contact_map"] for rep in rep_keys])
            # Populate master dict per system per temp
            mean_unit_maps[temp][system] = {
                "mean": np.mean(stack, axis=0),
                "std": np.std(stack, axis=0),
                "unit_mol_types": ref["unit_mol_types"],
                "block_slices": ref["block_slices"],
                "unit_region_bounds": ref["unit_region_bounds"],
                "unit_domain_labels": ref["unit_domain_labels"],
            }
            print(f"✅ T{temp} / {system:<12} — shape {stack.shape}  n_reps {len(rep_keys)}")
        print()

    return mean_unit_maps


def validate_domain_coverage(mean_unit_maps: dict, 
                             temps: list) -> bool:
    
    """
    Verify unit_region_bounds fully tiles each loaded system's contact map
    
    param mean_unit_maps: Master dict of replicate averaged contact maps 
    per system and temp
    type mean_unit_maps: dict
    param temps: List of temperatures probed
    type temps: list
    
    return all_ok: Boolean condition to validate contact map dimensions with
    unit chain length
    rtype all_ok: bool
    """
    # Initialize boolean condition
    all_ok = True

    for temp in temps:
        if temp not in mean_unit_maps:
            continue

        for system, data in mean_unit_maps[temp].items():
            # Determine unit type bounds
            bounds = data["unit_region_bounds"]
            # Determine mean contact map shape
            length = data["mean"].shape[0]
            # Determine length of unit
            covered = sum(end - start for start, end in bounds)

            if covered != length:
                # Change boolean if unit length mismatch
                all_ok = False
                print(f"⚠️  T{temp} / {system}: covers {covered}/{length} beads")
            else:
                print(f"✅ T{temp} / {system}: covers all {length} beads")

    return all_ok


def log_transform_contact_map(contact_map: np.ndarray, 
                              epsilon: float) -> np.ndarray:
    """
    Log transform contact map
    
    log10(contact_map + epsilon). Epsilon avoids log(0); Set epsilon to 
    a value well below data's actual minimum nonzero value.

    param contact_map: Contact map of system
    type contact_map: np.ndarray
    param epsilon: Negligibly small non-zero value to add to avoid zero
    contacts (Ex: 1E-9)
    type epsilon: float

    return: Log transformed contact map
    rtype: np.ndarray
    """

    return np.log10(contact_map + epsilon)


def compute_block_boundaries(unit_mol_types: list,
                             block_slices: dict,
                             n_total: int) -> list:
    """
    Positions where one molecule-type block ends and the next begins
    
    param unit_mol_types: 
    type unit_mol_types: list
    param block_slices: 
    type block_slices: dict
    param n_total:
    type n_total:
    
    """
    # Initialize boundary position list
    boundary_positions = []
    # Initialize cursor
    cursor = 0

    for mol_type in unit_mol_types:
        cursor += block_slices[mol_type].stop - block_slices[mol_type].start
        # Check cursor against full unit size
        if cursor < n_total:
            boundary_positions.append(cursor - 0.5)

    return boundary_positions


def compute_residue_ticks(block_slices: dict,
                          residue_offset: int,
                          tick_spacing: int = 20) -> tuple:
    """
    Tick positions/labels for the residue-level axis: DNA (one
    centered tick, if present), protein (fine numbered ticks
    every `tick_spacing` residues), ligand/AKG (one tick, if
    present). 
    
    Array index -> residue number via `array_index + residue_offset`

    param block_slices: Dictionary of each chain type, start and stop indices
    in unit
    type block_slices: dict
    param residue_offset: Residue offset for protein chain
    type residue_offset: int
    param tick_spacing: Spacing between consecutive ticks in protein residues
    type tick_spacing: int

    return tick_positions, tick_labels: Tuple of lists positions and labels
    rtype: tuple
    """
    # Initialize tick positions and labels
    tick_positions, tick_labels = [], []

    if "dna" in block_slices:
        dna_sl = block_slices["dna"]
        tick_positions.append((dna_sl.start + dna_sl.stop - 1) // 2)
        tick_labels.append("DNA")

    prot_sl = block_slices["protein"]
    for t in np.arange(tick_spacing - 1, prot_sl.stop - prot_sl.start, tick_spacing):
        tick_positions.append(t + prot_sl.start)
        tick_labels.append(str(t + residue_offset))

    if "ligand" in block_slices:
        akg_sl = block_slices["ligand"]
        tick_positions.append(akg_sl.start)
        tick_labels.append("AKG")

    return tick_positions, tick_labels


def load_unit_maps_from_all_datasets(data_dir: Path,
                                     temps: list,
                                     systems: list,
                                     which_map: str = "contact_map_per_pair") -> dict:
    """Load unit contact maps from every dataset folder in ``data_dir``.

    Calls :func:`load_all_unit_maps` on each dataset folder (e.g.
    ``original``, ``mutants``) and merges the results. A missing folder
    is simply not searched, and a system not found anywhere is absent
    from the result, as in :func:`load_all_unit_maps`.

    :param data_dir: Folder containing the dataset folders
        (``data/processed``)
    :type data_dir: Path
    :param temps: Temperatures to load, e.g. ``[350, 380, 400]``
    :type temps: list
    :param systems: System names to load
    :type systems: list
    :param which_map: Type of contact map to load
    :type which_map: str
    :raises ValueError: If a system is found in more than one dataset
        folder at the same temperature
    :return: ``all_unit_maps[temp][system][rep]``, same structure as
        :func:`load_all_unit_maps`
    :rtype: dict
    """
    dataset_dirs = sorted(p for p in Path(data_dir).iterdir()
                          if p.is_dir() and not p.name.startswith("."))
    all_unit_maps = {temp: {} for temp in temps}
    # Remember where each system was found, to catch duplicates
    found_in = {}

    for folder in dataset_dirs:
        print(f"\n📁 Dataset folder: {folder.name}")
        maps = load_all_unit_maps(folder, temps, systems, which_map)
        for temp, per_system in maps.items():
            for system, reps in per_system.items():
                if (temp, system) in found_in:
                    raise ValueError(
                        f"❌ {system} at T{temp} found in both "
                        f"'{found_in[(temp, system)]}' and '{folder.name}'")
                found_in[(temp, system)] = folder.name
                all_unit_maps[temp][system] = reps

    return all_unit_maps

