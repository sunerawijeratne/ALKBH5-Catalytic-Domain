"""
submap_lib.py

Cross-molecule-type submap helpers — just the tick geometry.
Extraction (slicing a submap out of the full map), the signal
check, and both plots stay in the notebook.
"""

import numpy as np


def compute_submap_ticks(mol_type: str,
                          shape_dim: int,
                          residue_offset: int = 0,
                          tick_spacing: int = 20) -> tuple:
    """
    Tick positions/labels for one axis of a cross-mol-type
    submap. "protein" gets fine biological-numbering ticks
    every `tick_spacing` residues (array_index + residue_offset,
    no "-1"). "dna" gets one tick per bead ("DNA1", "DNA2", ...).
    "ligand" gets a single centered tick ("AKG").
    """
    positions, labels = [], []

    if mol_type == "protein":
        for t in np.arange(tick_spacing - 1, shape_dim, tick_spacing):
            positions.append(int(t))
            labels.append(str(int(t) + residue_offset))
    elif mol_type == "dna":
        for t in range(shape_dim):
            positions.append(t)
            labels.append(f"DNA{t+1}")
    elif mol_type == "ligand":
        positions.append(0)
        labels.append("AKG")
    else:
        raise ValueError(f"Unknown mol_type '{mol_type}' — expected protein/dna/ligand")

    return positions, labels
