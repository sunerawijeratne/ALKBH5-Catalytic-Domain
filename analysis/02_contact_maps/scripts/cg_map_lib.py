"""
cg_map_lib.py

Coarse-grained (domain-level) contact map helpers.
"""

import numpy as np
from matplotlib.patches import Rectangle


def cg_contact_matrix(region_bounds: list,
                      contact_map: np.ndarray,
                      method: str = "mean",
                      col_bounds: list = None) -> np.ndarray:
    """
    Coarse-grain a residue-level contact map to domain level.
    For each pair of domains (i, j), reduces the corresponding
    block of the residue-level map to a single value.

    Works on a square map (col_bounds=None, the usual case — one
    set of domain bounds applies to both axes) or a rectangular
    submap where the two axes have different domain structure
    (e.g. protein x DNA — pass `col_bounds` for the second axis).

    Always operates on raw (non-log) contact maps — apply log
    transform to the RESULT afterward if needed, not before
    coarse-graining (mean(log(x)) != log(mean(x))).

    param region_bounds: (start, end) of Row-axis domain bounds. 
    Also used for the column axis if col_bounds is not given.
    type region_bounds: list
    param contact_map: Contact map of system
    type contact_map: np.ndarray
    param method: Method of coarse graining matrix
    "mean" (default) or "sum"
    type method: str
    param col_bounds: (start, end) of Column-axis domain bounds, if different 
    from the rows (rectangular submap), optional
    type col_bounds: list

    return coarse_matrix: Domain level contact map
    rtype coarse_matrix: np.ndarray
    """
    # Check method of domain coarse graining
    if method not in ("mean", "sum"):
        raise ValueError(f"❌ Unknown method '{method}' — use 'mean' or 'sum'.")

    # Access domain bounds (default)
    row_bounds = region_bounds
    # Access domain bounds (default: square, cross-type: rectangular)
    col_bounds = col_bounds if col_bounds is not None else region_bounds
    # Initialize domain level matrix
    coarse_matrix = np.zeros((len(row_bounds), len(col_bounds)), dtype=np.float64)
    # Determine method
    reducer = np.mean if method == "mean" else np.sum
    
    for i, (start_i, end_i) in enumerate(row_bounds):
        for j, (start_j, end_j) in enumerate(col_bounds):
            # Aggregate values using method
            coarse_matrix[i, j] = reducer(contact_map[start_i:end_i, start_j:end_j])

    return coarse_matrix


def get_local_region_bounds(mol_type: str,
                            block_slices: dict,
                            unit_region_bounds: list,
                            n_protein_domains: int) -> list:
    """
    Domain bounds for one mol_type's block, LOCAL to that block
    (i.e. starting at 0, not the block's position in the full
    unit map) — what cg_contact_matrix() needs for coarse-
    graining a submap directly.

    "protein" gets its real domain bounds (filtered out of
    unit_region_bounds and re-based to 0). Every other mol_type
    is treated as a single domain spanning its whole block
    (matching how DNA/ligand collapse to one CG domain).

    param mol_type: Type of chain in unit ("protein", "dna", etc.) 
    type mol_type: str
    param block_slices: 
    type block_slices: dict
    param unit_region_bounds: 
    type unit_region_bounds: list
    param n_protein_domains: Number of protein domains 
    type n_protein_domains: int

    return: List of index tuples per domain
    rtype: list
    """
    # Determine slice of chain type
    sl = block_slices[mol_type]
    # Determine length of protein domain/chain type
    length = sl.stop - sl.start

    if mol_type == "protein":
        # Determine protein domain bounds
        local_bounds = [(s - sl.start, e - sl.start) for s, e in unit_region_bounds
                         if sl.start <= s < sl.stop]
        assert len(local_bounds) == n_protein_domains, (
            f"expected {n_protein_domains} protein domains, found {len(local_bounds)} "
            f"in unit_region_bounds — check N_PROTEIN_DOMAINS or the bounds themselves")
        return local_bounds
    else:
        return [(0, length)]


def compute_domain_block_boundaries(unit_mol_types: list,
                                    n_domains_total: int,
                                    n_protein_domains: int) -> list:
    """
    Cumulative domain-axis positions where one molecule-type
    block ends and the next begins. Assumes "protein" is the
    only mol_type with more than one domain — 
    every other mol_type contributes exactly 1
    domain (e.g. DNA collapsed to one domain, a single-bead
    ligand).

    param unit_mol_type: List of types of chains in unit 
    ("protein", "dna", etc.) 
    type unit_mol_type: list
    param n_domains_total: Number of total domains
    type n_domains_total: int
    param n_protein_domains: Number of protein domains
    type n_protein_domains: int
    
    return: List of index tuples per domain
    rtype: list
    """
    # Initialize boundary positions list
    boundary_positions = []
    # Initialize cursor
    cursor = -0.5

    for mol_type in unit_mol_types:
        #
        n_this = n_protein_domains if mol_type == "protein" else 1
        cursor += n_this
        if cursor < n_domains_total - 0.5:
            boundary_positions.append(cursor)

    return boundary_positions


def draw_domain_tracks(ax, 
                       labels: list, 
                       colors: dict,
                       track_width: float = 0.2, 
                       track_height: float = 0.2) -> None:
    """
    Draw the colored domain-identity tracks along both axes of
    a CG heatmap. `colors` must be supplied by the caller —
    labels not found in it fall back to grey.

    param ax: Index of subplot  
    type ax: plt.ax
    param labels: Labels of
    type labels: list
    param colors: Dictionary of domain and colours
    type colors: dict
    param track_width: Width of domain track
    type track_width: float
    param track_height: Height of domain track
    type track_height: float
    
    """
    # Defined bottom_y_limit, and left_x_limit
    y_bottom, x_left = -0.5, -0.5

    for i, label in enumerate(labels):
        # Get colour
        color = colors.get(label, "#AAAAAA")
        # Add domain patch (y-axis)
        ax.add_patch(Rectangle((i - 0.5, y_bottom - track_height), 1, track_height,
                                facecolor=color, alpha=0.7, edgecolor='none', zorder=2))
        # Add domain annotation (y-axis)
        ax.text(i, y_bottom - track_height - 0.4, label,
                ha='center', va='center', fontsize=12, color='black', zorder=2)
        # Add domain patch (x-axis)
        ax.add_patch(Rectangle((x_left - track_width, i - 0.5), track_width, 1,
                                facecolor=color, alpha=0.7, edgecolor='none', zorder=2))
        # Add domain annotation (x-axis)
        ax.text(x_left - track_width - 0.4, i, label,
                ha='center', va='center', fontsize=12, rotation=90,
                color='black', zorder=2)


def build_domain_slices(unit_mol_types: list, 
                        n_protein_domains: int) -> dict:
    """
    Map each mol_type to its slice within the domain (CG) axis,
    in cumulative order. Same "protein contributes
    n_protein_domains, everything else contributes 1" assumption
    as compute_domain_block_boundaries(). Used wherever a
    specific mol_type's block needs to be pulled out of a CG
    array (difference maps, submaps).

    param unit_mol_types: List of types of chains in unit 
    ("protein", "dna", etc.)  
    type unit_mol_types: list
    param n_protein_domains: Number of protein domains
    type n_protein_domains: list

    return slices: Dictionary of 
    rtype slices: dict
    """
    # Initialize slice dictionary
    slices = {}
    # Initialize cursor
    cursor =  0

    for mt in unit_mol_types:
        n = n_protein_domains if mt == "protein" else 1
        slices[mt] = slice(cursor, cursor + n)
        cursor += n

    return slices
