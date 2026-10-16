"""
diff_map_lib.py

Difference-map-specific helpers.
"""

import numpy as np


def build_masked_cg_diff(cg_map_A: np.ndarray,
                         cg_map_B: np.ndarray,
                         domain_slices_A: dict,
                         domain_slices_B: dict,
                         shared_mol_types: list,
                         n_domains_B: int) -> tuple:
    """
    Build a difference matrix (system_B - system_A), expressed
    in system_B's domain axis (n_domains_B x n_domains_B), with
    a mask marking any domain pair where system_A has no
    counterpart molecule type (e.g. comparing holo_wDNA, which
    has a DNA block, against holo, which doesn't — the DNA rows/
    columns get masked rather than silently compared against
    nothing).

    param cg_map_A: Full CG contact map of system A
    type cg_map_A: np.ndarray
    param cg_map_B: Full CG contact map of system B
    type cg_map_B: np.ndarray
    param domain_slices_A: Dict in each system A's own domain axis
    type domain_slices_A : dict
    param domain_slices_B: Dict in each system B's own domain axis
    type domain_slices_B : dict
    param shared_mol_types: List of strings of chain types, 
    present in BOTH systems — only these blocks
    type shared_mol_types: list[str]
    param n_domains_B: Total domain count for system_B (sets the output shape).
    type n_domains_B: int
        
    return padded: Padded difference contact map; 
    system_B - system_A, filled in only for shared_mol_types
    rtype padded: np.ndarray, shape (n_domains_B, n_domains_B)
    return mask: Boolean of True where the cell has no counterpart in system_A
    rtype mask: np.ndarray of bool, shape (n_domains_B, n_domains_B)
    """
    # Initialize padded contact matrix (Padded to obtain consistent shape)
    padded = np.zeros((n_domains_B, n_domains_B))
    # Initialize mask
    mask = np.ones((n_domains_B, n_domains_B), dtype=bool)

    for mol_i in shared_mol_types:
        for mol_j in shared_mol_types:
            # Extract domain slice from system A
            block_A = cg_map_A[domain_slices_A[mol_i], domain_slices_A[mol_j]]
            # Extract domain slice from system B
            block_B = cg_map_B[domain_slices_B[mol_i], domain_slices_B[mol_j]]
            # Difference
            padded[domain_slices_B[mol_i], domain_slices_B[mol_j]] = block_B - block_A
            # Populate boolean matrix
            mask[domain_slices_B[mol_i], domain_slices_B[mol_j]] = False

    return padded, mask


def build_masked_cg_sum(map_A: np.ndarray,
                        map_B: np.ndarray,
                        domain_slices_A: dict,
                        domain_slices_B: dict,
                        shared_mol_types: list,
                        n_domains_B: int) -> np.ndarray:
    """
    Same alignment/padding bookkeeping as build_masked_cg_diff(),
    but SUMS the two systems' blocks instead of subtracting them.
    Used to combine two systems' replicate-std maps
    (combined_std = std_A + std_B) into the same padded domain
    axis as a diff map, so the two can be compared cell-by-cell
    for noise filtering.

    param map_A: Full CG contact map of system A
    type map_A: np.ndarray
    param map_B: Full CG contact map of system B
    type map_B: np.ndarray
    param domain_slices_A: Dict in each system A's own domain axis
    type domain_slices_A : dict
    param domain_slices_B: Dict in each system B's own domain axis
    type domain_slices_B : dict
    param shared_mol_types: List of strings of chain types, 
    present in BOTH systems — only these blocks
    type shared_mol_types: list[str]
    param n_domains_B: Total domain count for system_B (sets the output shape).
    type n_domains_B: int
            
    return padded: Padded difference contact map; 
    system_B - system_A, filled in only for shared_mol_types
    rtype padded: np.ndarray, shape (n_domains_B, n_domains_B) 
    """
    # Initialize padded matrix
    padded = np.zeros((n_domains_B, n_domains_B))

    for mol_i in shared_mol_types:
        for mol_j in shared_mol_types:
            # Extract domain slice from system A
            block_A = map_A[domain_slices_A[mol_i], domain_slices_A[mol_j]]
            # Extract domain slice from system B
            block_B = map_B[domain_slices_B[mol_i], domain_slices_B[mol_j]]
            # Populate padded matrix with summation
            padded[domain_slices_B[mol_i], domain_slices_B[mol_j]] = block_A + block_B

    return padded
