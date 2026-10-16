"""
contact_map.py

Single point of access for contact-map functions.
Import this module and call lib.log_transform_contact_map(...),
lib.cg_contact_matrix(...), etc. — the individual metric
implementations live in scripts/, documented and testable
on their own, but are all reachable from here.

    from contact_map_analysis import contact_map as lib
    all_unit_maps = lib.load_all_unit_maps
    
"""
from .scripts.cg_map_lib import (
    build_domain_slices,
    cg_contact_matrix,
    compute_domain_block_boundaries,
    draw_domain_tracks,
    get_local_region_bounds,
)
from .scripts.contact_map_lib import (
    build_mean_unit_maps,
    compute_block_boundaries,
    compute_residue_ticks,
    load_all_unit_maps,
    load_unit_contact_maps,
    load_unit_maps_from_all_datasets,
    log_transform_contact_map,
    validate_domain_coverage,
)
from .scripts.diff_map_lib import build_masked_cg_diff, build_masked_cg_sum
from .scripts.submap_lib import compute_submap_ticks

__all__ = [
    "load_all_unit_maps",
    "load_unit_maps_from_all_datasets",
    "load_unit_contact_maps",
    "log_transform_contact_map",
    "build_mean_unit_maps",
    "validate_domain_coverage",
    "compute_block_boundaries",
    "compute_residue_ticks",
    "cg_contact_matrix",
    "get_local_region_bounds",
    "compute_domain_block_boundaries",
    "draw_domain_tracks",
    "build_domain_slices",
    "build_masked_cg_diff",
    "build_masked_cg_sum",
    "compute_submap_ticks",
]