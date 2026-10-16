"""
diagnostics/association.py

QC / inspection functions specific to the association-onset
/ stationarity metric family. Depends on
metrics.association.
"""

import numpy as np
from tqdm import tqdm

from ..metrics.association import find_association_start


def stationarity_report(timeseries_dict: dict,
                         frame_duration_ns: float,
                         label: str,
                         min_occupancy: float,
                         window: int,
                         threshold: float,
                         late_join_cutoff: int) -> dict:
    """
    Compute stationarity diagnostics for all pairs
    in a single replicate timeseries.

    Parameters
    ----------
    timeseries_dict   : dict
        (i,j) → bool array (n_frames,)
    frame_duration_ns : float
        Frame duration in nanoseconds
    label             : str
        Label for reporting
    min_occupancy     : float
        Minimum contact fraction to include pair
    window            : int
        Rolling window for association detection
    threshold         : float
        Contact fraction threshold for association
    late_join_cutoff  : int
        Frame separating early vs late joiners

    Returns
    -------
    results : dict
    """
    start_frames = []
    classifications = []
    n_skip_occ = 0
    n_never = 0
    n_early = 0
    n_late = 0

    for pair, h in tqdm(timeseries_dict.items(),
                         desc=f"Stationarity ({label})",
                         total=len(timeseries_dict)):

        if np.mean(h) < min_occupancy:
            n_skip_occ += 1
            continue

        start = find_association_start(
            h, window, threshold)

        if start is None:
            n_never += 1
            classifications.append('never')
            start_frames.append(np.nan)
            continue

        start_frames.append(start)

        if start <= late_join_cutoff:
            n_early += 1
            classifications.append('early')
        else:
            n_late += 1
            classifications.append('late')

    start_frames = np.array(start_frames)
    valid_starts = start_frames[~np.isnan(start_frames)]
    n_used = n_early + n_late + n_never

    print(f"=== Stationarity Report — {label} ===")
    print()
    print(f"Pairs above MIN_OCCUPANCY : {n_used:>6}")
    print(f"Pairs skipped (occupancy) : {n_skip_occ:>6}")
    print()
    print(f"Association classification:")
    print(f"  Early joiners "
          f"(≤ {late_join_cutoff * frame_duration_ns:.0f} ns) : "
          f"{n_early:>6}  "
          f"({100*n_early/n_used:.1f}%)")
    print(f"  Late joiners  "
          f"(> {late_join_cutoff * frame_duration_ns:.0f} ns) : "
          f"{n_late:>6}  "
          f"({100*n_late/n_used:.1f}%)")
    print(f"  Never associate                  : "
          f"{n_never:>6}  "
          f"({100*n_never/n_used:.1f}%)")
    print()

    if len(valid_starts) > 0:
        print(f"Association start times (frames):")
        print(f"  Mean   : "
              f"{np.mean(valid_starts):.1f} frames = "
              f"{np.mean(valid_starts)*frame_duration_ns:.1f} ns")
        print(f"  Median : "
              f"{np.median(valid_starts):.1f} frames = "
              f"{np.median(valid_starts)*frame_duration_ns:.1f} ns")
        print(f"  Max    : "
              f"{np.max(valid_starts):.1f} frames = "
              f"{np.max(valid_starts)*frame_duration_ns:.1f} ns")
        print(f"  Std    : "
              f"{np.std(valid_starts):.1f} frames = "
              f"{np.std(valid_starts)*frame_duration_ns:.1f} ns")
    print()

    return {
        'start_frames': start_frames,
        'classifications': classifications,
        'n_early': n_early,
        'n_late': n_late,
        'n_never': n_never,
        'n_used': n_used,
        'valid_starts': valid_starts,
        'frame_duration_ns': frame_duration_ns,
    }
