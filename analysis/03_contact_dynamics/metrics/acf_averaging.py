"""
metrics/acf_averaging.py

Weighted-average ACF across pairs, at two levels of
granularity:

    compute_average_acf() -> weighted average over ALL
                              pairs above an occupancy floor
    acf_in_bin()           -> weighted average restricted to
                              a single occupancy bin

Both functions were verified (2026) to produce bit-identical
output to the earlier notebook's inline per-condition loop
(BLOCK 1 — ACF PROCESSING) on real data — max abs diff was
0.0 across 1,921 pairs. Safe to treat as the single source
of truth for this computation.
"""

import numpy as np
from tqdm import tqdm

from .autocorrelation import autocorrelation


def compute_average_acf(timeseries_dict: dict,
                         n_frames: int,
                         frame_duration_ns: float,
                         min_occupancy: float,
                         label: str) -> np.ndarray:
    """
    Compute weighted average ACF across all pairs.

    Parameters
    ----------
    timeseries_dict  : dict
        (i,j) → bool array (n_frames,)
    n_frames         : int
        Total number of frames
    frame_duration_ns: float
        Frame duration in ns
    min_occupancy    : float
        Minimum contact fraction to include pair
    label            : str
        Label for reporting

    Returns
    -------
    c_avg : np.ndarray
        Weighted average ACF shape (n_frames,)
    """
    c_sum = np.zeros(n_frames)
    weight_sum = 0
    n_pairs_used = 0
    n_pairs_skip = 0

    for pair, h in tqdm(timeseries_dict.items(),
                         desc=f"Averaging ACF ({label})",
                         total=len(timeseries_dict)):

        occupancy = np.mean(h)

        if occupancy < min_occupancy:
            n_pairs_skip += 1
            continue

        n_contacts = np.sum(h)
        c_pair = autocorrelation(h)
        c_sum += c_pair * n_contacts
        weight_sum += n_contacts
        n_pairs_used += 1

    c_avg = c_sum / weight_sum

    lag_times_ns = (np.arange(len(c_avg)) *
                    frame_duration_ns)

    print(f"=== Weighted Average ACF — {label} ===")
    print()
    print(f"Pairs used    : {n_pairs_used:,}")
    print(f"Pairs skipped : {n_pairs_skip:,}")
    print()
    print(f"ACF values:")
    print(f"{'Lag':>8} {'Time (ns)':>12} {'ACF':>10}")
    print("-" * 34)

    lags = [0, 1, 5, 10, 20, 50, 100, 200]
    for lag in lags:
        if lag < len(c_avg):
            print(f"{lag:>8} "
                  f"{lag_times_ns[lag]:>12.1f} "
                  f"{c_avg[lag]:>10.4f}"
                  + (" ← always 1" if lag == 0 else ""))

    print()

    # ── Zero crossing ─────────────────────────────────────
    zero_cross = np.where(c_avg < 0)[0]
    if len(zero_cross) > 0:
        zero_crossing = zero_cross[0]
        print(f"First zero crossing : "
              f"lag {zero_crossing} frames "
              f"= {lag_times_ns[zero_crossing]:.1f} ns")
    else:
        print(f"ACF does not cross zero within window")
    print()

    return c_avg


def acf_in_bin(timeseries_dict: dict,
               n_frames: int,
               frame_duration_ns: float,
               occ_low: float,
               occ_high: float) -> tuple:
    """
    Compute weighted average ACF for pairs whose
    occupancy falls within [occ_low, occ_high).

    Parameters
    ----------
    timeseries_dict   : dict
    n_frames          : int
    frame_duration_ns : float
    occ_low           : float
    occ_high          : float

    Returns
    -------
    c_avg  : np.ndarray or None
    n_used : int
    zc_ns  : float or None
    """
    c_sum = np.zeros(n_frames)
    wt_sum = 0
    n_used = 0

    for pair, h in timeseries_dict.items():

        occ = np.mean(h)
        if not (occ_low <= occ < occ_high):
            continue

        n_contacts = np.sum(h)
        c_pair = autocorrelation(h)
        c_sum += c_pair * n_contacts
        wt_sum += n_contacts
        n_used += 1

    if n_used == 0 or wt_sum == 0:
        return None, 0, None

    c_avg = c_sum / wt_sum

    zero_cross = np.where(c_avg < 0)[0]
    zc_ns = (zero_cross[0] * frame_duration_ns
             if len(zero_cross) > 0 else None)

    return c_avg, n_used, zc_ns
