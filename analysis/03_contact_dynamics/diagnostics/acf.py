"""
diagnostics/acf.py

QC / inspection functions specific to the autocorrelation
metric family. Depends on metrics.autocorrelation and
metrics.acf_averaging.
"""

import numpy as np

from ..metrics.autocorrelation import autocorrelation


def inspect_highest_occupancy_pair(timeseries_dict: dict,
                                    frame_duration_ns: float,
                                    label: str) -> None:
    """
    Find and inspect the highest occupancy pair.

    NOTE: frame_duration_ns is an explicit parameter here.
    In the original notebook this function read
    frame_duration_ns from the enclosing notebook scope
    (set several cells earlier) rather than taking it as
    an argument — that only works inside a single linear
    notebook run and breaks as soon as the function lives
    in a module, so this parameter was added. No other
    logic changed.

    Parameters
    ----------
    timeseries_dict   : dict
        (i,j) → bool array (n_frames,)
    frame_duration_ns : float
        Frame duration in ns
    label             : str
        Label for reporting
    """
    # ── Find highest occupancy pair ───────────────────────
    pair = max(timeseries_dict,
               key=lambda k: np.mean(timeseries_dict[k]))
    h = timeseries_dict[pair]

    print(f"=== Highest Occupancy Pair — {label} ===")
    print()
    print(f"Pair               : {pair}")
    print(f"Occupancy          : {np.mean(h):.4f}")
    print(f"Total contacts     : "
          f"{np.sum(h):,} / {len(h):,} frames")
    print(f"First 50 frames    : "
          f"{h[:50].astype(int)}")
    print()

    # ── Quick ACF check ───────────────────────────────────
    acf = autocorrelation(h)
    print(f"ACF[0]             : {acf[0]:.4f} "
          f"(should be 1.0)")
    print(f"ACF[1]             : {acf[1]:.4f}")
    print(f"ACF[10]            : {acf[10]:.4f}")
    print(f"First zero crossing: ", end="")

    zero_cross = np.where(acf < 0)[0]
    if len(zero_cross) > 0:
        print(f"lag {zero_cross[0]} frames "
              f"= {zero_cross[0] * frame_duration_ns:.2f} ns")
    else:
        print(f"not found within trajectory")
    print()


def check_single_pair_acf(timeseries_dict: dict,
                           frame_duration_ns: float,
                           label: str) -> None:
    """
    Compute and report ACF for highest occupancy pair.

    Expected behavior:
        ACF[0]  = 1.0 always
        ACF[tau] decreasing toward 0
        Zero crossing = decorrelation timescale

    Parameters
    ----------
    timeseries_dict  : dict
        (i,j) → bool array (n_frames,)
    frame_duration_ns: float
        Frame duration in ns
    label            : str
        Label for reporting
    """
    # ── Find highest occupancy pair ───────────────────────
    pair = max(timeseries_dict,
               key=lambda k: np.mean(timeseries_dict[k]))
    h = timeseries_dict[pair]

    # ── Compute ACF ───────────────────────────────────────
    acf = autocorrelation(h)
    lag_times_ns = np.arange(len(acf)) * frame_duration_ns

    print(f"=== Single Pair ACF — {label} ===")
    print()
    print(f"Pair       : {pair}")
    print(f"Occupancy  : {np.mean(h):.4f}")
    print()

    # ── Report ACF at key lags ────────────────────────────
    print(f"ACF values:")
    print(f"{'Lag':>8} {'Time (ns)':>12} {'ACF':>10}")
    print("-" * 34)

    lags = [0, 1, 5, 10, 20, 50, 100, 200]
    for lag in lags:
        if lag < len(acf):
            print(f"{lag:>8} "
                  f"{lag_times_ns[lag]:>12.1f} "
                  f"{acf[lag]:>10.4f}"
                  + (" ← always 1" if lag == 0 else ""))

    print()

    # ── Zero crossing ─────────────────────────────────────
    zero_cross = np.where(acf < 0)[0]
    if len(zero_cross) > 0:
        zero_crossing = zero_cross[0]
        print(f"First zero crossing : "
              f"lag {zero_crossing} frames "
              f"= {lag_times_ns[zero_crossing]:.1f} ns")
    else:
        print(f"ACF never crosses zero —")
        print(f"contact persists beyond window")
    print()


def compute_stratified_acf(timeseries_dict: dict,
                            n_frames: int,
                            frame_duration_ns: float,
                            label: str,
                            bins: list) -> dict:
    """
    Compute ACF within each occupancy bin.

    Parameters
    ----------
    timeseries_dict   : dict
    n_frames          : int
    frame_duration_ns : float
    label             : str
    bins              : list of (float, float)

    Returns
    -------
    bin_results : dict
    """
    from ..metrics.acf_averaging import acf_in_bin

    print(f"=== Stratified ACF — {label} ===")
    print()
    print(f"{'Bin':<15} {'Pairs':>8} {'ZC (ns)':>10}")
    print("-" * 36)

    bin_results = {}

    for (low, high) in bins:

        bin_label = f"{low:.2f}-{high:.2f}"

        c_avg, n_used, zc_ns = acf_in_bin(
            timeseries_dict=timeseries_dict,
            n_frames=n_frames,
            frame_duration_ns=frame_duration_ns,
            occ_low=low,
            occ_high=high)

        zc_str = (f"{zc_ns:.1f}"
                  if zc_ns is not None
                  else "not found")

        print(f"{bin_label:<15} {n_used:>8} {zc_str:>10}")

        bin_results[bin_label] = {
            'c_avg': c_avg,
            'n_pairs': n_used,
            'zc_ns': zc_ns
        }

    print()
    return bin_results
