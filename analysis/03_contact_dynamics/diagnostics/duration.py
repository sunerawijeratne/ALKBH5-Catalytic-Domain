"""
diagnostics/duration.py

QC / exploration functions for choosing and validating a gap
tolerance, and for inspecting contact-duration statistics on
a single test replicate before running the full production
loop across all conditions.
"""

import numpy as np

from ..metrics.duration import (
    extract_contact_events, aggregate_contact_events,
)


def report_gap_distribution(all_gaps: np.ndarray,
                             label: str,
                             frame_duration_ns: float) -> None:
    """
    Print gap distribution summary.

    Parameters
    ----------
    all_gaps         : np.ndarray
        Array of gap lengths in frames
    label            : str
        Label for reporting
    frame_duration_ns: float
        Duration of each frame in ns
    """
    print(f"=== Gap Distribution — {label} ===")
    print()
    print(f"Total gaps       : {len(all_gaps):,}")
    print()
    print(f"{'Gap length':>12} {'Count':>10} {'Fraction':>10}")
    print("-" * 35)

    for frames in [1, 2, 3, 5, 10]:
        count = np.sum(all_gaps == frames)
        pct = 100 * np.mean(all_gaps == frames)
        print(f"{frames:>10} fr {count:>10,} {pct:>9.1f}%")

    count_long = np.sum(all_gaps > 10)
    pct_long = 100 * np.mean(all_gaps > 10)
    print(f"{'> 10 fr':>12} {count_long:>10,} "
          f"{pct_long:>9.1f}%")
    print()
    print(f"Median gap : {np.median(all_gaps):.0f} frames "
          f"= {np.median(all_gaps) * frame_duration_ns:.3f} ns")
    print(f"Mean gap   : {all_gaps.mean():.2f} frames "
          f"= {all_gaps.mean() * frame_duration_ns:.3f} ns")
    print(f"Max gap    : {all_gaps.max()} frames "
          f"= {all_gaps.max() * frame_duration_ns:.3f} ns")
    print()


def run_threshold_sensitivity(timeseries_dict: dict,
                               frame_dt_ps: float,
                               thresholds_ns: list,
                               min_occupancy: float,
                               label: str) -> dict:
    """
    Run threshold sensitivity analysis on a timeseries dict.

    Parameters
    ----------
    timeseries_dict : dict
        (i,j) → bool array (n_frames,)
    frame_dt_ps     : float
        Frame duration in picoseconds
    thresholds_ns   : list of float
        Gap tolerances to test in nanoseconds
    min_occupancy   : float
        Minimum contact fraction to include pair
    label           : str
        Label for reporting e.g. "PP" or "Unit"

    Returns
    -------
    results : dict
        {gap_ns : np.array of durations in ns}
    """
    print(f"=== Threshold Sensitivity — {label} ===")
    print()
    print(f"{'Threshold':<15} {'Pairs':>8} {'Events':>10} "
          f"{'Mean (ns)':>12} {'Median (ns)':>12} "
          f"{'Max (ns)':>12} {'Single (%)':>12}")
    print("-" * 85)

    results = {}

    for gap_ns in thresholds_ns:

        all_durations = []
        n_pairs_used = 0

        for pair, h in timeseries_dict.items():

            occupancy = np.mean(h)
            if occupancy < min_occupancy:
                continue

            if gap_ns == 0.0:
                result = extract_contact_events(
                    h.astype(bool), frame_dt_ps)
            else:
                result = aggregate_contact_events(
                    h.astype(bool), frame_dt_ps, gap_ns)

            if result["n_complete"] > 0:
                all_durations.extend(result["complete"])
                n_pairs_used += 1

        all_durations = np.array(all_durations) / 1000

        results[gap_ns] = all_durations

        single_frame_ns = frame_dt_ps / 1000
        single_pct = 100 * np.mean(
            np.isclose(all_durations, single_frame_ns))

        label_str = ("standard" if gap_ns == 0.0
                     else f"{gap_ns} ns")

        print(f"{label_str:<15} {n_pairs_used:>8} "
              f"{len(all_durations):>10} "
              f"{all_durations.mean():>12.2f} "
              f"{np.median(all_durations):>12.2f} "
              f"{all_durations.max():>12.2f} "
              f"{single_pct:>12.1f}")

    print()
    return results


def print_survival_table(threshold_results: dict,
                          thresholds_ns: list,
                          timepoints: list,
                          label: str) -> None:
    """
    Print survival function table for a set of
    gap tolerances and timepoints.

    Parameters
    ----------
    threshold_results : dict
        {gap_ns : np.array of durations in ns}
        from run_threshold_sensitivity()
    thresholds_ns     : list of float
        Gap tolerances tested
    timepoints        : list of float
        Timepoints to evaluate S(t) at (ns)
    label             : str
        Label for reporting
    """
    print(f"=== Survival Function S(t) — {label} ===")
    print()
    print(f"S(t) = fraction of events with duration ≥ t")
    print()

    header = f"{'t (ns)':<12}"
    for gap_ns in thresholds_ns:
        col = "std" if gap_ns == 0.0 else f"{gap_ns}ns"
        header += f"{col:>10}"
    print(header)
    print("-" * (12 + 10 * len(thresholds_ns)))

    for t in timepoints:
        row = f"{t:<12.1f}"
        for gap_ns in thresholds_ns:
            durations = threshold_results[gap_ns]
            survival = np.mean(durations >= t)
            row += f"{survival:>10.4f}"
        print(row)

    print()


def print_single_frame_fractions(threshold_results: dict,
                                  thresholds_ns: list,
                                  frame_duration_ns: float,
                                  label: str) -> None:
    """
    Print single-frame event fraction per gap tolerance.

    Parameters
    ----------
    threshold_results : dict
        {gap_ns : np.array of durations in ns}
    thresholds_ns     : list of float
        Gap tolerances tested
    frame_duration_ns : float
        Duration of one frame in ns
        → defines what counts as single-frame event
    label             : str
        Label for reporting
    """
    print(f"=== Single Frame Events — {label} ===")
    print()
    print(f"Single frame duration : {frame_duration_ns} ns")
    print()
    print(f"{'Threshold':<15} {'N single':>10} "
          f"{'N total':>10} {'Fraction':>10}")
    print("-" * 48)

    for gap_ns in thresholds_ns:
        durations = threshold_results[gap_ns]
        n_single = np.sum(
            np.isclose(durations, frame_duration_ns))
        n_total = len(durations)
        pct_single = 100 * n_single / n_total
        label_str = ("standard" if gap_ns == 0.0
                     else f"{gap_ns} ns")

        print(f"{label_str:<15} {n_single:>10,} "
              f"{n_total:>10,} {pct_single:>9.1f}%")

    print()


def report_censoring_summary(summary: dict,
                              label: str) -> None:
    """
    Print a single replicate's censoring summary.

    Thin printing wrapper around
    metrics.duration.compute_censoring_summary() — split out
    so the counting logic (metrics/) and the reporting (here)
    can be tested/reused independently.

    Parameters
    ----------
    summary : dict
        Output of compute_censoring_summary()
    label   : str
        Label for reporting
    """
    print(f"  {label} : "
          f"pairs {summary['n_pairs']:>5}  "
          f"spanning {summary['n_spanning']:>4}  "
          f"left_cens {summary['n_left_cens']:>4}  "
          f"right_cens {summary['n_right_cens']:>4}  "
          f"only_cens {summary['n_only_cens']:>4}  "
          f"cens_frac {100*summary['cens_frac']:>5.1f}%")
