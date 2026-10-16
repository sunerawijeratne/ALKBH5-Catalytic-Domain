"""
diagnostics/general.py

QC / inspection functions that operate on raw contact
timeseries directly — no dependency on any specific
metric (ACF, association, or future ones). Any new metric
family can reuse these as-is.
"""

import numpy as np


def report_occupancy(timeseries_dict: dict,
                      label: str,
                      min_occupancy: float) -> None:
    """
    Print occupancy distribution for a timeseries dict.

    Parameters
    ----------
    timeseries_dict : dict
        (i,j) → bool array (n_frames,)
    label           : str
        Label for reporting
    min_occupancy   : float
        Threshold used for filtering
        Reported in output for transparency
    """
    occupancies = np.array([
        np.mean(h)
        for h in timeseries_dict.values()])

    print(f"=== Occupancy Distribution — {label} ===")
    print()
    print(f"Total pairs      : {len(timeseries_dict):,}")
    print(f"Example keys     : "
          f"{list(timeseries_dict.keys())[:3]}")
    print()
    print(f"{'Metric':<30} {'Value':>10}")
    print("-" * 42)
    print(f"{'Mean occupancy':<30} "
          f"{occupancies.mean():>10.4f}")
    print(f"{'Median occupancy':<30} "
          f"{np.median(occupancies):>10.4f}")
    print(f"{'Max occupancy':<30} "
          f"{occupancies.max():>10.4f}")
    print(f"{'Min occupancy':<30} "
          f"{occupancies.min():>10.4f}")
    print()
    print(f"{'Pairs > MIN_OCCUPANCY':<30} "
          f"{np.sum(occupancies > min_occupancy):>10,}")
    print(f"{'Pairs > 0.01 occupancy':<30} "
          f"{np.sum(occupancies > 0.01):>10,}")
    print(f"{'Pairs with zero contact':<30} "
          f"{np.sum(occupancies == 0):>10,}")
    print()


def visualize_contact_pattern(timeseries_dict: dict,
                               frame_duration_ns: float,
                               label: str,
                               chunk_size: int = 50
                               ) -> None:
    """
    Visualize contact pattern for highest occupancy pair.

    Note: events listed here are RAW (no gap merging) —
    gap merging is applied separately in ACF analysis.

    Parameters
    ----------
    timeseries_dict  : dict
        (i,j) → bool array (n_frames,)
    frame_duration_ns: float
        Frame duration in ns
    label            : str
        Label for reporting
    chunk_size       : int
        Frames per printed row
    """
    # ── Find highest occupancy pair ───────────────────────
    pair = max(timeseries_dict,
               key=lambda k: np.mean(timeseries_dict[k]))
    h = timeseries_dict[pair]
    n = len(h)

    print(f"=== Contact Pattern — {label} ===")
    print()
    print(f"Pair       : {pair}")
    print(f"Occupancy  : {np.mean(h):.4f}")
    print(f"N frames   : {n}")
    print()

    # ── Print binary pattern in chunks ────────────────────
    print(f"Contact pattern (1=contact, 0=no contact):")
    print()
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = h[start:end].astype(int)
        pct = np.mean(chunk) * 100
        print(f"  Frames {start:>4}-{end-1:<4} : "
              f"{''.join(str(x) for x in chunk)}  "
              f"({pct:.0f}%)")

    print()

    # ── Extract contact events (raw, no gap merging) ──────
    print(f"Note: events below are RAW — no gap merging")
    print(f"      gap merging applied in ACF analysis")
    print()

    in_contact = False
    event_start = None
    events = []

    for t, contact in enumerate(h):
        if contact and not in_contact:
            event_start = t
            in_contact = True
        elif not contact and in_contact:
            events.append((event_start,
                           t - 1,
                           t - event_start))
            in_contact = False

    # ── Handle contact at last frame ──────────────────────
    if in_contact:
        events.append((event_start,
                       n - 1,
                       n - event_start))

    # ── Report events ─────────────────────────────────────
    print(f"Contact events : {len(events)}")
    print()
    print(f"{'Event':<8} {'Start':>8} {'End':>8} "
          f"{'Frames':>8} {'Duration (ns)':>14}")
    print("-" * 50)

    for i, (start, end, duration) in enumerate(events):
        print(f"{i:<8} {start:>8} {end:>8} "
              f"{duration:>8} "
              f"{duration * frame_duration_ns:>14.2f}")
    print()
