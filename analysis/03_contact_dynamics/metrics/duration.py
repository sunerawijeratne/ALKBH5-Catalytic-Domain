"""
metrics/duration.py

Contact event extraction and duration statistics.
"""

import numpy as np
from tqdm import tqdm


def find_contact_runs(timeseries: np.ndarray) -> tuple:
    """
    Find contiguous runs of True values in a boolean array.

    Parameters
    ----------
    timeseries : np.ndarray
        Boolean array shape (n_frames,)

    Returns
    -------
    starts : np.ndarray
        Frame index where each run begins (inclusive)
    ends   : np.ndarray
        Frame index where each run ends (exclusive) —
        i.e. the run occupies timeseries[start:end]
    """
    padded = np.concatenate([[False], timeseries.astype(bool), [False]])
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return starts, ends


def extract_contact_events(timeseries: np.ndarray,
                            frame_dt_ps: float) -> dict:
    """
    Extract contiguous contact events from a boolean timeseries.

    A contact event is a continuous stretch of True values.
    Events are classified as:
        complete     : fully observed within window
        left_cens    : ongoing at frame 0 (start unknown)
        right_cens   : ongoing at last frame (end unknown)
        spanning     : contact persists entire trajectory

    Parameters
    ----------
    timeseries  : np.ndarray
        Boolean array shape (n_frames,)
        True = chains in contact at that frame
    frame_dt_ps : float
        Time interval between frames in picoseconds

    Returns
    -------
    events : dict
        complete      : list of float
                        durations (ps) of complete events
        left_cens     : float or None
                        duration (ps) of left-censored event
        right_cens    : float or None
                        duration (ps) of right-censored event
        spanning      : bool
                        True if contact persists entire trajectory
        n_complete    : int
                        number of complete events
        total_time_ps : float
                        total contact time in ps
        total_time_ns : float
                        total contact time in ns

    Raises
    ------
    ValueError : if timeseries is not a 1D boolean array

    Notes
    -----
    - Assumes uniform frame spacing
    - Left and right censored events excluded from complete
    - If all values True → marked as spanning, no decomposition
    """
    events = {
        "complete": [],
        "left_cens": None,
        "right_cens": None,
        "spanning": False,
        "n_complete": 0,
        "total_time_ps": 0.0,
        "total_time_ns": 0.0,
    }

    if timeseries.ndim != 1 or timeseries.dtype != bool:
        raise ValueError(
            "timeseries must be a 1D boolean array")

    n = len(timeseries)

    if np.all(timeseries):
        events["spanning"] = True
        events["total_time_ps"] = n * frame_dt_ps
        events["total_time_ns"] = events["total_time_ps"] / 1000
        return events

    starts, ends = find_contact_runs(timeseries)

    for start, end in zip(starts, ends):
        duration_ps = (end - start) * frame_dt_ps

        if start == 0:
            events["left_cens"] = duration_ps
        elif end == n:
            events["right_cens"] = duration_ps
        else:
            events["complete"].append(duration_ps)

    events["n_complete"] = len(events["complete"])
    events["total_time_ps"] = (
        sum(events["complete"]) +
        (events["left_cens"] or 0.0) +
        (events["right_cens"] or 0.0))
    events["total_time_ns"] = events["total_time_ps"] / 1000

    return events


def aggregate_contact_events(timeseries: np.ndarray,
                              frame_dt_ps: float,
                              gap_ns: float) -> dict:
    """
    Extract contact events with gap tolerance.

    Short gaps between consecutive contact events are
    merged into a single event — treating them as
    boundary oscillations rather than true dissociation.

    Parameters
    ----------
    timeseries  : np.ndarray
        Boolean array shape (n_frames,)
        True = chains in contact at that frame
    frame_dt_ps : float
        Time interval between frames in picoseconds
    gap_ns      : float
        Maximum gap duration (ns) to merge across
        Gaps shorter than this are filled and events merged

    Returns
    -------
    events : dict
        Same structure as extract_contact_events:
        complete, left_cens, right_cens, spanning,
        n_complete, total_time_ps, total_time_ns

    Notes
    -----
    - gap_ns = 0.0 → no merging (same as extract_contact_events)
    - gap tolerance converts to frames:
      gap_frames = round(gap_ns * 1000 / frame_dt_ps)
    - merging fills gap frames with True before
      calling extract_contact_events
    - Uses round() instead of int() to avoid truncation
      for non-integer frame conversions
    """
    gap_frames = round(gap_ns * 1000 / frame_dt_ps)

    merged = timeseries.copy()

    if gap_frames > 0:
        starts, ends = find_contact_runs(timeseries)

        for k in range(1, len(starts)):
            gap = starts[k] - ends[k - 1]
            if gap <= gap_frames:
                merged[ends[k - 1]:starts[k]] = True

    return extract_contact_events(merged, frame_dt_ps)


def compute_durations(cts: dict,
                       frame_dt_ps: float,
                       gap_ns: float = 0.0,
                       min_occ: float = 0.05) -> np.ndarray:
    """
    Compute complete contact event durations for all pairs.

    Parameters
    ----------
    cts         : dict
        (i,j) → bool array (n_frames,)
        contact timeseries
    frame_dt_ps : float
        Frame duration in picoseconds
    gap_ns      : float
        Gap tolerance in ns for merging events
        0.0 = no merging (standard)
    min_occ     : float
        Minimum contact fraction to include pair
        pairs below this threshold are excluded

    Returns
    -------
    durations : np.ndarray
        Array of complete event durations in nanoseconds
        excludes left/right censored and spanning events
    """
    durations = []

    for pair, h in cts.items():

        if np.mean(h) < min_occ:
            continue

        if gap_ns == 0.0:
            result = extract_contact_events(
                h.astype(bool), frame_dt_ps)
        else:
            result = aggregate_contact_events(
                h.astype(bool), frame_dt_ps, gap_ns)

        if result["n_complete"] > 0:
            durations.extend(result["complete"])

    return np.array(durations) / 1000


def compute_gap_distribution(timeseries_dict: dict,
                              label: str,
                              frame_duration_ns: float) -> np.ndarray:
    """
    Compute gap length distribution across all chain pairs.

    Parameters
    ----------
    timeseries_dict  : dict
        (i,j) → bool array (n_frames,)
    label            : str
        Label for reporting (e.g. "PP" or "Unit")
    frame_duration_ns: float
        Duration of each frame in ns

    Returns
    -------
    all_gaps : np.ndarray
        Array of gap lengths in frames
    """
    all_gaps = []

    for pair, ts in tqdm(timeseries_dict.items(),
                          desc=f"Gap distribution ({label})",
                          total=len(timeseries_dict)):

        if np.sum(ts) == 0:
            continue

        starts, ends = find_contact_runs(ts.astype(bool))

        for k in range(1, len(starts)):
            gap = starts[k] - ends[k - 1]
            all_gaps.append(gap)

    return np.array(all_gaps)


def compute_censoring_summary(cts: dict,
                               frame_dt_ps: float,
                               gap_ns: float,
                               min_occ: float) -> dict:
    """
    Count spanning / left-censored / right-censored / complete
    events for all pairs above min_occ, for a single replicate.

    Lifted from the original notebook's "BLOCK — CENSORED EVENT
    VERIFICATION" inline loop into a function, so it can be
    called per-condition without duplicating the per-pair
    counting logic. Logic unchanged.

    Parameters
    ----------
    cts         : dict
        (i,j) → bool array (n_frames,)
    frame_dt_ps : float
        Frame duration in picoseconds
    gap_ns      : float
        Gap tolerance used for event aggregation
    min_occ     : float
        Minimum contact fraction to include a pair

    Returns
    -------
    summary : dict
        n_pairs, n_spanning, n_left_cens, n_right_cens,
        n_only_cens, n_complete, n_cens, cens_frac
    """
    n_pairs_checked = 0
    n_spanning = 0
    n_left_cens = 0
    n_right_cens = 0
    n_only_cens = 0
    n_complete_total = 0
    n_cens_total = 0

    for pair, h in cts.items():

        if np.mean(h) < min_occ:
            continue

        n_pairs_checked += 1

        result = aggregate_contact_events(
            h.astype(bool), frame_dt_ps, gap_ns)

        is_spanning = result["spanning"]
        has_left_cens = result["left_cens"] is not None
        has_right_cens = result["right_cens"] is not None
        n_complete = result["n_complete"]

        if is_spanning:
            n_spanning += 1

        if has_left_cens:
            n_left_cens += 1
            n_cens_total += 1

        if has_right_cens:
            n_right_cens += 1
            n_cens_total += 1

        n_complete_total += n_complete

        if n_complete == 0:
            n_only_cens += 1

    total_events = n_complete_total + n_cens_total
    cens_frac = (n_cens_total / total_events
                 if total_events > 0 else 0.0)

    return {
        "n_pairs": n_pairs_checked,
        "n_spanning": n_spanning,
        "n_left_cens": n_left_cens,
        "n_right_cens": n_right_cens,
        "n_only_cens": n_only_cens,
        "n_complete": n_complete_total,
        "n_cens": n_cens_total,
        "cens_frac": cens_frac,
    }


def compute_events_per_chain(chain_membership: np.ndarray,
                              prot_indices: list,
                              n_events: int) -> float:
    """
    Normalize total contact events by mean number of protein
    chains present in the condensate.

    Parameters
    ----------
    chain_membership : np.ndarray
        shape (n_frames, n_total_indices); entry is truthy if
        that chain index is present in the condensate at that
        frame
    prot_indices     : list of int
        Indices (columns of chain_membership) corresponding to
        the protein chains involved in the timeseries being
        normalized
    n_events         : int
        Total number of complete contact events (e.g. from
        compute_durations(...) via len(durations))

    Returns
    -------
    events_per_chain : float
    """
    mean_chains = chain_membership[:, prot_indices].sum(axis=1).mean()
    return n_events / mean_chains
