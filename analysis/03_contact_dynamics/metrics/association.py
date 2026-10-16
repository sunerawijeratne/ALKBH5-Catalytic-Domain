"""
metrics/association.py

Detects when a pair persistently joins the condensate
(association onset), used for the stationarity check.
"""

import numpy as np


def find_association_start(h: np.ndarray,
                            window: int,
                            threshold: float) -> int:
    """
    Find the first frame where a pair persistently
    joins the condensate.

    Uses a rolling mean contact fraction. The pair is
    considered associated from the first frame where
    the rolling mean exceeds threshold.

    Parameters
    ----------
    h         : np.ndarray
        Boolean contact timeseries (n_frames,)
    window    : int
        Rolling window size in frames
    threshold : float
        Minimum mean occupancy in window

    Returns
    -------
    start_frame : int or None
        First frame of persistent association.
        None if pair never persistently associates.
    """
    rolling = np.convolve(h.astype(float),
                           np.ones(window) / window,
                           mode='valid')
    persistent = np.where(rolling >= threshold)[0]

    if len(persistent) == 0:
        return None

    return int(persistent[0])
