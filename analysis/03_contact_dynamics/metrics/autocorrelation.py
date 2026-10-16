"""
metrics/autocorrelation.py

Per-pair autocorrelation function (ACF) for boolean
contact timeseries.
"""

import numpy as np


def autocorrelation(h: np.ndarray) -> np.ndarray:
    """
    Compute the normalized autocorrelation function (ACF)
    of a boolean contact timeseries.

    The ACF measures how long the condensate retains
    memory of its contact state — given that two chains
    are in contact at time t, how correlated is their
    contact state at time t + tau?

    The timeseries is mean-subtracted before correlation,
    so the ACF measures fluctuations around the mean
    contact probability rather than absolute contact.

    Parameters
    ----------
    h : np.ndarray
        Boolean or float array of shape (n_frames,)
        True/1 = chains in contact at that frame
        False/0 = chains not in contact

    Returns
    -------
    acf : np.ndarray
        Normalized ACF of shape (n_frames,)
        acf[0]   = 1.0 by definition
        acf[tau] = correlation at lag tau
        acf → 0  as tau → decorrelation timescale

    Notes
    -----
    - Returns zeros if variance < 1e-6
      (pair always or never in contact → no fluctuations)
    - Normalized by acf[0] so acf[0] = 1.0 always
    - Uses direct summation O(n²) — suitable for
      moderate n_frames; for very long trajectories
      consider FFT-based implementation
    """
    h = h.astype(float)
    h = h - np.mean(h)       # mean subtraction
    var = np.var(h)

    # ── Constant timeseries → no fluctuations ─────────────
    if var < 1e-6:
        return np.zeros(len(h))

    n = len(h)
    c = np.zeros(n)

    # ── Direct summation over all lags ────────────────────
    for tau in range(n):
        c[tau] = np.mean(h[:n-tau] * h[tau:])

    # ── Normalize so c[0] = 1.0 ──────────────────────────
    return c / c[0]
