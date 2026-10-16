"""
metrics/unique_partners.py
 
Chain-level "how many distinct partners over the whole
trajectory" metrics: raw unique partner count, and a version
normalized by frames spent in the condensate (partner
turnover rate).
 
Both functions exclude chains never present in the condensate.
"""
 
import numpy as np
 
 
def build_unique_partners(contact_timeseries: dict,
                           chain_membership: np.ndarray,
                           prot_indices: list) -> dict:
    """
    Find, for each protein chain, the set of chains it
    contacted at least once while both chains were in the
    condensate simultaneously.
 
    Parameters
    ----------
    contact_timeseries : dict
        (i,j) → bool array (n_frames,)
    chain_membership   : np.ndarray
        shape (n_frames, n_chains)
    prot_indices        : list of int
 
    Returns
    -------
    unique_partners : dict
        {chain_index: set of partner chain indices}
    """
    unique_partners = {i: set() for i in prot_indices}
 
    for (i, j), ts in contact_timeseries.items():
 
        contact_frames = np.where(ts)[0]
        if len(contact_frames) == 0:
            continue
 
        both_in = (chain_membership[contact_frames, i] &
                   chain_membership[contact_frames, j])
 
        if np.any(both_in):
            unique_partners[i].add(j)
            unique_partners[j].add(i)
 
    return unique_partners
 
 
def compute_unique_partners(contact_timeseries: dict,
                             chain_membership: np.ndarray,
                             label: str) -> dict:
    """
    Compute number of unique contact partners per protein
    chain over the entire trajectory.
 
    Only counts partners where both chains were in condensate
    simultaneously at contact time. Chains never in the
    condensate are excluded entirely (not counted as 0) — see
    module docstring for why this was fixed relative to the
    original notebook.
 
    Parameters
    ----------
    contact_timeseries : dict
        (i,j) → bool array (n_frames,)
    chain_membership   : np.ndarray
        shape (n_frames, n_chains)
    label              : str
 
    Returns
    -------
    results : dict
        mean_unique      : float
        median_unique    : float
        per_chain_unique : np.ndarray
        n_chains_used     : int
        n_chains_skip     : int
        prot_indices       : list
            Full list of protein indices considered
        used_indices        : list
            Indices actually contributing to per_chain_unique,
            in the same order — use this, not prot_indices,
            for positional lookups like argmax/argmin
    """
    prot_indices = sorted(set(
        idx for pair in contact_timeseries.keys()
        for idx in pair))
    n_chains = len(prot_indices)
 
    unique_partners = build_unique_partners(
        contact_timeseries, chain_membership, prot_indices)
 
    per_chain_unique = []
    used_indices = []
    n_chains_used = 0
    n_chains_skip = 0
 
    for i in prot_indices:
 
        frames_in_condensate = np.sum(chain_membership[:, i])
 
        if frames_in_condensate == 0:
            n_chains_skip += 1
            continue
 
        per_chain_unique.append(len(unique_partners[i]))
        used_indices.append(i)
        n_chains_used += 1
 
    per_chain_unique = np.array(per_chain_unique)
    mean_unique = per_chain_unique.mean()
 
    print(f"  === {label} ===")
    print(f"  Protein chains : {n_chains}")
    print(f"  Chains used    : {n_chains_used}")
    print(f"  Chains skipped : {n_chains_skip}")
    print(f"  Mean unique    : {mean_unique:.2f} partners/chain")
    print(f"  Median         : {np.median(per_chain_unique):.2f}")
    print(f"  Max            : {per_chain_unique.max()}")
    print(f"  Min            : {per_chain_unique.min()}")
    print(f"  CV             : {100*per_chain_unique.std()/mean_unique:.1f}%")
    print()
 
    return {
        "mean_unique": mean_unique,
        "median_unique": np.median(per_chain_unique),
        "per_chain_unique": per_chain_unique,
        "n_chains_used": n_chains_used,
        "n_chains_skip": n_chains_skip,
        "prot_indices": prot_indices,
        "used_indices": used_indices,
    }
 
 
def compute_unique_partners_per_frame(contact_timeseries: dict,
                                       chain_membership: np.ndarray,
                                       label: str) -> dict:
    """
    Compute unique contact partners per condensate frame for
    each protein chain (partner turnover rate). Higher value
    = faster partner switching = more dynamic condensate.
 
    Chains never in the condensate ARE excluded here (unlike
    compute_unique_partners()) — see module docstring.
 
    Parameters
    ----------
    contact_timeseries : dict
        (i,j) → bool array (n_frames,)
    chain_membership   : np.ndarray
        shape (n_frames, n_chains)
    label              : str
 
    Returns
    -------
    results : dict
        mean_rate      : float
        median_rate    : float
        per_chain_rate : np.ndarray
        n_chains_used   : int
        n_chains_skip   : int
        prot_indices     : list
            Full list of protein indices considered
        used_indices      : list
            Indices actually contributing to per_chain_rate,
            in the same order — use this, not prot_indices,
            for positional lookups like argmax/argmin
    """
    prot_indices = sorted(set(
        idx for pair in contact_timeseries.keys()
        for idx in pair))
    n_chains = len(prot_indices)
 
    unique_partners = build_unique_partners(
        contact_timeseries, chain_membership, prot_indices)
 
    per_chain_rate = []
    used_indices = []
    n_chains_used = 0
    n_chains_skip = 0
 
    for i in prot_indices:
 
        frames_in_condensate = np.sum(chain_membership[:, i])
 
        if frames_in_condensate == 0:
            n_chains_skip += 1
            continue
 
        n_unique = len(unique_partners[i])
        rate_i = n_unique / frames_in_condensate
 
        per_chain_rate.append(rate_i)
        used_indices.append(i)
        n_chains_used += 1
 
    per_chain_rate = np.array(per_chain_rate)
    mean_rate = per_chain_rate.mean()
 
    print(f"  === {label} ===")
    print(f"  Protein chains : {n_chains}")
    print(f"  Chains used    : {n_chains_used}")
    print(f"  Chains skipped : {n_chains_skip}")
    print(f"  Mean rate      : {mean_rate:.5f} unique partners/condensate frame")
    print(f"  Median         : {np.median(per_chain_rate):.5f}")
    print(f"  Max            : {per_chain_rate.max():.5f}")
    print(f"  Min            : {per_chain_rate.min():.5f}")
    print(f"  CV             : {100*per_chain_rate.std()/mean_rate:.1f}%")
    print()
 
    return {
        "mean_rate": mean_rate,
        "median_rate": np.median(per_chain_rate),
        "per_chain_rate": per_chain_rate,
        "n_chains_used": n_chains_used,
        "n_chains_skip": n_chains_skip,
        "prot_indices": prot_indices,
        "used_indices": used_indices,
    }