"""
metrics/simultaneous_contacts.py

Chain-level "how many condensate partners at once" metrics:
raw simultaneous contact count, and a version normalized by
available partners.
"""

import numpy as np


def build_contact_partners_per_frame(contact_timeseries: dict,
                                      n_frames: int,
                                      prot_indices: list) -> list:
    """
    Build, for each frame, the set of chains each protein
    chain is in contact with.

    Parameters
    ----------
    contact_timeseries : dict
        (i,j) → bool array (n_frames,)
    n_frames            : int
    prot_indices         : list of int

    Returns
    -------
    contacts_at : list of dict
        contacts_at[t][i] = set of chains in contact with
        chain i at frame t
    """
    contacts_at = [
        {i: set() for i in prot_indices}
        for t in range(n_frames)]

    for (i, j), h in contact_timeseries.items():
        for t in np.where(h)[0]:
            contacts_at[t][i].add(j)
            contacts_at[t][j].add(i)

    return contacts_at


def compute_mean_simultaneous_contacts(contact_timeseries: dict,
                                        chain_membership: np.ndarray,
                                        frame_duration_ns: float,
                                        label: str) -> dict:
    """
    Compute mean number of simultaneous contact partners per
    protein chain while in condensate (raw, un-normalized
    count).

    Parameters
    ----------
    contact_timeseries : dict
        (i,j) → bool array (n_frames,)
    chain_membership   : np.ndarray
        shape (n_frames, n_chains)
    frame_duration_ns  : float
        Duration of each frame in ns (unused in the
        computation itself; kept for interface consistency
        with the normalized version)
    label              : str
        Label for reporting

    Returns
    -------
    results : dict
        mean_contacts       : float
        median_contacts      : float
        per_chain_contacts   : np.ndarray
        n_chains_used        : int
        n_chains_skip        : int
        prot_indices         : list
            Full list of protein indices considered
        used_indices          : list
            Indices actually contributing to per_chain_contacts,
            in the same order — use this (not prot_indices)
            for positional lookups like argmax/argmin
    """
    n_frames = chain_membership.shape[0]

    prot_indices = sorted(set(
        idx for pair in contact_timeseries.keys()
        for idx in pair))
    n_chains = len(prot_indices)

    contacts_at = build_contact_partners_per_frame(
        contact_timeseries, n_frames, prot_indices)

    per_chain_contacts = []
    used_indices = []
    n_chains_used = 0
    n_chains_skip = 0

    for i in prot_indices:

        condensate_frames = np.where(chain_membership[:, i])[0]

        if len(condensate_frames) == 0:
            n_chains_skip += 1
            continue

        n_contacts_per_frame = np.array([
            len(contacts_at[t][i])
            for t in condensate_frames])

        per_chain_contacts.append(n_contacts_per_frame.mean())
        used_indices.append(i)
        n_chains_used += 1

    per_chain_contacts = np.array(per_chain_contacts)
    mean_contacts = per_chain_contacts.mean()

    print(f"  === {label} ===")
    print(f"  Protein chains    : {n_chains} "
          f"(indices {prot_indices[0]}-{prot_indices[-1]})")
    print(f"  Chains used       : {n_chains_used}")
    print(f"  Chains skipped    : {n_chains_skip}")
    print(f"  Mean contacts     : {mean_contacts:.4f} partners/chain")
    print(f"  Median contacts   : {np.median(per_chain_contacts):.4f} partners/chain")
    print(f"  Max contacts      : {per_chain_contacts.max():.4f}")
    print(f"  Min contacts      : {per_chain_contacts.min():.4f}")
    print(f"  CV                : {100*per_chain_contacts.std()/mean_contacts:.1f}%")
    print()

    return {
        "mean_contacts": mean_contacts,
        "median_contacts": np.median(per_chain_contacts),
        "per_chain_contacts": per_chain_contacts,
        "n_chains_used": n_chains_used,
        "n_chains_skip": n_chains_skip,
        "prot_indices": prot_indices,
        "used_indices": used_indices,
    }


def compute_normalized_simultaneous_contacts(contact_timeseries: dict,
                                              chain_membership: np.ndarray,
                                              frame_duration_ns: float,
                                              label: str) -> dict:
    """
    Compute normalized simultaneous contact fraction per
    protein chain while in condensate.

    For each protein chain i at each condensate frame t:
        norm_contacts_i(t) = n_contacts_i(t) /
                             (prot_in_condensate(t) - 1)
    averaged across condensate frames, then across chains.

    This normalization removes the condensate-size confound:
    systems with fewer protein chains in condensate have
    fewer available partners, so raw contact count would be
    lower even at identical contact propensity.

    Parameters
    ----------
    contact_timeseries : dict
        (i,j) → bool array (n_frames,)
    chain_membership   : np.ndarray
        shape (n_frames, n_chains)
        cm[t, i] = True if chain i in condensate
    frame_duration_ns  : float
        Duration of each frame in ns (not used in the
        computation; kept for interface consistency)
    label              : str
        Label for reporting

    Returns
    -------
    results : dict
        mean_norm_contacts   : float
        median_norm_contacts : float
        per_chain_norm       : np.ndarray
        n_chains_used         : int
        n_chains_skip         : int
        prot_indices          : list
        used_indices           : list
            Use this, not prot_indices, for positional lookups
    """
    n_frames = chain_membership.shape[0]

    prot_indices = sorted(set(
        idx for pair in contact_timeseries.keys()
        for idx in pair))
    n_chains = len(prot_indices)

    contacts_at = build_contact_partners_per_frame(
        contact_timeseries, n_frames, prot_indices)

    prot_in_condensate = chain_membership[:, prot_indices].sum(axis=1)

    per_chain_norm = []
    used_indices = []
    n_chains_used = 0
    n_chains_skip = 0

    for i in prot_indices:

        condensate_frames = np.where(chain_membership[:, i])[0]

        if len(condensate_frames) == 0:
            n_chains_skip += 1
            continue

        norm_per_frame = []

        for t in condensate_frames:
            n_contacts = len(contacts_at[t][i])
            n_available = prot_in_condensate[t] - 1

            if n_available <= 0:
                continue

            norm_per_frame.append(n_contacts / n_available)

        if len(norm_per_frame) == 0:
            n_chains_skip += 1
            continue

        per_chain_norm.append(np.mean(norm_per_frame))
        used_indices.append(i)
        n_chains_used += 1

    per_chain_norm = np.array(per_chain_norm)
    mean_norm_contacts = per_chain_norm.mean()

    print(f"  === {label} ===")
    print(f"  Protein chains    : {n_chains} "
          f"(indices {prot_indices[0]}-{prot_indices[-1]})")
    print(f"  Chains used       : {n_chains_used}")
    print(f"  Chains skipped    : {n_chains_skip}")
    print(f"  Mean norm contacts: {mean_norm_contacts:.4f} "
          f"(fraction of available partners)")
    print(f"  Median            : {np.median(per_chain_norm):.4f}")
    print(f"  Max               : {per_chain_norm.max():.4f}")
    print(f"  Min               : {per_chain_norm.min():.4f}")
    print(f"  CV                : {100*per_chain_norm.std()/mean_norm_contacts:.1f}%")
    print()

    return {
        "mean_norm_contacts": mean_norm_contacts,
        "median_norm_contacts": np.median(per_chain_norm),
        "per_chain_norm": per_chain_norm,
        "n_chains_used": n_chains_used,
        "n_chains_skip": n_chains_skip,
        "prot_indices": prot_indices,
        "used_indices": used_indices,
    }
