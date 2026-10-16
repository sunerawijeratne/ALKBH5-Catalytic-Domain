"""
diagnostics/simultaneous_contacts.py

QC / validation functions for chain-membership-based metrics
(simultaneous contacts, unique partners). These validate the
core assumption those metrics depend on — that protein
indices derived from contact_timeseries keys correctly map
onto chain_membership columns — before trusting the metric
functions on real data.
"""

import numpy as np


def report_chain_membership_bounds(chain_membership: np.ndarray,
                                    prot_indices: list) -> bool:
    """
    Verify protein indices fall within chain_membership's
    column bounds, and report basic condensate-size summary
    statistics.

    Parameters
    ----------
    chain_membership : np.ndarray
        shape (n_frames, n_chains)
    prot_indices       : list of int

    Returns
    -------
    within_bounds : bool
    """
    print(f"=== Chain Membership ===")
    print(f"Shape            : {chain_membership.shape}")
    print(f"  (n_frames, n_chains)")
    print()

    condensate_size = chain_membership.sum(axis=1)
    print(f"Condensate size (all chains) per frame:")
    print(f"  Mean   : {condensate_size.mean():.1f} chains")
    print(f"  Median : {np.median(condensate_size):.1f} chains")
    print(f"  Min    : {condensate_size.min()} chains")
    print(f"  Max    : {condensate_size.max()} chains")
    print()

    prot_in_condensate = chain_membership[:, prot_indices].sum(axis=1)
    print(f"Protein chains in condensate per frame:")
    print(f"  Mean   : {prot_in_condensate.mean():.1f} chains")
    print(f"  Median : {np.median(prot_in_condensate):.1f} chains")
    print(f"  Min    : {prot_in_condensate.min()} chains")
    print(f"  Max    : {prot_in_condensate.max()} chains")
    print()

    print(f"Mean fraction of protein chains in condensate:")
    print(f"  {prot_in_condensate.mean() / len(prot_indices):.4f}")
    print()

    max_prot_idx = max(prot_indices)
    n_cm_cols = chain_membership.shape[1]
    within_bounds = max_prot_idx < n_cm_cols

    if within_bounds:
        print(f"✅ Protein indices within chain_membership bounds")
    else:
        print(f"❌ Protein indices exceed chain_membership bounds ⚠️")
        print(f"   max index : {max_prot_idx}")
        print(f"   max col   : {n_cm_cols - 1}")
    print()

    return within_bounds


def run_sanity_checks(result: dict,
                       value_key: str,
                       expected_n_chains: int,
                       expected_range: tuple,
                       max_cv: float) -> bool:
    """
    Run a pre-registered set of pass/fail sanity checks on a
    test-replicate result, before trusting the metric across
    the full production loop.

    NOTE: expected_range and max_cv were calibrated against
    one specific test replicate (holo_wDNA, 400K, rep1) in the
    original notebook. If reused across different conditions,
    a legitimate failure just means that condition's biology
    differs from the test replicate — not necessarily a bug.
    Consider loosening to a physical-plausibility check (e.g.
    0 <= value <= 1 for a fraction) if reusing this across
    conditions that are expected to differ.

    Parameters
    ----------
    result             : dict
        Output of a compute_*_contacts / compute_unique_*
        function
    value_key          : str
        Key for the mean value to check, e.g.
        "mean_norm_contacts"
    expected_n_chains  : int
        Expected n_chains_used
    expected_range     : tuple of (float, float)
        (low, high) bounds for the mean value
    max_cv             : float
        Maximum acceptable coefficient of variation, as a
        percentage

    Returns
    -------
    all_passed : bool
    """
    mean_val = result[value_key]
    per_chain_key = [k for k in result if k.startswith("per_chain")][0]
    cv = 100 * result[per_chain_key].std() / mean_val

    checks = {
        f"N chains used = {expected_n_chains}":
            result["n_chains_used"] == expected_n_chains,
        "N chains skipped = 0":
            result.get("n_chains_skip", 0) == 0,
        f"Mean in range {expected_range[0]}-{expected_range[1]}":
            expected_range[0] < mean_val < expected_range[1],
        f"CV < {max_cv}%":
            cv < max_cv,
    }

    for check, passed in checks.items():
        print(f"  {'✅' if passed else '❌'} {check}")
    print()

    all_passed = all(checks.values())
    if all_passed:
        print(f"✅ All checks passed")
    else:
        print(f"⚠️  Some checks failed — review before proceeding")
    print()

    return all_passed


def report_per_chain_distribution(per_chain: np.ndarray,
                                   used_indices: list) -> None:
    """
    Print percentile distribution and most/least-connected
    chain for a per-chain metric array.

    Parameters
    ----------
    per_chain     : np.ndarray
    used_indices  : list of int
        Indices aligned with per_chain (use the function's
        returned `used_indices`, not `prot_indices`, to avoid
        the misalignment issue documented in
        metrics/simultaneous_contacts.py)
    """
    print(f"=== Per-Chain Distribution ===")
    print()
    print(f"{'Percentile':<15} {'Value':>10}")
    print("-" * 27)
    for pct in [5, 25, 50, 75, 95]:
        print(f"  {pct}th          : {np.percentile(per_chain, pct):.4f}")
    print()
    print(f"Most connected chain   : {per_chain.max():.4f} "
          f"(chain idx {used_indices[per_chain.argmax()]})")
    print(f"Least connected chain  : {per_chain.min():.4f} "
          f"(chain idx {used_indices[per_chain.argmin()]})")
