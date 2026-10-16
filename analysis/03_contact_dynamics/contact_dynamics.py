"""
contact_dynamics.py

Single point of access for contact-dynamics metrics.
Import this module and call cd.autocorrelation(...),
cd.compute_average_acf(...), etc. — the individual metric
implementations live in metrics/, documented and testable
on their own, but are all reachable from here.

    from contact_analysis import contact_dynamics as cd
    acf = cd.autocorrelation(h)
"""

from .metrics.autocorrelation import autocorrelation
from .metrics.acf_averaging import compute_average_acf, acf_in_bin
from .metrics.association import find_association_start
from .metrics.duration import (
    find_contact_runs,
    extract_contact_events,
    aggregate_contact_events,
    compute_durations,
    compute_gap_distribution,
    compute_censoring_summary,
    compute_events_per_chain,
)
from .metrics.simultaneous_contacts import (
    build_contact_partners_per_frame,
    compute_mean_simultaneous_contacts,
    compute_normalized_simultaneous_contacts,
)
from .metrics.unique_partners import (
    build_unique_partners,
    compute_unique_partners,
    compute_unique_partners_per_frame,
)

__all__ = [
    "autocorrelation",
    "compute_average_acf",
    "acf_in_bin",
    "find_association_start",
    "find_contact_runs",
    "extract_contact_events",
    "aggregate_contact_events",
    "compute_durations",
    "compute_gap_distribution",
    "compute_censoring_summary",
    "compute_events_per_chain",
    "build_contact_partners_per_frame",
    "compute_mean_simultaneous_contacts",
    "compute_normalized_simultaneous_contacts",
    "build_unique_partners",
    "compute_unique_partners",
    "compute_unique_partners_per_frame",
]
