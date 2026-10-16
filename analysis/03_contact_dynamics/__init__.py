"""
contact_analysis

Package for loading and analyzing ALKBH5 phase-separation
contact map / contact timeseries .pkl files.

    utils.py              - loading contact_timeseries .pkl files
    metrics/               - pure computational functions
        autocorrelation.py     - per-pair ACF
        acf_averaging.py       - weighted-average ACF (all pairs / per bin)
        association.py         - association-onset detection
    diagnostics.py          - per-replicate QC / inspection functions
    contact_dynamics.py     - single import point for metrics/
"""
