# ALKBH5 Structured Domain Analysis

This repository contains code and analysis notebooks for: *Substrate binding remodels intermolecular interaction dynamics to maintain liquid-like ALKBH5 condensates* (manuscript in preparation).

## Graphical Overview

![Graphical overview of the ALKBH5 phase-separation analysis](docs/images/graphical_overview.png)

## Project Overview

This project aimed towards probing the phase-separation behaviour of the ALKBH5 catalytic domain simulated with the CG HPS-CALVADOS2 model through:

1. Contact map analysis of apo, αKG-bound, and αKG/m6A-bound ALKBH5 ligand states.
2. Quantification of the dynamics of these ligand states by mean contact lifetime, contact autocorrelation and unique contact partner counts.
3. Back-alignment of AA structures to CG contact poses for resolution of binding interfaces.
4. Analysis of R90E and R90E/R93E apo mutants.

## Repository Layout

```
.
├── README.md
├── CITATION.cff               # Citation metadata ("Cite this repository" button)
├── LICENSE
├── requirements.txt           # Pinned package versions
├── ruff.toml                  # Code style settings
├── PROJECT_ROOT.txt           # Marker file used to locate the repository root
│
├── data/
│   ├── structures/
│   │   ├── initial/           # Starting structures (.pdb)
│   │   └── boxes/             # Initialized simulation boxes (.pdb)
│   └── processed/             # Analysis-ready data generated from trajectories
│       ├── original/
│       │   └── <T>/           # One folder per temperature in K (350, 380, 400)
│       │       ├── Contact_Dynamics/   # .pkl
│       │       ├── Contact_Maps/       # .pkl
│       │       └── Largest_Cluster/    # .csv
│       └── mutants/           # R90E and R90E/R93E; same layout as original/
│
├── src/alkbh5_analysis/       # Shared functions (clustering, contacts, rdf, system)
│
├── pipeline/                  # Stage 1: trajectories → data/processed/
│   ├── clustering_calculation.ipynb
│   ├── contact_maps_calculation.ipynb
│   └── contact_dynamics_calculation.ipynb
│
├── analysis/                  # Stage 2: data/processed/ → figures
│   ├── 01_simulation_convergence/
│   ├── 02_contact_maps/
│   ├── 03_contact_dynamics/
│   ├── 04_back_alignment/
│   └── 05_utility_figures/
│
├── results/figures/           # Figures written by the analysis notebooks (SVG only in this repository)
└── docs/images/               # Images used in this README
```

## Data

- **Included:** starting structures, initialized simulation boxes, and all processed data (`data/processed/`) required to reproduce every figure.

## Requirements

Python ≥ 3.10. Install the exact versions used in this study:

```
pip install -r requirements.txt
```

Main packages: numpy, pandas, matplotlib, MDAnalysis, scipy.

## Reproducing the Analysis

1. Download or clone this repository.
2. Install the requirements (above).
3. Run the notebooks in `analysis/` in numbered order. Each notebook reads from `data/processed/` and writes its figures to `results/figures/`.

The notebooks in `pipeline/` show how `data/processed/` was generated.

## Citation

This code accompanies the following manuscript (in preparation):

> Azin Mirzazadeh‡, Sunera Wijeratne‡, Davit A. Potoyan, Vincenzo Venditti. *Substrate binding remodels intermolecular interaction dynamics to maintain liquid-like ALKBH5 condensates.*
>
> ‡ Equal contribution

The analysis code was written by Sunera Wijeratne. Citation details are also available from the **Cite this repository** button on GitHub (generated from `CITATION.cff`).

<!-- At release: add the Zenodo DOI (and badge) for the archived code here, and the journal/DOI of the published article above. -->

## License

Code is released under the [MIT License](LICENSE). Data is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
