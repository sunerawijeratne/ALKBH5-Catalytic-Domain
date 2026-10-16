# ALKBH5 Structured Domain Analysis

This repository contains code and analysis notebooks for:

## Graphical Overview

![Graphical overview of the ALKBH5 phase-separation analysis](docs/images/graphical_overview.png)

## Project Overview

This project aimed towards probing the phase-separation behaviour of the ALKBH5 catalytic domain simulated with the CG HPS-CALVADOS2 model through:

1. Contact map analysis of apo, αKG-bound, and αKG/m6A-bound ALKBH5 ligand states.
2. Quantification of the dynamics of these ligand states by mean contact lifetime, contact autocorrelation and unique contact partner counts.
3. Back-alignment of AA structures to CG contact poses for resolution of binding interfaces.
4. Analysis of R90E and R93E apo mutants

## Repository Layout

```
.
├── README.md
├── CITATION.cff               # Citation metadata ("Cite this repository" button)
├── LICENSE
├── requirements.txt           # Pinned package versions
├── Project_Root.txt           # Marker file used to locate the repository root
│
├── data/
│   ├── structures/
│   │   ├── initial/           # Starting structures (.pdb)
│   │   └── boxes/             # Initialized simulation boxes (.pdb)
│   └── processed/             # Analysis-ready data generated from trajectories
│       ├── original/
│       │   └── <T>K/          # One folder per temperature (e.g. 300K, 400K)
│       │       ├── contact_dynamics/   # .pkl
│       │       ├── contact_maps/       # .pkl
│       │       └── largest_cluster/    # .csv
│       └── mutants/           # Same layout as original/
│
├── src/alkbh5_analysis/       # Shared, tested functions (paths, I/O, clustering, contacts)
│
├── pipeline/                  # Stage 1: trajectories → data/processed/
│   ├── 01_clustering_calculation.ipynb
│   └── 02_contact_maps_calculation.ipynb
|   |__ 03_contact_dynamics_calculation.ipynb
│
├── analysis/                  # Stage 2: data/processed/ → figures
│   ├── 01_simulation_convergence/
│   ├── 02_contact_maps/
│   ├── 03_contact_dynamics/
│   ├── 04_clustering/
│   └── 05_back_alignment/
│
├── results/figures/           # Figures written by the analysis notebooks
├── docs/images/               # Images used in this README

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

The code in `pipeline/` generates `data/processed/` from the raw trajectories and requires the trajectory files.

## Citation

If you use this repository, please cite the preprint:

```

```

## License

Code is released under the [MIT License](LICENSE). Data is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
