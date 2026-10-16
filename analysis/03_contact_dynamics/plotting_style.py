"""
plotting_style.py

Shared styling constants used across all publication figures.
Previously defined identically (copy-pasted, character for
character) in both the ACF notebook's Panel B and the
duration notebook's Figure 1 — consolidated here so a future
style change (e.g. a reviewer asking for a different color)
only needs to happen once.
"""

import matplotlib.pyplot as plt

SYSTEM_COLORS = {
    "apo": "#f4DDB5",
    "holo": "#CEA2B5",
    "holo_wDNA": "#56669C",
    "apo_R90E": "#ad94cd",
    "apo_R90E_93E": "#d4b79c",
}

SYSTEM_LABELS = {
    "apo": "Alkbh5",
    "holo": r"Alkbh5/$\alpha$KG",
    "holo_wDNA": r"Alkbh5/$\alpha$KG/m$^6$A",
    "apo_R90E": "Alkbh5_R90E",
    "apo_R90E_93E": "Alkbh5_R90E_R93E",
}


TEMP_LABELS = {
    "350": "350 K",
    "380": "380 K",
    "400": "400 K",
}


def set_publication_style() -> None:
    """
    Apply the shared font used across all figures.
    Falls back silently if the font isn't available, matching
    the original notebooks' try/except behavior.
    """
    try:
        plt.rcParams["font.family"] = "Gill Sans"
    except Exception:
        pass


def style_axes(ax) -> None:
    """
    Apply the shared tick/spine styling used across all
    grouped bar chart figures (Panel B, Figure 1).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    """
    ax.tick_params(
        axis="both", which="major", length=8, width=2, labelsize=18, color="black"
    )
    for spine in ax.spines.values():
        spine.set_linewidth(2.5)
        spine.set_edgecolor("black")
