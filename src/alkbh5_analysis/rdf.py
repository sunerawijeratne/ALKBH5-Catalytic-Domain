"""Bead-level radial distribution function g(r) and the contact cutoff.

Clustering needs a distance below which two beads count as "touching".
This module derives that distance from the data instead of guessing it.

g(r) compares how often two beads are found a distance r apart with
how often they would be if beads were spread out at random (an ideal
gas at the same density). Peaks mark preferred distances, i.e.
coordination shells. The **second valley** of g(r), plus a small buffer,
is used as ``bead_cutoff``: it includes direct contacts and close
second-shell neighbours.

Typical order of use (see ``pipeline/clustering.ipynb``)::

    dims       = box_dimensions_at_frame(universe, start_frame)
    pbc_limit  = get_pbc_limit(dims)
    box_volume = get_box_volume(dims)
    check_cutoff_within_pbc(rdf_cutoff, pbc_limit, name="rdf_cutoff")
    bin_edges, bin_centers, bin_width = make_rdf_bins(rdf_cutoff, n_bins)
    rdf_histogram, n_frames_count, n_empty = accumulate_bead_rdf(
        universe, rdf_frame_slice, bin_edges, rdf_cutoff)
    rdf_normalized = normalize_rdf(rdf_histogram, n_frames_count,
                                   bin_edges, n_mapped, box_volume)
    features = find_rdf_features(rdf_normalized)
    bead_cutoff, source = choose_bead_cutoff(
        bin_centers, features["second_valley_idx"], pbc_limit)

"""

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from MDAnalysis.lib.distances import calc_bonds
from MDAnalysis.lib.nsgrid import FastNS
from scipy.signal import find_peaks
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════════
# Box geometry
# ══════════════════════════════════════════════════════════════════════

def box_dimensions_at_frame(universe: mda.Universe, frame: int) -> np.ndarray:
    """Return the box edge lengths ``[Lx, Ly, Lz]`` (Å) at a given frame.

    Moves the trajectory to ``frame`` and returns a copy of the edge
    lengths, so later frame changes cannot alter the returned values.
    The dtype (float32, as stored by MDAnalysis) is kept, so volumes
    and limits computed from it match the original notebook exactly.

    :param universe: Universe loaded from the ``.psf`` and ``.dcd``
        files.
    :type universe: mda.Universe
    :param frame: Frame index to read the box from, normally the first
        frame of the analysis window.
    :type frame: int
    :return: Array ``[Lx, Ly, Lz]`` in Å.
    :rtype: np.ndarray
    """
    universe.trajectory[frame]
    return universe.dimensions[:3].copy()


def detect_box_geometry(dimensions: np.ndarray, verbose: bool = True) -> str:
    """Classify the box as ``"slab"``, ``"cubic"`` or ``"rectangular"``.

    * slab -- ``Lz`` is more than twice the mean of ``Lx`` and ``Ly``
      (typical of phase-coexistence slab simulations)
    * cubic -- all three edges within 5 % of ``Lx``
    * rectangular -- anything else

    The result is only reported; no calculation in this pipeline
    currently depends on it.

    :param dimensions: Box edge lengths ``[Lx, Ly, Lz]`` in Å.
    :type dimensions: np.ndarray
    :param verbose: If True, print the geometry.
    :type verbose: bool
    :return: ``"slab"``, ``"cubic"`` or ``"rectangular"``.
    :rtype: str
    """
    Lx, Ly, Lz = dimensions[:3]

    if Lz > 2 * np.mean([Lx, Ly]):
        box_geometry = "slab"
        description = "Slab  (Lz >> Lx, Ly)"
    elif np.allclose([Lx, Ly, Lz], Lx, rtol=0.05):
        box_geometry = "cubic"
        description = "Cubic (Lx ≈ Ly ≈ Lz)"
    else:
        box_geometry = "rectangular"
        description = "Rectangular"

    if verbose:
        print(f"Box geometry       : {description}")

    return box_geometry


def get_pbc_limit(dimensions: np.ndarray) -> float:
    """Return the largest cutoff that is safe under periodic boundaries.

    In a periodic box, a sphere wider than half the shortest edge would
    wrap around and meet its own periodic image, counting the same bead
    twice. So every cutoff must satisfy
    ``cutoff <= min(Lx, Ly, Lz) / 2``, whatever the box shape.

    :param dimensions: Box edge lengths ``[Lx, Ly, Lz]`` in Å.
    :type dimensions: np.ndarray
    :return: Half the shortest box edge, in Å.
    :rtype: float
    """
    return np.min(dimensions[:3]) / 2


def get_box_volume(dimensions: np.ndarray) -> float:
    """Return the box volume ``Lx * Ly * Lz`` in Å³.

    :param dimensions: Box edge lengths ``[Lx, Ly, Lz]`` in Å.
    :type dimensions: np.ndarray
    :return: Box volume in Å³.
    :rtype: float
    """
    Lx, Ly, Lz = dimensions[:3]
    return Lx * Ly * Lz


def check_cutoff_within_pbc(
    cutoff: float,
    pbc_limit: float,
    name: str = "cutoff",
) -> None:
    """Stop with a clear message if a cutoff exceeds the PBC limit.

    :param cutoff: Cutoff distance to check, in Å.
    :type cutoff: float
    :param pbc_limit: Maximum safe cutoff from :func:`get_pbc_limit`.
    :type pbc_limit: float
    :param name: Name of the cutoff, used in the error message.
    :type name: str
    :raises ValueError: If ``cutoff > pbc_limit``.
    """
    if cutoff > pbc_limit:
        raise ValueError(f"❌ {name} ({cutoff} Å) exceeds PBC limit "
                         f"({pbc_limit:.1f} Å) for this box — "
                         f"reduce {name} to ≤ {pbc_limit:.1f} Å")


# ══════════════════════════════════════════════════════════════════════
# Computing g(r)
# ══════════════════════════════════════════════════════════════════════

def make_rdf_bins(
    rdf_cutoff: float,
    n_bins: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Build the distance grid (histogram bins) for g(r).

    :param rdf_cutoff: Largest distance to include, in Å.
    :type rdf_cutoff: float
    :param n_bins: Number of bins between 0 and ``rdf_cutoff``.
    :type n_bins: int
    :return: ``(bin_edges, bin_centers, bin_width)``: the ``n_bins + 1``
        bin edges, the ``n_bins`` bin midpoints (x-axis for plotting)
        and the bin width, all in Å.
    :rtype: Tuple[np.ndarray, np.ndarray, float]
    """
    bin_width = rdf_cutoff / n_bins
    bin_edges = np.linspace(0, rdf_cutoff, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return bin_edges, bin_centers, bin_width


def accumulate_bead_rdf(
    universe: mda.Universe,
    frame_slice: slice,
    bin_edges: np.ndarray,
    rdf_cutoff: float,
    show_progress: bool = True,
    verbose: bool = True,
) -> Tuple[np.ndarray, int, int]:
    """Count bead pairs in each distance bin, summed over frames.

    For every frame:

    1. ``FastNS`` finds all bead pairs closer than ``rdf_cutoff``. It
       sorts beads into grid cells and only compares neighbouring cells,
       which is much faster than measuring every pair. Each pair is
       returned once (i < j).
    2. ``calc_bonds`` measures each pair's distance using the minimum
       image convention (the shortest distance across periodic
       boundaries).
    3. The distances are binned and added to the running histogram.

    Raw counts are returned rather than g(r), so the expensive loop
    never needs re-running to try a different normalisation.

    :param universe: Universe loaded from the ``.psf`` and ``.dcd``
        files.
    :type universe: mda.Universe
    :param frame_slice: Frames to include, e.g. from
        ``trajectory_slicer(start, end, rdf_stride)``.
    :type frame_slice: slice
    :param bin_edges: Bin edges from :func:`make_rdf_bins`.
    :type bin_edges: np.ndarray
    :param rdf_cutoff: Neighbour search radius in Å; must equal the last
        bin edge.
    :type rdf_cutoff: float
    :param show_progress: If True, show a tqdm progress bar.
    :type show_progress: bool
    :param verbose: If True, print a summary after the loop.
    :type verbose: bool
    :raises RuntimeError: If no frames were processed (empty slice).
    :return: ``(rdf_histogram, n_frames_count, n_empty_frames)``: pair
        counts per bin summed over frames (float64), the number of frames
        processed, and the number of frames with no pair inside the
        cutoff.
    :rtype: Tuple[np.ndarray, int, int]
    """
    n_frames_rdf = len(universe.trajectory[frame_slice])

    # float64 avoids integer overflow for large systems / long runs
    rdf_histogram = np.zeros(len(bin_edges) - 1, dtype=np.float64)
    n_frames_count = 0
    n_empty_frames = 0

    for ts in tqdm(universe.trajectory[frame_slice],
                   desc="Accumulating RDF",
                   total=n_frames_rdf,
                   disable=not show_progress):

        pos = universe.atoms.positions
        box_frame = universe.dimensions

        # ── Neighbour search: unique pairs (i < j) within cutoff ──
        nsr = FastNS(cutoff=rdf_cutoff, coords=pos, box=box_frame,
                     pbc=True)
        pairs = nsr.self_search().get_pairs()

        if len(pairs) == 0:
            n_empty_frames += 1
            n_frames_count += 1
            continue

        # ── PBC-corrected distances (minimum image) ───────────────
        dists = calc_bonds(pos[pairs[:, 0]], pos[pairs[:, 1]],
                           box=box_frame)

        # ── Bin and accumulate ────────────────────────────────────
        counts, _ = np.histogram(dists, bins=bin_edges)
        rdf_histogram += counts
        n_frames_count += 1

    # ── Validate ──────────────────────────────────────────────────
    if n_empty_frames > 0:
        print(f"⚠️  {n_empty_frames} frames had no pairs within "
              f"{rdf_cutoff} Å — check rdf_cutoff vs box size")

    if n_frames_count == 0:
        raise RuntimeError("❌ No frames processed — "
                           "check rdf_frame_slice and universe")

    # ── Report ────────────────────────────────────────────────────
    if verbose:
        print(f"✅ Processed        : {n_frames_count} frames")
        print(f"Total pair counts  : {rdf_histogram.sum():.0f}")
        print(f"Pairs per frame    : "
              f"{rdf_histogram.sum() / n_frames_count:.0f}")

    return rdf_histogram, n_frames_count, n_empty_frames


def normalize_rdf(
    rdf_histogram: np.ndarray,
    n_frames_count: int,
    bin_edges: np.ndarray,
    n_beads: int,
    box_volume: float,
    verbose: bool = True,
) -> np.ndarray:
    r"""Convert raw pair counts into g(r).

    .. math::

        g(r) = \frac{\text{counts}(r) / n_\text{frames}}
                    {\rho \, V_\text{shell}(r) \, N / 2}

    where :math:`\rho = N / V` is the bead number density,
    :math:`V_\text{shell} = \tfrac{4}{3}\pi(r_\text{out}^3 -
    r_\text{in}^3)` is the volume of each spherical shell, and the
    factor :math:`N/2` matches the unique-pair counting (i < j) of
    :func:`accumulate_bead_rdf`. Bins with zero expected count are set
    to 0.

    A warning is printed if g(r) in the last bin is above 0.1.

    .. note::
       The original notebook describes g(r) as tending to 1 at large r,
       but this check warns unless g(r) ≈ 0 at the cutoff. The check is
       kept as-is for exact reproduction; which expectation is correct
       for this system is still an open question.

    :param rdf_histogram: Pair counts per bin summed over frames, from
        :func:`accumulate_bead_rdf`.
    :type rdf_histogram: np.ndarray
    :param n_frames_count: Number of frames the counts were summed over.
    :type n_frames_count: int
    :param bin_edges: Bin edges from :func:`make_rdf_bins`.
    :type bin_edges: np.ndarray
    :param n_beads: Number of beads used for the density (``n_mapped``
        from ``system.build_bead_to_unit``).
    :type n_beads: int
    :param box_volume: Box volume in Å³, from :func:`get_box_volume`.
    :type box_volume: float
    :param verbose: If True, print the density and the highest peak.
    :type verbose: bool
    :return: g(r) value for each bin.
    :rtype: np.ndarray
    """
    number_density = n_beads / box_volume

    # Volume of each spherical shell [r_in, r_out], all bins at once
    shell_volumes = (4/3) * np.pi * (bin_edges[1:]**3 -
                                      bin_edges[:-1]**3)

    # Pairs expected in each shell for a uniform (ideal gas) system;
    # / 2 matches the unique-pair convention of FastNS self_search
    expected_counts = number_density * shell_volumes * n_beads / 2

    with np.errstate(invalid="ignore", divide="ignore"):
        rdf_normalized = np.where(
            expected_counts > 0,
            (rdf_histogram / n_frames_count) / expected_counts,
            0.0
        )

    if rdf_normalized[-1] > 0.1:
        print(f"⚠️  g(r) at cutoff = {rdf_normalized[-1]:.4f} > 0.1 "
              f"— rdf_cutoff may be too small, "
              f"g(r) has not converged to ~0")

    if verbose:
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        peak_idx = np.argmax(rdf_normalized)
        print("=== g(r) Summary ===")
        print(f"Number density   : {number_density:.6e} beads/Å³")
        print(f"Highest peak     : r = {bin_centers[peak_idx]:.2f} Å "
              f"(g(r) = {rdf_normalized[peak_idx]:.2f})")
        print(f"g(r) at cutoff   : {rdf_normalized[-1]:.4f}")

    return rdf_normalized


# ══════════════════════════════════════════════════════════════════════
# From g(r) to the contact cutoff
# ══════════════════════════════════════════════════════════════════════

def find_rdf_features(
    rdf_normalized: np.ndarray,
    peak_prominence: float = 0.1,
    valley_prominence: float = 0.05,
) -> dict:
    """Locate the peaks and valleys of g(r).

    Peaks are found with ``scipy.signal.find_peaks``. Valleys are found
    the same way on ``-g(r)`` (turning minima into maxima). Only valleys
    after the first peak are kept, because dips before it belong to the
    excluded-volume region, not to a coordination shell. *Prominence* is
    how far a feature must stand out from its surroundings to count;
    it filters out noise.

    The returned dictionary has the keys:

    * ``"peak_indices"`` -- bin indices of all peaks
    * ``"valley_indices"`` -- bin indices of valleys after the first peak
    * ``"first_peak_idx"``, ``"second_peak_idx"``,
      ``"first_valley_idx"``, ``"second_valley_idx"`` -- bin index of
      that feature, or None if it was not found

    :param rdf_normalized: g(r) from :func:`normalize_rdf`.
    :type rdf_normalized: np.ndarray
    :param peak_prominence: Minimum prominence for a peak.
    :type peak_prominence: float
    :param valley_prominence: Minimum prominence for a valley (valleys
        are usually shallower, so this is lower).
    :type valley_prominence: float
    :return: Dictionary of feature indices (see above).
    :rtype: dict
    """
    peak_indices, _ = find_peaks(rdf_normalized, prominence=peak_prominence)
    valley_indices, _ = find_peaks(-rdf_normalized,
                                   prominence=valley_prominence)

    first_peak_idx = peak_indices[0] if len(peak_indices) > 0 else None
    if first_peak_idx is not None:
        valley_indices = valley_indices[valley_indices > first_peak_idx]

    return {
        "peak_indices": peak_indices,
        "valley_indices": valley_indices,
        "first_peak_idx": first_peak_idx,
        "second_peak_idx": (peak_indices[1]
                            if len(peak_indices) > 1 else None),
        "first_valley_idx": (valley_indices[0]
                             if len(valley_indices) > 0 else None),
        "second_valley_idx": (valley_indices[1]
                              if len(valley_indices) > 1 else None),
    }


def report_rdf_features(
    features: dict,
    bin_centers: np.ndarray,
    rdf_normalized: np.ndarray,
) -> None:
    """Print the position and height of each detected g(r) feature.

    :param features: Output of :func:`find_rdf_features`.
    :type features: dict
    :param bin_centers: Bin midpoints from :func:`make_rdf_bins`.
    :type bin_centers: np.ndarray
    :param rdf_normalized: g(r) from :func:`normalize_rdf`.
    :type rdf_normalized: np.ndarray
    """
    print("=== RDF Feature Summary ===")
    for key, name in [("first_peak_idx", "First peak"),
                      ("first_valley_idx", "First valley"),
                      ("second_peak_idx", "Second peak"),
                      ("second_valley_idx", "Second valley")]:
        idx = features[key]
        if idx is None:
            print(f"⚠️  {name} not detected")
        else:
            print(f"{name:<15}: r = {bin_centers[idx]:.2f} Å  "
                  f"(g(r) = {rdf_normalized[idx]:.4f})")

    if features["second_valley_idx"] is not None:
        sv_r = bin_centers[features["second_valley_idx"]]
        print()
        print(f"→ Suggested bead_cutoff = {sv_r:.0f} Å "
              f"(before buffer) — verify against the plot")
    else:
        print("  Identify the second valley manually from the plot, "
              "or lower valley_prominence if g(r) is smooth")


def plot_rdf(
    bin_centers: np.ndarray,
    rdf_normalized: np.ndarray,
    features: dict,
    plot_range: Optional[float] = None,
) -> Tuple[Figure, Axes]:
    """Plot g(r) with the detected peaks and valleys marked.

    * black curve -- g(r)
    * grey dashed -- g(r) = 1 (ideal gas reference)
    * blue / teal dotted -- first / second peak
    * orange dotted -- first valley
    * red dashed -- second valley (basis of ``bead_cutoff``)

    Sets the matplotlib font to Gill Sans (as in the original notebook);
    matplotlib falls back to its default font if Gill Sans is missing.

    :param bin_centers: Bin midpoints from :func:`make_rdf_bins`.
    :type bin_centers: np.ndarray
    :param rdf_normalized: g(r) from :func:`normalize_rdf`.
    :type rdf_normalized: np.ndarray
    :param features: Output of :func:`find_rdf_features`.
    :type features: dict
    :param plot_range: Upper x-axis limit in Å; None shows the full
        range. Use a smaller value to zoom in on the first shells.
    :type plot_range: Optional[float]
    :return: ``(fig, ax)`` of the plot, so it can be saved or modified.
    :rtype: Tuple[Figure, Axes]
    """
    if plot_range is None:
        plot_range = bin_centers[-1] + (bin_centers[1] - bin_centers[0]) / 2

    try:
        plt.rcParams["font.family"] = "Gill Sans"
    else:
        pass

    fig, ax = plt.subplots(figsize=(20, 8))

    ax.plot(bin_centers, rdf_normalized,
            color="#050505", linewidth=2.0, label="g(r)")
    ax.axhline(1.0, color="grey", linewidth=1.5,
               linestyle="--", label="g(r) = 1 (ideal gas)")

    # ── Mark detected features (skipped if not found) ─────────────
    markers = [
        ("first_peak_idx", "1st peak", "#0077BB", ":", 1.5),
        ("first_valley_idx", "1st valley", "#EE7733", ":", 1.5),
        ("second_peak_idx", "2nd peak", "#009988", ":", 1.5),
        ("second_valley_idx", "2nd valley", "#CC3311", "--", 2.0),
    ]
    for key, name, color, style, width in markers:
        idx = features[key]
        if idx is not None:
            r = bin_centers[idx]
            ax.axvline(r, color=color, linewidth=width, linestyle=style,
                       label=f"{name} = {r:.1f} Å")

    # ── Formatting ────────────────────────────────────────────────
    ax.set_xlabel("Distance (Å)", fontsize=25, labelpad=15)
    ax.set_ylabel("g(r)", fontsize=25, labelpad=15)
    ax.set_title("Bead-level Radial Distribution Function",
                 fontsize=28, pad=15)
    ax.set_xlim(0, plot_range)
    ax.set_ylim(bottom=0)

    ax.tick_params(axis="both", which="major",
                   length=8, width=2, labelsize=16)
    for spine in ax.spines.values():
        spine.set_linewidth(2.5)

    ax.legend(fontsize=18)
    fig.tight_layout()

    return fig, ax


def choose_bead_cutoff(
    bin_centers: np.ndarray,
    second_valley_idx: Optional[int],
    pbc_limit: float,
    buffer_distance: float = 2.0,
    manual_cutoff: float = 20.0,
    verbose: bool = True,
) -> Tuple[float, str]:
    """Choose the bead-bead contact distance used for clustering.

    * **Automatic** (second valley found):
      ``bead_cutoff = round(r_valley) + buffer_distance``. The buffer
      allows for beads fluctuating across the shell boundary.
    * **Manual** (second valley not found): ``bead_cutoff =
      manual_cutoff``. Choose this value after inspecting the plot from
      :func:`plot_rdf`.

    To override a detected valley, pass ``second_valley_idx=None`` and
    set ``manual_cutoff``.

    :param bin_centers: Bin midpoints from :func:`make_rdf_bins`.
    :type bin_centers: np.ndarray
    :param second_valley_idx: Bin index of the second g(r) valley, from
        :func:`find_rdf_features`, or None.
    :type second_valley_idx: Optional[int]
    :param pbc_limit: Maximum safe cutoff from :func:`get_pbc_limit`.
    :type pbc_limit: float
    :param buffer_distance: Distance added to the valley position, in Å.
    :type buffer_distance: float
    :param manual_cutoff: Cutoff in Å used when no valley is given.
    :type manual_cutoff: float
    :param verbose: If True, print the chosen cutoff and its source.
    :type verbose: bool
    :raises ValueError: If the chosen cutoff exceeds ``pbc_limit``.
    :return: ``(bead_cutoff, source)``: the cutoff in Å and a short text
        describing how it was chosen (stored for record-keeping).
    :rtype: Tuple[float, str]
    """
    if second_valley_idx is not None:
        sv_r = bin_centers[second_valley_idx]
        bead_cutoff = round(sv_r) + buffer_distance
        source = (f"second valley ({sv_r:.1f} Å) "
                  f"+ buffer ({buffer_distance:.1f} Å)")
    else:
        bead_cutoff = manual_cutoff
        source = "manual (second valley not detected or overridden)"
        print("⚠️  Using manual bead_cutoff — verify against RDF plot")

    if bead_cutoff > pbc_limit:
        raise ValueError(f"❌ bead_cutoff ({bead_cutoff} Å) exceeds PBC "
                         f"limit ({pbc_limit:.1f} Å) — reduce "
                         f"bead_cutoff or buffer_distance")

    if verbose:
        print(f"bead_cutoff : {bead_cutoff:.2f} Å")
        print(f"Source      : {source}")
        print(f"PBC limit   : {pbc_limit:.1f} Å  ✅")

    return bead_cutoff, source
