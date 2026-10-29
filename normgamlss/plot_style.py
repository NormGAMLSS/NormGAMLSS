### plot_style.py
"""
Shared, rpy2-free plotting-style helpers for normgamlss's figures.

This module has NO rpy2/R dependency on purpose, so it can be imported
(and unit-tested) on a machine without R installed. It only touches
matplotlib rendering — it has no opinion on model fitting, statistics,
or data handling; all of that stays in gamlss_main.py / site_transfer_utils.py.

Design notes
------------
- Color palette: the Okabe & Ito (2008) colorblind-safe qualitative
  palette, matching the project's publication-figure scripts.
- COLOR_BEFORE / COLOR_AFTER reuse the same two colors used for every
  "before vs after adjustment" comparison in the publication figures,
  so the tutorial's plots read consistently with the paper's.
- apply_publication_style() mirrors the rcParams used by the publication
  figures (clean spines, outward ticks, embeddable PDF text) but degrades
  gracefully if the pinned "Liberation Sans" font isn't installed, since
  this package runs on arbitrary user machines rather than one fixed
  HPC environment.
"""

import os
import logging
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke


# ── Okabe-Ito colorblind-safe qualitative palette ───────────────────────────
BLUE      = '#0072B2'
VERMILION = '#D55E00'
ORANGE    = '#E69F00'
SKY_BLUE  = '#56B4E9'
GREEN     = '#009E73'
YELLOW    = '#F0E442'
PURPLE    = '#CC79A7'
GREY      = '#999999'

# Rotation order used by qualitative_colors()/qualitative_styles(): maximally
# distinct hues first. GREY is deliberately excluded from this rotation --
# it's reserved as COLOR_BASELINE, and every plot that shows affected-group
# colors also always shows a muted black/grey "observed data" background
# layer, so a grey *group* would blend into that background.
_ROTATION_ORDER = [VERMILION, GREEN, ORANGE, PURPLE, YELLOW, SKY_BLUE, BLUE]

# Marker shapes used once the color pool is exhausted (n > available colors),
# so a 6th, 7th, ... group changes shape instead of silently repeating a
# color and becoming indistinguishable from an earlier group.
_MARKER_ROTATION = ['o', '^', 's', 'D', 'v', 'P', 'X', '*']

# Colors that read as "the same color" to a viewer even though they're
# different hex values. Excluding any one member of a family excludes the
# whole family -- otherwise a plot with enough groups to reach deep into
# the rotation can still land on a near-blue right after BLUE was excluded.
_COLOR_FAMILIES = [{BLUE, SKY_BLUE}]

QUALITATIVE_PALETTE = [BLUE, VERMILION, ORANGE, SKY_BLUE, GREEN, PURPLE, YELLOW, GREY]

# Consistent meaning across every "before vs after adjustment" plot
COLOR_BEFORE   = VERMILION
COLOR_AFTER    = BLUE
COLOR_BASELINE = GREY

_STYLE_APPLIED = False


def _expand_exclude(exclude_set):
    """Widen an exclude set to cover whole color families (e.g. BLUE -> BLUE+SKY_BLUE)."""
    expanded = set(exclude_set)
    for family in _COLOR_FAMILIES:
        if expanded & family:
            expanded |= family
    return expanded


def _color_pool(exclude=None):
    if exclude is None:
        return list(_ROTATION_ORDER)
    exclude = {exclude} if isinstance(exclude, str) else set(exclude)
    exclude = _expand_exclude(exclude)
    pool = [c for c in _ROTATION_ORDER if c not in exclude]
    return pool or list(_ROTATION_ORDER)


def qualitative_colors(n, exclude=None):
    """
    Return n colorblind-safe, maximally-distinct colors (vermilion, green,
    orange, purple, yellow, then the two blue-family colors last), cycling
    if n exceeds the pool. For plots with more groups than safe colors,
    prefer qualitative_styles() instead, which varies marker shape too so
    groups don't become visually identical.

    exclude : str or list of str, optional
        Color(s) to skip entirely — use this to keep group colors from
        colliding with the color already used for the base scatter/fan/line
        already using (e.g. exclude=point_color). Excluding BLUE or
        SKY_BLUE excludes both -- they read as the same "blue" to a
        viewer, so a plot with many groups can't quietly cycle back into
        a near-blue just because the exact hex didn't match.
    """
    if n <= 0:
        return []
    pool = _color_pool(exclude)
    if n <= len(pool):
        return pool[:n]
    reps = int(np.ceil(n / len(pool)))
    return (pool * reps)[:n]


def qualitative_styles(n, exclude=None):
    """
    Return n (color, marker) pairs for categorical group scatter plots.
    Colors cycle through the safe qualitative pool first (see
    qualitative_colors); once that pool is exhausted the marker *shape*
    changes instead of silently repeating a color, so two groups never
    become visually identical no matter how many groups there are.

    exclude : str or list of str, optional -- see qualitative_colors().
    """
    if n <= 0:
        return []
    pool = _color_pool(exclude)
    n_colors = len(pool)
    styles = []
    for i in range(n):
        color = pool[i % n_colors]
        marker = _MARKER_ROTATION[(i // n_colors) % len(_MARKER_ROTATION)]
        styles.append((color, marker))
    return styles


def apply_publication_style():
    """
    Apply a clean, journal-style rcParams set: minimal spines, outward
    ticks, embeddable PDF/PS text (fonttype 42), no background grid.
    Safe to call repeatedly — only applies once per process.
    Uses "Liberation Sans" if it's installed, otherwise falls back to
    the default sans-serif stack silently (never raises).
    """
    global _STYLE_APPLIED
    if _STYLE_APPLIED:
        return
    # matplotlib's font manager logs one "findfont: score(...)" DEBUG line
    # per candidate font file while resolving a family/style -- harmless,
    # but floods the console under DEBUG-level root logging (common in
    # notebook/HPC setups). This has nothing to do with plotting logic, so
    # it's silenced here regardless of what the caller's own logging is
    # configured to, without touching any other logger.
    logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
    try:
        available = {f.name for f in fm.fontManager.ttflist}
    except Exception:
        available = set()
    sans_serif = (['Liberation Sans', 'DejaVu Sans', 'Arial', 'Helvetica']
                  if 'Liberation Sans' in available else
                  plt.rcParams.get('font.sans-serif', ['DejaVu Sans']))
    plt.rcParams.update({
        'font.family':       'sans-serif',
        'font.sans-serif':   sans_serif,
        'font.size':         12,
        'axes.labelsize':    13,
        'axes.titlesize':    14,
        'xtick.labelsize':   11,
        'ytick.labelsize':   11,
        'legend.fontsize':   10,
        'legend.frameon':    False,
        'axes.linewidth':    1.2,
        'xtick.major.width': 1.2,
        'ytick.major.width': 1.2,
        'xtick.major.size':  5.5,
        'ytick.major.size':  5.5,
        'xtick.direction':   'out',
        'ytick.direction':   'out',
        'axes.spines.top':   False,
        'axes.spines.right': False,
        'pdf.fonttype':      42,
        'ps.fonttype':       42,
    })
    _set_hidpi_inline_figures()
    _STYLE_APPLIED = True


def _set_hidpi_inline_figures():
    """
    Ask IPython's inline backend for 2x-density ("retina") figures.

    The dpi= argument on the plotting methods only reaches fig.savefig(),
    i.e. the files written to disk -- figures displayed inline in a
    notebook are rendered by IPython's inline backend at figure.dpi
    (100 by default), so a saved 300-dpi PNG looks crisp while the same
    figure in the notebook looks soft. 'retina' renders at 2x pixel
    density and tags the image to display at the same on-screen size, so
    it just looks sharper rather than bigger. Roughly doubles the size of
    each stored figure output.

    No-op (never raises) outside IPython, or if the inline backend isn't
    in use -- e.g. plain scripts, pytest, or a non-inline GUI backend.
    """
    try:
        from IPython import get_ipython
        ip = get_ipython()
        if ip is None:
            return
        ip.run_line_magic('config', "InlineBackend.figure_format = 'retina'")
    except Exception:
        pass


def save_figure(fig, save_dir, file_name, dpi=300, extra_formats=None):
    """
    Save a figure the same way the existing plotting methods already do
    (single file, honoring file_name's extension, defaulting to .png),
    with an optional extra_formats list (e.g. ['pdf']) to additionally
    save publication-ready vector copies alongside it.

    Returns the list of paths written (primary file first).
    """
    os.makedirs(save_dir, exist_ok=True)
    base, ext = os.path.splitext(file_name)
    if not ext:
        ext = '.png'
    primary_path = os.path.join(save_dir, base + ext)
    fig.savefig(primary_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    saved = [primary_path]
    if extra_formats:
        for fmt in extra_formats:
            fmt = fmt.lstrip('.')
            if fmt == ext.lstrip('.'):
                continue
            p = os.path.join(save_dir, f'{base}.{fmt}')
            fig.savefig(p, dpi=dpi, bbox_inches='tight', facecolor='white')
            saved.append(p)
    return saved


def _ordinal(n):
    """1 -> '1st', 3 -> '3rd', 25 -> '25th', 2.5 -> '2.5th', etc."""
    if float(n) != int(n):
        return f'{float(n):g}th'      # before, 2.5 was cut to '2nd'
    n = int(n)
    if 10 <= abs(n) % 100 <= 20:
        suffix = 'th'
    else:
        suffix = {1: 'st', 2: 'nd', 3: 'rd'}.get(abs(n) % 10, 'th')
    return f'{n}{suffix}'


def draw_centile_fan(ax, x, centile_values, centiles, color=BLUE,
                      band_alpha_outer=0.12, band_alpha_inner=0.38, median_lw=1.8):
    """
    Draw a shaded centile fan — symmetric bands shaded around a solid
    median line — instead of one line per centile. This is the same
    visual language as the project's publication figures.

    Parameters
    ----------
    ax : matplotlib Axes
    x : array-like, shape (n_x,)
    centile_values : ndarray, shape (n_x, n_centiles)
    centiles : list of the centile values (e.g. [3, 10, 25, 50, 75, 90, 97]).
        Any order/length is handled; centiles are paired symmetrically
        from the outside in.
    color : single base color used for every band + the median line.
    band_alpha_outer / band_alpha_inner : opacity of the outermost /
        innermost band — bands are shaded lighter-to-darker moving
        inward toward the median, matching the publication figures.
    median_lw : line width of the median line.

    Returns
    -------
    list of (legend_handle, label) tuples for building a combined legend.
    """
    x = np.asarray(x)
    centiles = list(centiles)
    n = len(centiles)
    legend_entries = []
    if n == 0:
        return legend_entries

    order = np.argsort(centiles)
    centiles_sorted = np.array(centiles)[order]
    cv_sorted = np.asarray(centile_values)[:, order]

    mid = n // 2
    has_median = (n % 2 == 1)
    n_bands = mid

    if n_bands > 0:
        alphas = np.linspace(band_alpha_outer, band_alpha_inner, n_bands)
        for i in range(n_bands):
            lo_idx, hi_idx = i, n - 1 - i
            ax.fill_between(x, cv_sorted[:, lo_idx], cv_sorted[:, hi_idx],
                             color=color, alpha=alphas[i], linewidth=0, zorder=2)
            legend_entries.append((
                Patch(facecolor=color, alpha=alphas[i]),
                f'{_ordinal(centiles_sorted[lo_idx])}\u2013{_ordinal(centiles_sorted[hi_idx])} centile'
            ))

    if has_median:
        ax.plot(x, cv_sorted[:, mid], color=color, lw=median_lw, zorder=5,
                 solid_capstyle='round')
        legend_entries.append((
            Line2D([], [], color=color, lw=median_lw),
            # '(median)' only for the 50th (the middle of e.g. [1, 10, 90] is the 10th)
            f'{_ordinal(centiles_sorted[mid])} centile' + (' (median)' if centiles_sorted[mid] == 50 else '')
        ))
    else:
        # Even number of centiles: there's no single middle one to call the
        # median, so draw the two innermost centiles as thin lines instead
        # of silently dropping them.
        for idx in (mid - 1, mid):
            ax.plot(x, cv_sorted[:, idx], color=color, lw=1.2, alpha=0.9, zorder=5)
            legend_entries.append((
                Line2D([], [], color=color, lw=1.2, alpha=0.9),
                f'{_ordinal(centiles_sorted[idx])} centile'
            ))

    return legend_entries


def centile_line_shades(centiles, alpha_inner=0.95, alpha_outer=0.40,
                         lw_inner=2.0, lw_outer=1.1):
    """
    For plots that draw one line (+ its own uncertainty band) per centile
    -- e.g. plot_continuous_centiles, where the shading is uncertainty of
    the centile *estimate* itself rather than the spread between centiles
    -- return a per-centile (alpha, linewidth) pair so lines fade from
    bold (median) to faint (extreme centiles), matching draw_centile_fan's
    visual hierarchy but in a single consistent color rather than a
    rainbow colormap.

    Returns a list aligned with the input `centiles` order (not sorted).
    """
    order = np.argsort(centiles)
    n = len(centiles)
    styles = [None] * n
    for rank, idx in enumerate(order):
        dist = abs(rank - (n - 1) / 2.0) / max((n - 1) / 2.0, 1e-9)  # 0=center, 1=edges
        alpha = alpha_inner - dist * (alpha_inner - alpha_outer)
        lw = lw_inner - dist * (lw_inner - lw_outer)
        styles[idx] = (alpha, lw)
    return styles


def draw_zscore_calibration_band(ax, x_values, z_scores, color=BLUE,
                                  n_bins=30, smooth_sigma=2.0, min_per_bin=3):
    """
    Draw a smoothed mean +/- SD calibration trend across x — the same
    visual as the publication figures' z-score calibration panel.

    This is a supplementary layer on top of (or instead of) the raw
    z-score scatter; it fails silently (returns False, draws nothing)
    if x isn't numeric or there isn't enough data to bin meaningfully,
    since the raw scatter remains the ground truth either way.

    Returns True if the band was drawn, False otherwise.
    """
    try:
        x = np.asarray(x_values, dtype=float)
        z = np.asarray(z_scores, dtype=float)
    except (TypeError, ValueError):
        return False

    valid = ~(np.isnan(x) | np.isnan(z))
    x, z = x[valid], z[valid]
    if len(x) < min_per_bin * 3 or x.min() == x.max():
        return False

    bins = np.linspace(x.min(), x.max(), n_bins + 1)
    centers, means, sd1_lo, sd1_hi, sd2_lo, sd2_hi = [], [], [], [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (x >= lo) & (x < hi)
        if mask.sum() < min_per_bin:
            continue
        zb = z[mask]
        m, s = float(zb.mean()), float(zb.std())
        centers.append(0.5 * (lo + hi))
        means.append(m)
        sd1_lo.append(m - s);        sd1_hi.append(m + s)
        sd2_lo.append(m - 1.96 * s); sd2_hi.append(m + 1.96 * s)

    if len(centers) < 3:
        return False

    try:
        from scipy.ndimage import gaussian_filter1d
        means_s  = gaussian_filter1d(means,  smooth_sigma)
        sd1_lo_s = gaussian_filter1d(sd1_lo, smooth_sigma)
        sd1_hi_s = gaussian_filter1d(sd1_hi, smooth_sigma)
        sd2_lo_s = gaussian_filter1d(sd2_lo, smooth_sigma)
        sd2_hi_s = gaussian_filter1d(sd2_hi, smooth_sigma)
    except ImportError:
        means_s, sd1_lo_s, sd1_hi_s, sd2_lo_s, sd2_hi_s = means, sd1_lo, sd1_hi, sd2_lo, sd2_hi

    centers = np.array(centers)
    ax.fill_between(centers, sd2_lo_s, sd2_hi_s, color=color, alpha=0.12,
                     linewidth=0, zorder=1)
    ax.fill_between(centers, sd1_lo_s, sd1_hi_s, color=color, alpha=0.28,
                     linewidth=0, zorder=2)
    ax.plot(centers, means_s, color='black', lw=1.3, alpha=0.85, zorder=4)
    return True


def draw_zscore_group_violins(ax, groups, threshold=1.96, y_max=None):
    """
    Draw a per-group z-score distribution panel: one violin (kernel
    density) per group with individual z-scores jittered on top, and
    the percentage of each group exceeding +/-threshold annotated above
    its violin. Reference lines are drawn at +/-threshold and 0.

    Automatically adapts to however many groups are passed in: x
    positions, violin width, y-limits, and x-tick label rotation all
    scale with group count / label length, so this works the same for
    a single group or many.

    Parameters:
    - ax (matplotlib.axes.Axes): Axes to draw into.
    - groups (dict): ordered {label: (z_scores array-like, color)}.
      Plain dicts preserve insertion order (Python 3.7+) -- put the
      reference/base group first so it reads left-to-right naturally.
    - threshold (float): |z| threshold to annotate and draw reference
      lines at (default 1.96).
    - y_max (float, optional): Symmetric y-axis limit (+/-y_max) to use.
      If None (default), computed automatically from the data in
      `groups`. Pass an explicit value to match this panel's y-axis to
      another panel showing the same z-scores on a different layout.

    Returns:
    - None (draws directly into ax).
    """
    from scipy.stats import gaussian_kde

    labels = list(groups.keys())
    n = len(labels)
    if n == 0:
        return

    cleaned = {}
    for label, (z, color) in groups.items():
        z = np.asarray(z, dtype=float)
        cleaned[label] = (z[~np.isnan(z)], color)

    if y_max is None:
        all_z = np.concatenate([z for z, _ in cleaned.values() if len(z)]) \
            if any(len(z) for z, _ in cleaned.values()) else np.array([0.0])
        y_max = min(max(np.max(np.abs(all_z)), threshold) * 1.1 + 0.35, 6.2)

    rng = np.random.RandomState(0)  # deterministic jitter -- purely visual

    for i, label in enumerate(labels):
        z, color = cleaned[label]
        if len(z) == 0:
            continue

        # Violin body: skipped for very small or zero-variance groups,
        # where a KDE would be unstable/misleading -- those still get
        # their individual points plotted, just no density shape.
        if len(z) >= 5 and np.std(z) > 1e-6:
            try:
                kde = gaussian_kde(z)
                ys = np.linspace(-y_max, y_max, 200)
                density = kde(ys)
                if density.max() > 0:
                    density = density / density.max() * 0.38
                    ax.fill_betweenx(ys, i - density, i + density, color=color,
                                      alpha=0.5, linewidth=0, zorder=2)
            except Exception:
                pass

        jitter = rng.uniform(-0.09, 0.09, len(z))
        ax.scatter(np.full(len(z), i) + jitter, z, s=10, color=color, alpha=0.5,
                   linewidths=0, zorder=3)

        pct_out = float((np.abs(z) > threshold).mean() * 100)
        ax.text(i, y_max * 0.94, f'{pct_out:.0f}%', ha='center', va='top',
                fontsize=9, color=GREY, zorder=5,
                path_effects=[withStroke(linewidth=2.5, foreground='white')])

    ax.axhline(threshold, color=GREY, linestyle='--', linewidth=0.9, alpha=0.8, zorder=1)
    ax.axhline(-threshold, color=GREY, linestyle='--', linewidth=0.9, alpha=0.8, zorder=1)
    ax.axhline(0, color=GREY, linestyle='-', linewidth=0.8, alpha=0.6, zorder=1)

    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(-y_max, y_max)
    ax.set_xticks(range(n))
    if n > 1 and (n > 4 or max(len(str(l)) for l in labels) > 9):
        ax.set_xticklabels(labels, rotation=25, ha='right')
    else:
        ax.set_xticklabels(labels)