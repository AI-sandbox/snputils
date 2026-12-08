import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, Union
import matplotlib.pyplot as plt

from ._figure_export import (
    default_savefig_kwargs,
    scatter_rasterized_for_path,
    style_association_axes,
)


_DEFAULT_COLORS = ["black", "grey"]
_LOG10_P_LABEL = r"$-\log_{10}(p)$"
_DEFAULT_FIGSIZE = (12.0, 6.0)  # width : height = 2 : 1
_X_PADDING_FRAC = 0.02  # fraction of data span added on each side


def _parse_manhattan_chrom(value: object) -> Tuple[int, str]:
    raw = str(value).strip()
    clean = raw
    if clean.lower().startswith("chrom"):
        clean = clean[5:]
    elif clean.lower().startswith("chr"):
        clean = clean[3:]
    clean = clean.strip()
    upper = clean.upper()
    if clean.isdigit():
        num = int(clean)
        return num, str(num)
    sex_map = {
        "X": (23, "X"),
        "Y": (24, "Y"),
        "XY": (25, "XY"),
        "PAR1": (25, "XY"),
        "PAR2": (25, "XY"),
        "M": (26, "MT"),
        "MT": (26, "MT"),
    }
    if upper in sex_map:
        return sex_map[upper]
    return (1000, clean or raw)


def manhattan_plot(
    data: Union[str, pd.DataFrame],
    colors: Optional[list] = None,
    significance_threshold: float = 0.05,
    point_size: Optional[float] = 7.0,
    line_width: float = 1.0,
    line_color: str = "r",
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    fontsize: Optional[Dict[str, float]] = None,
    save: Optional[bool] = None,
    output_filename: Optional[str] = None,
):
    """Generate a Manhattan plot from association study results.

    Accepts either a file path or an in-memory :class:`pandas.DataFrame`.
    The input must contain columns ``#CHROM``, ``POS``, and ``P`` (p-values).

    Args:
        data:
            Path to a tab-separated results file or an in-memory
            :class:`~pandas.DataFrame` with columns ``#CHROM``, ``POS``, and ``P``.
            PLINK2-style output files are supported directly.
        colors:
            List of colors to apply per chromosome.  The chromosome number modulo
            ``len(colors)`` is used to select the color.  Defaults to
            ``["black", "grey"]``.
        significance_threshold:
            Nominal significance threshold used to derive the Bonferroni-corrected
            threshold (``significance_threshold / n_variants``).  Default is 0.05.
        point_size:
            Marker area for scatter points (matplotlib ``s``).  Default is 7.0.
        line_width:
            Width of the Bonferroni reference line.  Default is 1.0.
        line_color:
            Color of the Bonferroni reference line.  Default is ``"r"``.
        figsize:
            Optional ``(width, height)`` tuple passed to :func:`matplotlib.pyplot.figure`.
            Defaults to ``(12, 6)`` (2:1 aspect ratio).
        title:
            Plot title.  Default is ``None`` (no title).
        fontsize:
            Mapping with optional keys ``'title'``, ``'xlabel'``, and ``'ylabel'``
            controlling font sizes.  Missing keys fall back to sensible defaults
            (20 for title, 15 for axis labels).
        save:
            If ``True``, saves the figure to ``output_filename``.
        output_filename:
            Destination path for the saved figure (``.pdf``, ``.svg``, ``.png``, …).
    """
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = pd.read_csv(data, sep='\t')

    _colors = colors if colors is not None else _DEFAULT_COLORS
    _fs = fontsize or {}

    chrom_col = "#CHROM" if "#CHROM" in df.columns else "CHROM"
    if chrom_col not in df.columns or "POS" not in df.columns or "P" not in df.columns:
        raise ValueError("Manhattan plot input must contain '#CHROM' (or 'CHROM'), 'POS', and 'P' columns.")

    df["POS"] = pd.to_numeric(df["POS"], errors="coerce")
    df["P"] = pd.to_numeric(df["P"], errors="coerce")
    valid_df = df.dropna(subset=[chrom_col, "POS", "P"]).copy()
    valid_df = valid_df[np.isfinite(valid_df["POS"]) & np.isfinite(valid_df["P"]) & (valid_df["P"] >= 0.0)]
    if valid_df.empty:
        raise ValueError("Manhattan plot input has no valid finite p-values to plot.")

    parsed = valid_df[chrom_col].map(_parse_manhattan_chrom)
    valid_df["_CHROM_ORDER"] = [item[0] for item in parsed]
    valid_df["_CHROM_LABEL"] = [item[1] for item in parsed]

    chrom_groups = []
    for (order_num, label), group in valid_df.groupby(["_CHROM_ORDER", "_CHROM_LABEL"], sort=True):
        chrom_groups.append((order_num, label, group))

    # Compute cumulative genomic offsets across present chromosomes
    spans = [float(g["POS"].max()) for _, _, g in chrom_groups]
    max_distance = max(max(spans), 1.0)
    inter_chrom_gap = max_distance * 0.02 if len(chrom_groups) > 1 else 0.0

    bonferroni_threshold = significance_threshold / len(valid_df)

    if figsize is None:
        figsize = _DEFAULT_FIGSIZE

    plt.figure(figsize=figsize)

    _rz = scatter_rasterized_for_path(output_filename) if output_filename else False

    scatter_kw = {"rasterized": _rz}
    if point_size is not None:
        scatter_kw["s"] = point_size

    x_lo = np.inf
    x_hi = -np.inf
    chrom_labels = []
    chrom_positions = []
    cursor = 0.0
    tiny_p = np.finfo(np.float64).tiny

    for idx, (order_num, label, chrom_data) in enumerate(chrom_groups):
        pos_vals = chrom_data["POS"].to_numpy(dtype=np.float64)
        min_pos = float(pos_vals.min())
        max_pos = float(pos_vals.max())
        offset = cursor - min_pos if len(chrom_groups) > 1 else 0.0
        abs_pos = pos_vals + offset
        x_lo = min(x_lo, float(abs_pos.min()))
        x_hi = max(x_hi, float(abs_pos.max()))
        p_clamped = np.maximum(chrom_data["P"].to_numpy(dtype=np.float64), tiny_p)
        color_idx = (order_num + 1) % len(_colors) if order_num < 1000 else idx % len(_colors)
        plt.scatter(
            abs_pos,
            -np.log10(p_clamped),
            color=_colors[int(color_idx)],
            **scatter_kw,
        )
        chrom_labels.append(label)
        chrom_positions.append(0.5 * (float(abs_pos.min()) + float(abs_pos.max())))
        cursor = float(abs_pos.max()) + inter_chrom_gap

    x_span = x_hi - x_lo
    x_pad = x_span * _X_PADDING_FRAC if x_span > 0 else max_distance * _X_PADDING_FRAC
    plt.xlim(x_lo - x_pad, x_hi + x_pad)
    plt.xticks(chrom_positions, chrom_labels)

    plt.axhline(
        y=-np.log10(max(bonferroni_threshold, tiny_p)),
        color=line_color,
        linestyle='--',
        linewidth=line_width,
    )

    if title:
        plt.title(title, fontsize=_fs.get('title', 20))
    plt.xlabel('Chromosome', fontsize=_fs.get('xlabel', 15))
    plt.ylabel(_LOG10_P_LABEL, fontsize=_fs.get('ylabel', 15))
    style_association_axes(hide_bottom=True, y_floor=0)

    plt.tight_layout()
    should_save = bool(output_filename) if save is None else bool(save)
    if should_save and output_filename is not None:
        skw = default_savefig_kwargs(output_filename)
        plt.savefig(output_filename, **skw)
    if output_filename is None:
        plt.show()
