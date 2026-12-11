import numpy as np
from typing import Any, Optional, Tuple, Dict, List, cast
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as patches

from snputils._utils.ancestry import known_lai_mask, known_lai_values
from snputils.ancestry.genobj.local import LocalAncestryObject
from snputils.visualization.constants import CHROM_SIZES, build_palette_mapping


def _custom_cmap(colors: Dict, padding: float = 1.05):
    """
    Create a discrete colormap and normalization from an integer-to-color dictionary.

    Args:
        colors: Dictionary with numeric levels as keys and color names as values.
        padding: Unused legacy parameter preserved for compatibility.

    Returns:
        Tuple[mcolors.ListedColormap, mcolors.BoundaryNorm]: Discrete colormap and norm.
    """
    labels = sorted(key for key in colors if key is not None)
    clrs = [colors[key] for key in labels]
    cmap = mcolors.ListedColormap(clrs)
    norm = mcolors.BoundaryNorm(np.arange(-0.5, len(clrs) + 0.5, 1.0), cmap.N)
    return cmap, norm


def _normalize_chromosome_label(label: str) -> str:
    normalized = str(label)
    if normalized.lower().startswith("chr"):
        normalized = normalized[3:]
    return normalized


def _infer_chromosome_size_build(
    chromosome_labels: np.ndarray,
    physical_pos: Optional[np.ndarray],
) -> str:
    if physical_pos is None or len(physical_pos) != len(chromosome_labels):
        return "hg38"

    observed_max = {}
    for chrom, stop in zip(chromosome_labels, physical_pos[:, 1]):
        chrom_str = _normalize_chromosome_label(str(chrom))
        observed_max[chrom_str] = max(observed_max.get(chrom_str, 0), int(stop))

    best_build = "hg38"
    best_score = float("inf")
    for build, chrom_sizes in CHROM_SIZES.items():
        shared = [chrom for chrom in observed_max if chrom in chrom_sizes]
        if not shared:
            continue
        rel_errors = [
            abs(observed_max[chrom] - chrom_sizes[chrom]) / chrom_sizes[chrom]
            for chrom in shared
            if chrom_sizes[chrom] > 0
        ]
        if not rel_errors:
            continue
        score = float(np.mean(rel_errors))
        if score < best_score:
            best_score = score
            best_build = build

    return best_build


def plot_lai(
    laiobj: LocalAncestryObject, 
    colors: Optional[Dict]=None,
    sort: Optional[bool]=True,
    figsize: Optional[Tuple[float, float]]=None,
    legend: Optional[bool]=False,
    legend_kwargs: Optional[Dict[str, Any]]=None,
    title: Optional[str]=None,
    fontsize: Optional[Dict[str, float]]=None,
    scale: int=2,
):
    """
    Plot LAI (Local Ancestry Inference) data with customizable options. Each row 
    represents the ancestry of a sample at the window level, distinguishing 
    between haplotype_0 and haplotype_1. Whitespace is used to separate
    individual samples.

    Args:
        laiobj: A LocalAncestryObject containing LAI data.
        colors: An optional dictionary mapping ancestry labels to colors. If None,
            colors are assigned from the snputils palette in ancestry-map order.
            Defaults to None.
        sort: If True, sort samples based on the most frequent ancestry. 
            Samples are displayed with the most predominant ancestry first, followed by the 
            second most predominant, and so on. Defaults to True.
        figsize: Figure size. If is None, the figure is displayed with a default size of 
            (25, 25). Defaults to None.
        legend: If True, display a legend. If ``sort==True``, ancestries in the 
            legend are sorted based on their total frequency in descending order. Defaults to False.
        legend_kwargs: Optional keyword arguments passed through to ``Axes.legend``.
            Defaults keep the legend centered below the x-axis label.
        title: Title for the plot. If None, no title is displayed. Defaults to None.
        fontsize: Font sizes for various plot elements. If None, default font sizes are used. 
            Defaults to None.
        scale: Number of times to duplicate rows for enhanced vertical visibility. Defaults to 2.
    """
    # The `lai` field is a 2D array containing the window-wise ancestry 
    # information for each individual. Consecutive rows of the transformed form 
    # correspond to the haplotype_0 and haplotype_1 ancestries of the same individual
    raw_lai_T = np.asarray(laiobj.lai).T
    known_T = known_lai_mask(raw_lai_T)
    lai_T = np.full(raw_lai_T.shape, -1, dtype=np.int64)
    if np.any(known_T):
        lai_T[known_T] = np.rint(raw_lai_T[known_T].astype(float)).astype(np.int64)

    # Obtain number of samples and windows
    n_samples = int(lai_T.shape[0] / 2)
    n_windows = lai_T.shape[1]
    sample_ids = laiobj.samples if laiobj.samples is not None else None

    if fontsize is None:
        fontsize = {
            'xticks': 20,
            'yticks': 9,
            'xlabel': 20,
            'ylabel': 20,
            'legend': 20,
        }

    # Resolve integer-to-ancestry-name mapping (synthesizing defaults when omitted)
    if laiobj.ancestry_map is None:
        observed_codes = sorted(int(v) for v in np.unique(lai_T[lai_T >= 0]))
        if not observed_codes:
            observed_codes = [0]
        ancestry_map_reverse = {code: f"Ancestry {code}" for code in observed_codes}
    elif all(isinstance(key, str) and key.lstrip("-").isdigit() for key in laiobj.ancestry_map.keys()):
        ancestry_map_reverse = {int(key): value for key, value in laiobj.ancestry_map.items()}
    else:
        ancestry_map_reverse = {int(key): value for key, value in laiobj.ancestry_map.items()}

    sorted_ancestry_values = np.asarray(sorted(ancestry_map_reverse.keys()), dtype=np.int64)

    if sort:
        haplotype_pairs = lai_T.reshape(n_samples, 2, n_windows)
        if haplotype_pairs.ndim != 3:
            raise ValueError("haplotype_pairs must be a 3D array, got array with ndim=" + str(haplotype_pairs.ndim))
        num_samples, num_haplotypes, num_windows = cast(Tuple[int, int, int], haplotype_pairs.shape)

        flat_ancestry_pairs = haplotype_pairs.reshape(
            num_samples, num_haplotypes * num_windows
        )

        most_freq_ancestry_sample = np.full(num_samples, -1, dtype=np.int64)
        for s_idx in range(num_samples):
            valid_calls = flat_ancestry_pairs[s_idx][flat_ancestry_pairs[s_idx] >= 0]
            if valid_calls.size > 0:
                vals, cnts = np.unique(valid_calls, return_counts=True)
                most_freq_ancestry_sample[s_idx] = int(vals[int(np.argmax(cnts))])

        valid_all = lai_T[lai_T >= 0]
        if valid_all.size > 0:
            ancestry_values, ancestry_counts = np.unique(valid_all, return_counts=True)
            known_order = [
                int(val)
                for val in ancestry_values[np.argsort(ancestry_counts)[::-1]]
                if int(val) in ancestry_map_reverse
            ]
            for code in ancestry_map_reverse:
                if code not in known_order:
                    known_order.append(code)
            sorted_ancestry_values = np.asarray(known_order, dtype=np.int64)

        all_sorted_row_idxs = []
        for ancestry in sorted_ancestry_values:
            ancestry_filter = np.where(most_freq_ancestry_sample == ancestry)[0]
            if ancestry_filter.size == 0:
                continue
            ancestry_counts_sample = np.sum(
                flat_ancestry_pairs[ancestry_filter, :] == ancestry, axis=1
            )
            sorted_row_idxs_1 = np.argsort(ancestry_counts_sample)[::-1]
            sorted_row_idxs = ancestry_filter[sorted_row_idxs_1]
            all_sorted_row_idxs += list(sorted_row_idxs)
        unassigned = np.where(~np.isin(np.arange(num_samples), all_sorted_row_idxs))[0]
        if unassigned.size > 0:
            all_sorted_row_idxs += list(unassigned)

        if laiobj.samples is not None:
            sample_ids = [laiobj.samples[idx] for idx in all_sorted_row_idxs]
        else:
            sample_ids = None

        lai_T = haplotype_pairs[all_sorted_row_idxs, :].reshape(
            -1, num_windows
        )

    if colors is None:
        colors = build_palette_mapping(ancestry_map_reverse.values())

    colors_map = {key: colors[value] for key, value in ancestry_map_reverse.items()}
    ordered_codes = sorted(colors_map.keys())
    n_ancestries = len(ordered_codes)

    # Remap ancestry codes to dense 0..K-1 indices, missing (-1) to K, and whitespace to K+1
    missing_idx = n_ancestries
    whitespace_idx = n_ancestries + 1
    dense_lai_T = np.full(lai_T.shape, missing_idx, dtype=np.int64)
    for dense_idx, code in enumerate(ordered_codes):
        dense_lai_T[lai_T == code] = dense_idx

    lai_T_with_whitespace = np.insert(dense_lai_T, np.arange(2, n_samples * 2, 2), whitespace_idx, axis=0)
    lai_T_repeat = np.repeat(lai_T_with_whitespace, scale, axis=0)

    dense_colors = {idx: colors_map[code] for idx, code in enumerate(ordered_codes)}
    dense_colors[missing_idx] = "#E0E0E0"
    dense_colors[whitespace_idx] = "white"
    cmap, norm = _custom_cmap(dense_colors)

    plot_matrix = lai_T_repeat
    chromosome_tick_positions: Optional[List[float]] = None
    chromosome_tick_labels: Optional[List[str]] = None
    chromosome_boundaries: List[float] = []
    use_chromosome_axis = False

    # If chromosome metadata is present, visually separate chromosome blocks
    # along the x-axis instead of displaying one concatenated strip.
    x_edges: Optional[np.ndarray] = None
    if laiobj.chromosomes is not None and len(laiobj.chromosomes) == n_windows:
        chromosome_labels = np.asarray(
            [_normalize_chromosome_label(ch) for ch in np.asarray(laiobj.chromosomes, dtype=str)],
            dtype=object,
        )
        boundaries = np.where(chromosome_labels[1:] != chromosome_labels[:-1])[0] + 1
        starts = np.concatenate(([0], boundaries))
        stops = np.concatenate((boundaries, [n_windows]))
        labels = [chromosome_labels[start] for start in starts]

        inferred_build = _infer_chromosome_size_build(chromosome_labels, laiobj.physical_pos)
        chrom_sizes = CHROM_SIZES[inferred_build]

        chromosome_tick_positions = []
        chromosome_tick_labels = []
        x_edge_values: List[float] = [0.0]
        cursor = 0.0
        for idx, (start, stop, label) in enumerate(zip(starts, stops, labels)):
            width = int(stop - start)
            chrom_key = str(label)
            chrom_len = float(chrom_sizes.get(chrom_key, width))
            per_window_width = chrom_len / max(width, 1)
            block_start = cursor
            for _ in range(width):
                cursor += per_window_width
                x_edge_values.append(cursor)
            chromosome_tick_positions.append((block_start + cursor) / 2.0)
            label_text = str(label)
            chromosome_tick_labels.append(
                label_text if label_text.lower().startswith("chr") else f"chr{label_text}"
            )
            if idx < len(starts) - 1:
                chromosome_boundaries.append(cursor)

        x_edges = np.asarray(x_edge_values, dtype=float)
        use_chromosome_axis = True
    
    # Plot LAI output
    if figsize is None:
        plt.figure(figsize=(25, 25))
    else:
        plt.figure(figsize=figsize)
    if use_chromosome_axis and x_edges is not None:
        y_edges = np.arange(plot_matrix.shape[0] + 1, dtype=float)
        ax = plt.gca()
        ax.pcolormesh(
            x_edges,
            y_edges,
            plot_matrix,
            cmap=cmap,
            norm=norm,
            shading="flat",
        )
        ax.set_xlim(x_edges[0], x_edges[-1])
        ax.set_ylim(y_edges[0], y_edges[-1])
        ax.invert_yaxis()
    else:
        plt.imshow(plot_matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    
    # Display sample IDs in y-axis
    yticks_positions = np.arange(scale, lai_T_repeat.shape[0]+1, scale*(2+1))
    plt.yticks(yticks_positions, sample_ids, fontsize=fontsize['yticks'])
    
    ax = plt.gca()
    if use_chromosome_axis and chromosome_tick_positions is not None and chromosome_tick_labels is not None:
        xtick_fontsize = min(fontsize['xticks'], 12) if len(chromosome_tick_labels) > 12 else fontsize['xticks']
        ax.set_xticks(chromosome_tick_positions)
        ax.set_xticklabels(chromosome_tick_labels, fontsize=xtick_fontsize)
        ax.set_xlabel('Chromosome', fontsize=fontsize['xlabel'], labelpad=8)
        for boundary in chromosome_boundaries:
            ax.axvline(boundary, color="#D0D0D0", linewidth=1.2, zorder=3)
    else:
        ax.tick_params(axis='x', labelsize=fontsize['xticks'])
        ax.set_xlabel('Window', fontsize=fontsize['xlabel'], labelpad=8)

    ax.set_ylabel('Sample', fontsize=fontsize['ylabel'])
    ax.spines['top'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['left'].set_linewidth(2)
    ax.tick_params(axis='both', which='major', length=8, width=2)
    ax.tick_params(axis='x', which='major', pad=4)
    ax.tick_params(axis='y', which='major', pad=4)
    
    if legend:
        if sort:
            # Sort legend based on global ancestry frequency in decresaing order 
            sorted_colors = [colors_map[x] for x in sorted_ancestry_values]
            ancestries = [ancestry_map_reverse[x] for x in sorted_ancestry_values]
            legend_patches = [patches.Patch(color=color, label=label) 
                              for color, label in zip(sorted_colors, ancestries)]
        else:
            # Add patches for each color to represent the legend squares
            legend_patches = [patches.Patch(color=color, label=label) 
                              for color, label in zip(colors.values(), colors.keys())]

        resolved_legend_kwargs = {
            'loc': 'lower center',
            'bbox_to_anchor': (0.5, -0.25),
            'borderaxespad': 0.0,
            'ncol': n_ancestries,
            'fontsize': fontsize['legend'],
        }
        if legend_kwargs is not None:
            resolved_legend_kwargs.update(legend_kwargs)

        ax.legend(handles=legend_patches, **resolved_legend_kwargs)
    
   
    if title:
        plt.title(title)
