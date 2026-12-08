from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from snputils.ancestry.genobj.local import LocalAncestryObject
from snputils.visualization.lai import plot_lai
from snputils.visualization.manhattan_plot import manhattan_plot
from snputils.visualization.qq_plot import qq_plot


def test_plot_lai_preserves_discrete_colors_for_one_based_uniform_and_missing_calls():
    # Single sample uniformly carrying code 2 in a 1-based ancestry_map {1: AFR, 2: EUR, 3: AMR}
    laiobj = LocalAncestryObject(
        haplotypes=["S0.0", "S0.1"],
        samples=["S0"],
        lai=np.array([[2, 2], [2, 2]], dtype=np.int16),
        ancestry_map={"1": "AFR", "2": "EUR", "3": "AMR"},
    )
    colors = {"AFR": "#112233", "EUR": "#445566", "AMR": "#778899"}
    plot_lai(laiobj, colors=colors, sort=True, figsize=(4, 2), scale=1)
    ax = plt.gca()
    img = ax.images[0]
    rendered_rgba = img.cmap(img.norm(img.get_array()[0, 0]))
    np.testing.assert_allclose(rendered_rgba, mcolors.to_rgba("#445566"))
    plt.close(ax.figure)

    # Missing (-1) calls and ancestry_map=None
    lai_missing = LocalAncestryObject(
        haplotypes=["S0.0", "S0.1", "S1.0", "S1.1"],
        samples=["S0", "S1"],
        lai=np.array([[0, -1, 1, 1], [-1, -1, 0, 1]], dtype=np.int16),
        ancestry_map=None,
    )
    plot_lai(lai_missing, sort=True, legend=True, figsize=(4, 2), scale=1)
    ax2 = plt.gca()
    assert ax2.get_legend() is not None
    plt.close(ax2.figure)


def test_manhattan_and_qq_plots_handle_string_chroms_zero_and_nan_pvalues(tmp_path: Path):
    df = pd.DataFrame(
        {
            "#CHROM": ["1", "chr2", "X", "1"],
            "POS": [100_000, 250_000, 500_000, 300_000],
            "P": [1e-8, 0.0, 0.25, np.nan],
        }
    )

    manhattan_out = tmp_path / "manhattan.png"
    manhattan_plot(df, output_filename=str(manhattan_out))
    ax = plt.gca()
    assert manhattan_out.exists()
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "2", "X"]
    # Bonferroni line uses 3 valid tests (excluding the NaN row), not 4
    expected_bonf = -np.log10(0.05 / 3.0)
    hline_y = float(ax.lines[0].get_ydata()[0])
    assert np.isclose(hline_y, expected_bonf)
    plt.close(ax.figure)

    qq_out = tmp_path / "qq.png"
    qq_plot(df, output_filename=str(qq_out))
    ax_qq = plt.gca()
    assert qq_out.exists()
    plt.close(ax_qq.figure)
