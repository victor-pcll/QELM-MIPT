"""Plotting helpers shared by the experiment scripts and the notebooks.

Kept out of ``QELM.utils`` on purpose: Matplotlib is a dev dependency, so
``import QELM`` and ``main.py`` never load it. Import from here:

    from QELM.utils.plots import save_figure, subplots, sweep_curve

- :mod:`~QELM.utils.plots.style`: the project style (no grid, closed box,
  large titles) and its colors;
- :mod:`~QELM.utils.plots.sweep`: curves of a sweep, reference overlays and
  their comparison;
- :mod:`~QELM.utils.plots.heatmap`: color maps of a metric over a sweep of
  two parameters;
- :mod:`~QELM.utils.plots.bayes`: the samples with the densities of the
  QDA and of the mixtures, or the decision regions of a classifier, on the
  plane of the PCA (issue #202);
- :mod:`~QELM.utils.plots.histogram`: superimposed histograms of one
  feature for several datasets;
- :mod:`~QELM.utils.plots.report`: the report style, figures drawn at
  the column or text width of the EPFL report in the font of its text;
- :mod:`~QELM.utils.plots.io`: :func:`save_figure`, the figure and its data
  in the output folder of the run.
"""

from __future__ import annotations

from QELM.utils.plots.bayes import (
    draw_decision_regions,
    draw_gmm_contours,
    draw_qda_contours,
    ellipse,
    gaussian_density,
)
from QELM.utils.plots.heatmap import (
    SweepGrid,
    cell_edges,
    draw_heatmap,
    sweep_grid,
)
from QELM.utils.plots.histogram import common_edges, draw_histograms
from QELM.utils.plots.io import figure_data, save_figure
from QELM.utils.plots.report import (
    apply_report_style,
    report_figure,
    report_style,
    report_subplots,
    save_report_figure,
)
from QELM.utils.plots.style import (
    COLORS,
    STYLE,
    apply_style,
    color_map,
    style_axes,
    subplots,
)
from QELM.utils.plots.sweep import (
    SweepCurve,
    compare_same_size,
    draw_companion,
    draw_curve,
    draw_references,
    draw_residuals,
    print_comparison,
    same_size,
    sizes,
    sweep_curve,
)

__all__ = [
    "COLORS",
    "STYLE",
    "SweepCurve",
    "SweepGrid",
    "apply_report_style",
    "apply_style",
    "cell_edges",
    "color_map",
    "common_edges",
    "compare_same_size",
    "draw_companion",
    "draw_curve",
    "draw_decision_regions",
    "draw_gmm_contours",
    "draw_heatmap",
    "draw_histograms",
    "draw_qda_contours",
    "draw_references",
    "draw_residuals",
    "ellipse",
    "figure_data",
    "gaussian_density",
    "print_comparison",
    "report_figure",
    "report_style",
    "report_subplots",
    "same_size",
    "save_figure",
    "save_report_figure",
    "sizes",
    "style_axes",
    "subplots",
    "sweep_curve",
    "sweep_grid",
]
