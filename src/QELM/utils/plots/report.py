"""Report style: figures drawn at their final size, in the font of the text.

A figure of the EPFL report is included with ``\\includegraphics[width=
\\columnwidth]`` (one column of the two-column ``article``) or ``[width=
\\textwidth]`` (``figure*`` and the supplementary material). If the PDF is
drawn at exactly that width, LaTeX does not rescale it, and a 10 pt label
in Matplotlib stays a 10 pt label on paper, in the same font as the text.

The widths below were measured by compiling the report's preamble
(``\\documentclass[a4paper,twocolumn]{article}``, ``geometry`` with
2 cm margins, then ``fullpage``, body in ``\\small``) and printing
``\\the\\columnwidth`` and ``\\the\\textwidth``. ``fullpage`` is loaded after
``geometry`` and resets
the margins to 1 in, which is why the text is 453 pt wide and not 17 cm.
If the preamble changes, print both lengths again and update
:data:`COLUMN_WIDTH_PT`, :data:`TEXT_WIDTH_PT` and :data:`FONT_SIZE_PT`.

Usage::

    from QELM.utils.plots.report import report_subplots, save_report_figure

    fig, ax = report_subplots(width="column")  # or width="full"
    ...
    save_report_figure(fig, "figures/report/main/fig_x.pdf")

Text is set by LaTeX itself (``text.usetex``) with the fonts of the report
(Computer Modern, T1 encoding) when a LaTeX installation is found, and by
Matplotlib's Computer Modern ``mathtext`` otherwise.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

PT_PER_INCH = 72.27  # TeX points per inch

# \the\columnwidth and \the\textwidth of the report, in TeX points.
COLUMN_WIDTH_PT = 221.48395
TEXT_WIDTH_PT = 452.9679
# Size of the body text, in points: the class is 10 pt, but the report
# switches to \small (9 pt) right after \begin{document}. Insets may use
# \footnotesize of that class (8 pt), never less.
FONT_SIZE_PT = 9.0
SMALL_FONT_SIZE_PT = 8.0

Width = Literal["column", "full"]

GOLDEN = (5**0.5 - 1) / 2  # height / width of a single panel by default

# Preamble given to LaTeX when it typesets the labels: the font encoding
# and the math packages and macros of the report.
LATEX_PREAMBLE = "\n".join(
    [
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{amsmath}",
        r"\usepackage{amssymb}",
        r"\usepackage{upgreek}",
        r"\providecommand{\Tr}{\operatorname{Tr}}",
        r"\providecommand{\Var}{\operatorname{Var}}",
        r"\providecommand{\E}{\mathbb{E}}",
        r"\providecommand{\Id}{\mathbb{I}}",
        r"\providecommand{\Span}{\operatorname{span}}",
        r"\providecommand{\supp}{\operatorname{supp}}",
        r"\providecommand{\Sc}{\mathcal{S}}",
        r"\providecommand{\ket}[1]{\lvert #1\rangle}",
        r"\providecommand{\bra}[1]{\langle #1\rvert}",
    ]
)


def width_inches(width: Width | float) -> float:
    """Width of a report figure in inches.

    Args:
        width: ``"column"`` (``\\columnwidth``), ``"full"``
            (``\\textwidth``, for ``figure*`` and the supplementary
            material), or a fraction of ``\\textwidth`` in ``(0, 1]``.
    """
    if width == "column":
        return COLUMN_WIDTH_PT / PT_PER_INCH
    if width == "full":
        return TEXT_WIDTH_PT / PT_PER_INCH
    if isinstance(width, float | int) and 0 < width <= 1:
        return float(width) * TEXT_WIDTH_PT / PT_PER_INCH
    raise ValueError(f"width must be 'column', 'full' or in (0, 1], got {width!r}")


def figsize(
    width: Width | float = "column", ratio: float = GOLDEN
) -> tuple[float, float]:
    """``(width, height)`` in inches, with ``height = ratio * width``."""
    w = width_inches(width)
    return (w, ratio * w)


def latex_available() -> bool:
    """Whether ``text.usetex`` can run (``latex``, ``dvipng`` or Ghostscript)."""
    return shutil.which("latex") is not None and (
        shutil.which("gs") is not None or shutil.which("dvipng") is not None
    )


def report_rc(usetex: bool | None = None) -> dict[str, Any]:
    """Matplotlib settings of the report style.

    Every text of the figure (labels, ticks, legend, titles) has the size of
    the body text; :data:`SMALL_FONT_SIZE_PT` (``\\footnotesize``) is meant
    for insets only, set explicitly where it is used.

    Args:
        usetex: Typeset text with LaTeX. ``None`` uses LaTeX when
            :func:`latex_available`.
    """
    if usetex is None:
        usetex = latex_available()
    size = FONT_SIZE_PT
    rc: dict[str, Any] = {
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "cmr10", "DejaVu Serif"],
        "font.size": size,
        "axes.titlesize": size,
        "axes.titleweight": "normal",
        "axes.titlepad": 4,
        "axes.labelsize": size,
        "axes.labelpad": 3,
        "xtick.labelsize": size,
        "ytick.labelsize": size,
        "legend.fontsize": size,
        "legend.title_fontsize": size,
        "legend.frameon": False,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.3,
        "figure.titlesize": size,
        "figure.titleweight": "normal",
        "axes.grid": False,
        "axes.linewidth": 0.6,
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "errorbar.capsize": 0,
        "mathtext.fontset": "cm",
        "mathtext.rm": "serif",
        "text.usetex": usetex,
        "text.latex.preamble": LATEX_PREAMBLE,
        "savefig.format": "pdf",
        "savefig.dpi": 300,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0,
        "pdf.fonttype": 42,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 1 / 72,
        "figure.constrained_layout.w_pad": 1 / 72,
    }
    return rc


def apply_report_style(usetex: bool | None = None) -> None:
    """Set :func:`report_rc` in ``plt.rcParams`` for the figures created next."""
    plt.rcParams.update(cast(Any, report_rc(usetex)))


@contextmanager
def report_style(usetex: bool | None = None) -> Iterator[None]:
    """The report style inside a ``with`` block only."""
    with mpl.rc_context(cast(Any, report_rc(usetex))):
        yield


def report_figure(
    width: Width | float = "column", ratio: float = GOLDEN, **kwargs: Any
) -> Figure:
    """``plt.figure`` at the final size of the report, in the report style."""
    apply_report_style(kwargs.pop("usetex", None))
    return plt.figure(figsize=figsize(width, ratio), **kwargs)


def report_subplots(
    nrows: int = 1,
    ncols: int = 1,
    width: Width | float = "column",
    ratio: float | None = None,
    **kwargs: Any,
) -> tuple[Figure, Any]:
    """``plt.subplots`` at the final size of the report, in the report style.

    Args:
        nrows, ncols: Grid of panels.
        width: See :func:`width_inches`.
        ratio: Height over width of the whole figure. ``None`` gives each
            panel the golden ratio.
        kwargs: Passed to ``plt.subplots`` (``usetex`` goes to the style).
    """
    apply_report_style(kwargs.pop("usetex", None))
    if ratio is None:
        ratio = GOLDEN * nrows / ncols
    return plt.subplots(nrows, ncols, figsize=figsize(width, ratio), **kwargs)


def save_report_figure(fig: Figure, path: str | Path, png: bool = False) -> Path:
    """Save ``fig`` as a vector PDF at its exact size (no tight bounding box).

    A tight bounding box would crop the figure and change its width, so that
    LaTeX would rescale it and the text would no longer have the size of
    the body text. Layout is left to ``constrained_layout``.

    Args:
        fig: The figure.
        path: Output path; the suffix is replaced by ``.pdf``.
        png: Also save a 300 dpi PNG preview next to it.

    Returns:
        The path of the PDF.
    """
    pdf = Path(path).with_suffix(".pdf")
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, format="pdf", bbox_inches=None, pad_inches=0.0)
    if png:
        fig.savefig(pdf.with_suffix(".png"), dpi=300, bbox_inches=None)
    return pdf
