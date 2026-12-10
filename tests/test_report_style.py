"""Report style: figures at the exact width of the report, text at 9 pt."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from collections.abc import Iterator  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from QELM.utils.plots import report  # noqa: E402
from QELM.utils.plots.report import (  # noqa: E402
    figsize,
    report_rc,
    report_subplots,
    save_report_figure,
    width_inches,
)


@pytest.fixture(autouse=True)
def restore_rcparams() -> Iterator[None]:
    """The report style sets ``plt.rcParams``: restore them for the next tests."""
    with matplotlib.rc_context():
        yield


def test_widths_match_latex_lengths() -> None:
    assert width_inches("column") == pytest.approx(221.48395 / 72.27)
    assert width_inches("full") == pytest.approx(452.9679 / 72.27)
    assert width_inches(0.5) == pytest.approx(0.5 * 452.9679 / 72.27)
    # two columns and the column separation (10 pt) make the text width
    assert 2 * report.COLUMN_WIDTH_PT + 10 == pytest.approx(report.TEXT_WIDTH_PT)


@pytest.mark.parametrize("bad", ["page", 0, 1.5, -0.2])
def test_bad_width_raises(bad: object) -> None:
    with pytest.raises(ValueError):
        width_inches(bad)  # type: ignore[arg-type]


def test_figsize_ratio() -> None:
    w, h = figsize("full", 0.4)
    assert h == pytest.approx(0.4 * w)


def test_every_text_has_the_body_size() -> None:
    rc = report_rc(usetex=False)
    for key in (
        "font.size",
        "axes.labelsize",
        "axes.titlesize",
        "xtick.labelsize",
        "ytick.labelsize",
        "legend.fontsize",
    ):
        assert rc[key] == report.FONT_SIZE_PT == 9.0
    assert rc["mathtext.fontset"] == "cm"
    assert rc["text.usetex"] is False


def test_saved_pdf_has_the_exact_width(tmp_path: Path) -> None:
    fig, ax = report_subplots(1, 2, width="full", usetex=False)
    ax[0].plot([0, 1], [0, 1])
    ax[0].set_xlabel(r"$p$")
    pdf = save_report_figure(fig, tmp_path / "f.png", png=True)
    plt.close(fig)
    assert pdf.suffix == ".pdf" and pdf.exists()
    assert pdf.with_suffix(".png").exists()
    data = pdf.read_bytes()
    # MediaBox in PostScript points (1/72 in), width = \textwidth
    start = data.index(b"/MediaBox")
    box = data[start : data.index(b"]", start)].split(b"[")[1].split()
    width_bp = float(box[2]) - float(box[0])
    assert width_bp == pytest.approx(report.TEXT_WIDTH_PT / 72.27 * 72, abs=0.01)
