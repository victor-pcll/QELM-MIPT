"""Detect overlaps in a Matplotlib figure: every text (tick labels, axis labels,
legend, annotations) against every other text, every data line / marker / errorbar,
the inset frames and the axes spines."""

import numpy as np


def _axes(fig):
    out = []

    def rec(a):
        out.append(a)
        for c in getattr(a, "child_axes", []):
            rec(c)

    for a in fig.axes:
        rec(a)
    seen = []
    [seen.append(a) for a in out if a not in seen]
    return seen


from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402


def _texts(fig):
    out = []
    for ax in _axes(fig):
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            tol = 1e-9 * max(1.0, abs(lo), abs(hi))
            for tk in (
                axis.get_major_ticks()[: len(axis.get_majorticklocs())]
                + axis.get_minor_ticks()[: len(axis.get_minorticklocs())]
            ):
                loc = tk.get_loc()
                if loc is None or not (lo - tol <= loc <= hi + tol):
                    continue
                for lab in (tk.label1, tk.label2):
                    if lab.get_visible() and lab.get_text().strip():
                        out.append(lab)
            if axis.label.get_visible() and axis.label.get_text().strip():
                out.append(axis.label)
        out += [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
        if ax.title.get_text().strip():
            out.append(ax.title)
        leg = ax.get_legend()
        if leg is not None:
            out += [t for t in leg.get_texts() if t.get_text().strip()]
    out += [t for t in fig.texts if t.get_visible() and t.get_text().strip()]
    return out


def _paths(fig, r):
    """Display-coordinate polylines of all data artists, densely sampled,
    plus marker boxes."""
    segs = []
    for ax in _axes(fig):
        clip = ax.get_window_extent(r)
        for art in ax.get_children():
            if (
                isinstance(art, Line2D)
                and art.get_visible()
                and art.get_label() != "_nolegend_"
                or isinstance(art, Line2D)
                and art.get_visible()
            ):
                xy = art.get_xydata()
                if len(xy) == 0:
                    continue
                d = art.get_transform().transform(xy)
                d = d[np.all(np.isfinite(d), axis=1)]
                if len(d) == 0:
                    continue
                ms = (
                    art.get_markersize() * fig.dpi / 72 / 2
                    if art.get_marker() not in (None, "None", "", " ")
                    else 0
                )
                ls = art.get_linestyle() not in ("None", "", " ")
                segs.append((d, ls, ms, clip, art))
            elif isinstance(art, LineCollection) and art.get_visible():
                for p in art.get_paths():
                    d = art.get_transform().transform(p.vertices)
                    segs.append((d, True, 0, clip, art))
    return segs


def _sample(d, ls, step=1.0):
    if not ls or len(d) < 2:
        return d
    pts = [d[0]]
    for a, b in zip(d[:-1], d[1:]):
        n = max(1, int(np.hypot(*(b - a)) / step))
        pts.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.vstack([np.atleast_2d(p) for p in pts])


def _name(art):
    xy = art.get_xydata() if isinstance(art, Line2D) else None
    if xy is not None and len(xy) and np.allclose(xy[:, 0], xy[0, 0]):
        return f"vline x={xy[0, 0]:.3f}"
    c = art.get_color() if isinstance(art, Line2D) else "bars"
    col = c if isinstance(c, str) else tuple(np.round(c, 2))
    where = "inset" if art.axes is not _axes(art.figure)[0] else "main"
    return f"{type(art).__name__}({col}) in {where}"


def check(fig, pad_pt=3.0):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pad = pad_pt * fig.dpi / 72
    texts = _texts(fig)
    issues = []
    boxes = [(t, t.get_window_extent(r).expanded(1, 1).padded(pad)) for t in texts]
    # text vs text
    tt = [(t, t.get_window_extent(r).padded(0.5 * fig.dpi / 72)) for t in texts]
    for i in range(len(tt)):
        for j in range(i + 1, len(tt)):
            if tt[i][1].overlaps(tt[j][1]):
                issues.append(
                    f"text '{tt[i][0].get_text()}' x text '{tt[j][0].get_text()}'"
                )
    # text vs data
    for d, ls, ms, clip, art in _paths(fig, r):
        pts = _sample(d, ls)
        inside = (
            (pts[:, 0] >= clip.x0)
            & (pts[:, 0] <= clip.x1)
            & (pts[:, 1] >= clip.y0)
            & (pts[:, 1] <= clip.y1)
        )
        pts = pts[inside]
        if len(pts) == 0:
            continue
        own_ticks = set()
        for ax_ in [art.axes]:
            for axis in (ax_.xaxis, ax_.yaxis):
                own_ticks |= set(axis.get_ticklabels())
        for t, b in boxes:
            if t in own_ticks:
                continue
            bb = b.padded(ms)
            if np.any(
                (pts[:, 0] > bb.x0)
                & (pts[:, 0] < bb.x1)
                & (pts[:, 1] > bb.y0)
                & (pts[:, 1] < bb.y1)
            ):
                issues.append(f"text '{t.get_text()}' x data {_name(art)}")
    # texts vs shaded bands / patches inside axes

    for ax in _axes(fig):
        for pt in ax.patches:
            if not pt.get_visible():
                continue
            pb = pt.get_window_extent(r)
            ab = ax.get_window_extent(r)
            pb = type(pb).from_extents(
                max(pb.x0, ab.x0),
                max(pb.y0, ab.y0),
                min(pb.x1, ab.x1),
                min(pb.y1, ab.y1),
            )
            for t, b in boxes:
                if b.overlaps(pb):
                    where = "main" if ax is fig.axes[0] else "inset"
                    issues.append(f"text '{t.get_text()}' x band in {where}")
    # inset frames vs data of the parent axes, and texts outside their own
    # axes crossing other axes frames
    main = fig.axes[0]
    for ins in _axes(fig)[1:]:
        ib = ins.get_window_extent(r)
        # include the inset's own tick/axis labels
        ib = ins.get_window_extent(r).padded(pad)
        for d, ls, ms, clip, art in _paths(fig, r):
            if art.axes is not main:
                continue
            pts = _sample(d, ls)
            bb = ib.padded(ms)
            hit = (
                (pts[:, 0] > bb.x0)
                & (pts[:, 0] < bb.x1)
                & (pts[:, 1] > bb.y0)
                & (pts[:, 1] < bb.y1)
            )
            if np.any(hit):
                import os

                if os.environ.get("OVDBG"):
                    print(
                        "DBG inset bbox",
                        ib,
                        "pt",
                        pts[hit][:2],
                        "axes",
                        main.get_window_extent(r),
                    )
                issues.append(f"inset frame x main data {_name(art)}")
        for t, b in boxes:
            if t.axes is main or t.figure is None:
                pass
        # main-axes texts vs inset
        for t, b in boxes:
            if (
                t.axes is main
                and t not in ins.findobj(Text)
                and b.overlaps(ib)
                and t.get_text() not in [x.get_text() for x in ins.findobj(Text)]
            ):
                issues.append(f"main text '{t.get_text()}' x inset")
    # inset texts and frames must stay inside the main axes, away from its spines
    mb = fig.axes[0].get_window_extent(r)
    for ins in _axes(fig)[1:]:
        own = (
            set(ins.xaxis.get_ticklabels())
            | set(ins.yaxis.get_ticklabels())
            | {ins.xaxis.label, ins.yaxis.label}
            | set(ins.texts)
        )
        for t, b in boxes:
            if t in own and not (
                b.x0 > mb.x0 and b.x1 < mb.x1 and b.y0 > mb.y0 and b.y1 < mb.y1
            ):
                issues.append(f"inset text '{t.get_text()}' x main frame")
    # legend frame vs data
    for ax in _axes(fig):
        leg = ax.get_legend()
        if leg is None:
            continue
        lb = leg.get_window_extent(r)
        for d, ls, ms, clip, art in _paths(fig, r):
            if art.axes is not ax or art in leg.get_lines():
                continue
            pts = _sample(d, ls)
            if np.any(
                (pts[:, 0] > lb.x0)
                & (pts[:, 0] < lb.x1)
                & (pts[:, 1] > lb.y0)
                & (pts[:, 1] < lb.y1)
            ):
                issues.append(f"legend x data {_name(art)}")
    return sorted(set(issues))


def debug(fig, needle):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in _axes(fig):
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                for lab in (tk.label1, tk.label2):
                    if needle in lab.get_text():
                        print(
                            "DBG",
                            axis.axis_name,
                            "loc",
                            tk.get_loc(),
                            "view",
                            axis.get_view_interval(),
                            "vis",
                            lab.get_visible(),
                            tk.get_visible(),
                            lab.get_window_extent(r),
                        )
