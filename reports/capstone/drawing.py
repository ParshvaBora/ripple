"""Drawing helpers that reproduce the diagram styles of the reference report.

Styles (taken from the reference's figures):
- "graphviz" blocks: rounded boxes filled #EEF2F7 (highlight #DCE8F5), dark slate border and
  arrows, dashed grey rounded clusters, beige cylinder for storage, Times serif text.
- "flow": numbered pipeline stages as large rounded boxes, four per row, snaking down with
  elbow connectors; fills grey-blue / blue / beige.
- "record": UML class / table boxes with a light-blue bold header.
- "sequence": participant boxes on top, dashed lifelines, labelled arrows.
- "use case": system boundary, stick-figure actors, light-blue ellipses, <<include>> /
  <<extend>> dashed arrows, legend (sans-serif, as in the reference).
- "activity": UML swimlanes with start / end nodes, fork bars and a decision diamond.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import (  # noqa: E402
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

SERIF = "Times New Roman"
SANS = "Arial"
INK = "#2C3E50"  # box borders and arrows
LIGHT = "#EEF2F7"  # default node fill
BLUE = "#DCE8F5"  # highlighted node fill
BEIGE = "#F5EBD9"  # storage / output fill
GREY = "#F2F2F2"  # external node fill
CLUSTER = "#7F7F7F"
UC_FILL = "#A8D8F8"  # use-case ellipse fill
NAVY = "#1F3A5F"  # chart bars
DPI = 220


def canvas(w: float, h: float, serif: bool = True):
    """Figure in inches with a data coordinate system equal to inches."""
    plt.rcParams["font.family"] = SERIF if serif else SANS
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, path) -> None:
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


# ---------------- graphviz look ----------------
def node(ax, x, y, w, h, text, fill=LIGHT, size=11, bold=False, r=0.12, lw=1.2):
    """Rounded node centred at (x, y). Returns its bounding box (x0, y0, x1, y1)."""
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fill,
            ec=INK,
            lw=lw,
            zorder=3,
        )
    )
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=size,
        zorder=4,
        fontweight="bold" if bold else "normal",
        linespacing=1.25,
    )
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def cluster(ax, x0, y0, x1, y1, label, size=11):
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=0,rounding_size=0.18",
            fc="none",
            ec=CLUSTER,
            lw=1.2,
            ls=(0, (5, 4)),
            zorder=1,
        )
    )
    ax.text((x0 + x1) / 2, y1 - 0.2, label, ha="center", va="center", fontsize=size, zorder=2)


def cylinder(ax, x, y, w, h, text, fill=BEIGE, size=11):
    e = 0.1
    yb, yt = y - h / 2 + e, y + h / 2 - e
    ax.add_patch(Ellipse((x, yb), w, 2 * e, fc=fill, ec=INK, lw=1.2, zorder=3))
    ax.add_patch(Rectangle((x - w / 2, yb), w, yt - yb, fc=fill, ec="none", zorder=3.2))
    for xx in (x - w / 2, x + w / 2):
        ax.plot([xx, xx], [yb, yt], color=INK, lw=1.2, zorder=3.3)
    ax.add_patch(Ellipse((x, yt), w, 2 * e, fc=fill, ec=INK, lw=1.2, zorder=3.4))
    ax.text(x, y - 0.05, text, ha="center", va="center", fontsize=size, zorder=6)
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def edge(ax, p, q, label=None, dashed=False, size=10, lx=0.08, ly=0.0, rad=0.0, color=INK):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="-|>,head_length=7,head_width=4",
            mutation_scale=1,
            color=color,
            lw=1.2,
            ls=(0, (5, 4)) if dashed else "-",
            connectionstyle=f"arc3,rad={rad}",
            zorder=2,
            shrinkA=0,
            shrinkB=0,
        )
    )
    if label:
        ax.text(
            (p[0] + q[0]) / 2 + lx,
            (p[1] + q[1]) / 2 + ly,
            label,
            fontsize=size,
            ha="left",
            va="center",
            zorder=4,
            bbox={"fc": "white", "ec": "none", "pad": 0.5},
        )


def bottom(b):
    return ((b[0] + b[2]) / 2, b[1])


def top(b):
    return ((b[0] + b[2]) / 2, b[3])


def left(b):
    return (b[0], (b[1] + b[3]) / 2)


def right(b):
    return (b[2], (b[1] + b[3]) / 2)


# ---------------- flow (snaking pipeline) ----------------
def flow(path, stages, per_row=4, size=15, box=(2.25, 1.15), gap=0.55, vgap=0.75):
    """stages: list of (text, kind) with kind in {'grey', 'blue', 'beige'}."""
    fills = {"grey": "#EEF1F6", "blue": "#DCE6F2", "beige": "#F7EBD9"}
    rows = (len(stages) + per_row - 1) // per_row
    bw, bh = box
    w = per_row * bw + (per_row - 1) * gap + 0.3
    h = rows * bh + (rows - 1) * vgap + 0.3
    fig, ax = canvas(w, h)
    pos = []
    for k, (text, kind) in enumerate(stages):
        r, c = divmod(k, per_row)
        x = 0.15 + c * (bw + gap) + bw / 2
        y = h - 0.15 - r * (bh + vgap) - bh / 2
        node(ax, x, y, bw, bh, text, fill=fills[kind], size=size, r=0.14, lw=1.4)
        pos.append((x, y))
    for k in range(len(stages) - 1):
        (x0, y0), (x1, y1) = pos[k], pos[k + 1]
        if abs(y0 - y1) < 1e-6:
            edge(ax, (x0 + bw / 2, y0), (x1 - bw / 2, y1))
        else:  # elbow: down from the last box, left, down into the next row's first box
            mid = y0 - bh / 2 - vgap / 2
            ax.plot([x0, x0], [y0 - bh / 2, mid], color=INK, lw=1.4)
            ax.plot([x0, x1], [mid, mid], color=INK, lw=1.4)
            edge(ax, (x1, mid), (x1, y1 + bh / 2))
    save(fig, path)


# ---------------- records (class / table boxes) ----------------
def record(ax, x, y, title, fields, w=2.3, size=9, lh=0.19, head=BLUE):
    """Box with a bold header at top-left (x, y). Returns its bounding box."""
    hh = 0.3
    h = hh + lh * len(fields) + 0.12
    ax.add_patch(Rectangle((x, y - hh), w, hh, fc=head, ec=INK, lw=1.1, zorder=3))
    ax.add_patch(Rectangle((x, y - h), w, h - hh, fc="white", ec=INK, lw=1.1, zorder=3))
    ax.text(
        x + w / 2,
        y - hh / 2,
        title,
        ha="center",
        va="center",
        fontsize=size + 1.5,
        fontweight="bold",
        zorder=4,
    )
    for k, f in enumerate(fields):
        ax.text(
            x + 0.08,
            y - hh - 0.08 - lh * (k + 0.5),
            f,
            ha="left",
            va="center",
            fontsize=size,
            zorder=4,
        )
    return (x, y - h, x + w, y)


# ---------------- sequence ----------------
def sequence(path, actors, messages, w=10.5, size=11):
    """messages: (from, to, text, dashed). Self-messages draw a short loop."""
    n = len(actors)
    h = 1.2 + 0.52 * len(messages)
    fig, ax = canvas(w, h)
    xs = [0.9 + k * (w - 1.8) / (n - 1) for k in range(n)]
    for x, a in zip(xs, actors, strict=True):
        node(ax, x, h - 0.35, 1.7, 0.4, a, fill=BLUE, size=size, r=0.05)
        ax.plot([x, x], [h - 0.55, 0.15], color=CLUSTER, lw=1, ls=(0, (4, 4)), zorder=1)
    ix = {a: k for k, a in enumerate(actors)}
    for k, (a, b, text, dashed) in enumerate(messages):
        y = h - 0.95 - 0.52 * k
        xa, xb = xs[ix[a]], xs[ix[b]]
        if a == b:
            ax.plot([xa, xa + 0.35, xa + 0.35], [y + 0.08, y + 0.08, y - 0.12], color=INK, lw=1.1)
            edge(ax, (xa + 0.35, y - 0.12), (xa + 0.02, y - 0.12))
            ax.text(xa + 0.45, y, text, fontsize=size - 1, va="center")
        else:
            edge(ax, (xa, y), (xb, y), dashed=dashed)
            ax.text(
                (xa + xb) / 2,
                y + 0.11,
                text,
                fontsize=size - 1,
                ha="center",
                va="bottom",
                bbox={"fc": "white", "ec": "none", "pad": 0.3},
            )
    save(fig, path)


# ---------------- use case (draw.io look, sans-serif) ----------------
def actor(ax, x, y, label, size=9):
    ax.add_patch(Circle((x, y + 0.42), 0.09, fc="white", ec="black", lw=1.1, zorder=4))
    ax.plot([x, x], [y + 0.33, y + 0.05], color="black", lw=1.1)
    ax.plot([x - 0.17, x + 0.17], [y + 0.24, y + 0.24], color="black", lw=1.1)
    ax.plot([x, x - 0.14], [y + 0.05, y - 0.15], color="black", lw=1.1)
    ax.plot([x, x + 0.14], [y + 0.05, y - 0.15], color="black", lw=1.1)
    ax.text(x, y - 0.22, label, ha="center", va="top", fontsize=size, linespacing=1.15)


def usecase(ax, x, y, text, w=1.7, h=0.5, size=8.5):
    ax.add_patch(Ellipse((x, y), w, h, fc=UC_FILL, ec="#2D5F8A", lw=1.1, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, zorder=4, linespacing=1.1)
    return (x, y, w, h)


def uc_edge(ax, p, q, kind=None, size=7.5):
    """kind None = association (solid), 'include' / 'extend' = dashed arrow with stereotype."""
    if kind is None:
        ax.plot([p[0], q[0]], [p[1], q[1]], color="black", lw=1.0, zorder=2)
        return
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="-|>,head_length=6,head_width=3.5",
            mutation_scale=1,
            color="black",
            lw=0.9,
            ls=(0, (4, 3)),
            zorder=2,
            shrinkA=0,
            shrinkB=0,
        )
    )
    ax.text(
        (p[0] + q[0]) / 2,
        (p[1] + q[1]) / 2 + 0.07,
        f"«{kind}»",
        fontsize=size,
        ha="center",
        va="bottom",
        zorder=4,
        bbox={"fc": "white", "ec": "none", "pad": 0.2},
    )


def uc_point(u, toward):
    """Point on ellipse u = (x, y, w, h) facing the point `toward`."""
    import math

    x, y, w, h = u
    a = math.atan2((toward[1] - y) / (h / 2), (toward[0] - x) / (w / 2))
    return (x + w / 2 * math.cos(a), y + h / 2 * math.sin(a))


def uc_legend(ax, x, y, extend=False, size=7):
    h = 1.05 if extend else 0.88
    ax.add_patch(Rectangle((x, y - h), 1.95, h, fc="#F7F7F7", ec="#777777", lw=0.8, zorder=3))
    ax.text(
        x + 0.08, y - 0.1, "Legend:", fontsize=size + 0.5, fontweight="bold", va="center", zorder=4
    )
    yy = y - 0.28
    ax.add_patch(Circle((x + 0.2, yy + 0.04), 0.035, fc="white", ec="black", lw=0.7, zorder=4))
    ax.plot([x + 0.2, x + 0.2], [yy, yy - 0.08], color="black", lw=0.7, zorder=4)
    ax.text(x + 0.45, yy - 0.02, "Actor", fontsize=size, va="center", zorder=4)
    yy -= 0.17
    ax.add_patch(Ellipse((x + 0.2, yy), 0.26, 0.11, fc=UC_FILL, ec="#2D5F8A", lw=0.7, zorder=4))
    ax.text(x + 0.45, yy, "Use Case", fontsize=size, va="center", zorder=4)
    yy -= 0.15
    ax.plot([x + 0.07, x + 0.33], [yy, yy], color="black", lw=0.8, zorder=4)
    ax.text(x + 0.45, yy, "Association", fontsize=size, va="center", zorder=4)
    yy -= 0.15
    ax.plot([x + 0.07, x + 0.33], [yy, yy], color="black", lw=0.8, ls=(0, (3, 2)), zorder=4)
    ax.text(x + 0.45, yy, "«include» Include Relationship", fontsize=size, va="center", zorder=4)
    if extend:
        yy -= 0.15
        ax.plot([x + 0.07, x + 0.33], [yy, yy], color="black", lw=0.8, ls=(0, (3, 2)), zorder=4)
        ax.text(x + 0.45, yy, "«extend» Extend Relationship", fontsize=size, va="center", zorder=4)


def boundary(ax, x0, y0, x1, y1, title, size=10.5):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="white", ec="black", lw=1.3, zorder=1))
    ax.text(
        (x0 + x1) / 2,
        y1 - 0.22,
        title,
        ha="center",
        va="center",
        fontsize=size,
        fontweight="bold",
        zorder=2,
    )


# ---------------- activity (swimlanes, sans-serif) ----------------
def act(ax, x, y, text, w=1.35, h=0.36, size=7.5):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.08",
            fc="white",
            ec="black",
            lw=0.9,
            zorder=3,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=size, zorder=4, linespacing=1.1)
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def a_edge(ax, p, q, label=None, size=7):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="-|>,head_length=5,head_width=3",
            mutation_scale=1,
            color="black",
            lw=0.8,
            zorder=2,
            shrinkA=0,
            shrinkB=0,
        )
    )
    if label:
        ax.text((p[0] + q[0]) / 2 + 0.05, (p[1] + q[1]) / 2 + 0.04, label, fontsize=size, zorder=4)


def a_poly(ax, pts):
    """Orthogonal connector through `pts`, arrow on the last segment."""
    for a, b in zip(pts[:-2], pts[1:-1], strict=True):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="black", lw=0.8, zorder=2)
    a_edge(ax, pts[-2], pts[-1])


def start(ax, x, y):
    ax.add_patch(Circle((x, y), 0.09, fc="black", zorder=4))


def finish(ax, x, y):
    ax.add_patch(Circle((x, y), 0.11, fc="white", ec="black", lw=1.0, zorder=4))
    ax.add_patch(Circle((x, y), 0.065, fc="black", zorder=5))


def bar(ax, x0, x1, y):
    ax.add_patch(Rectangle((x0, y - 0.035), x1 - x0, 0.07, fc="black", zorder=4))


def diamond(ax, x, y, text, w=0.9, h=0.5, size=7):
    ax.add_patch(
        Polygon(
            [(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)],
            closed=True,
            fc="white",
            ec="black",
            lw=0.9,
            zorder=3,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=size, zorder=4, linespacing=1.05)
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def note(ax, x, y, title, lines, w=1.55, size=6.8):
    h = 0.24 + 0.15 * len(lines)
    ax.add_patch(Rectangle((x, y - h), w, h, fc="white", ec="black", lw=0.8, zorder=3))
    ax.text(
        x + w / 2,
        y - 0.12,
        title,
        ha="center",
        va="center",
        fontsize=size + 0.5,
        fontweight="bold",
        zorder=4,
    )
    for k, s in enumerate(lines):
        ax.text(x + 0.08, y - 0.3 - 0.15 * k, "- " + s, fontsize=size, va="center", zorder=4)
    return (x, y - h, x + w, y)


def lanes(ax, x0, x1, y0, y1, names, widths, title, subtitle, size=8):
    ax.text(
        (x0 + x1) / 2, y1 + 0.42, title, ha="center", va="center", fontsize=11.5, fontweight="bold"
    )
    ax.text((x0 + x1) / 2, y1 + 0.17, subtitle, ha="center", va="center", fontsize=8.5)
    tot = sum(widths)
    xs = [x0]
    for wd in widths:
        xs.append(xs[-1] + (x1 - x0) * wd / tot)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="white", ec="black", lw=1.1, zorder=0))
    ax.plot([x0, x1], [y1 - 0.32, y1 - 0.32], color="black", lw=1.0, zorder=1)
    for a, b, nm in zip(xs[:-1], xs[1:], names, strict=True):
        ax.plot([b, b], [y0, y1], color="black", lw=1.0, zorder=1)
        ax.text(
            (a + b) / 2, y1 - 0.16, nm, ha="center", va="center", fontsize=size, fontweight="bold"
        )
    return [(a + b) / 2 for a, b in zip(xs[:-1], xs[1:], strict=True)]
