"""
String art visualiser.

Draws a circle, the square of side n inscribed in it (divided into a grid of
m x m sub-squares), and k points evenly spaced around the circle.

Edges file (--edges FILE): one edge per line, e.g.
    e1,2 = 1      # draw chord between points 1 and 2
    e1,3 = 0      # don't draw it
    e0,k-1 = 1    # point numbers can use k with + - * / % and brackets
    e0,k/2 = 1    # (division rounds down)
    e0,* = 1      # * = every point: chords from 0 to all other points
    e0,1..5 = 1   # a..b = points a to b (inclusive)
    e0,3 = 0      # lines are applied in order, so = 0 can remove an edge
                  # that an earlier line switched on
Text after # is ignored. Point numbers match the labels in the plot
(0..k-1 by default; add --one-based to number the points 1..k instead).

Examples:
    python3 string_art.py --n 4 --m 1 --k 24
    python3 string_art.py --k 24 --edges edges.txt
    python3 string_art.py --n 6 --m 2 --k 36 --save out.png

Without --save, a window opens with sliders to change n, m, k and the start
angle, and a "Reload edges" button that re-reads the edges file.
"""

import argparse
import ast
import itertools
import math
import operator
import re

import matplotlib.pyplot as plt
import numpy as np


def circle_points(k, radius, start_deg=45.0):
    """k evenly spaced points on the circle. Starting at 45 deg means the
    square's corners land on points whenever k is a multiple of 4."""
    angles = np.deg2rad(start_deg) + 2 * np.pi * np.arange(k) / k
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def chord_pairs(k):
    """All (u, v) with u < v, in the order the --chords 0/1 list uses."""
    return list(itertools.combinations(range(k), 2))


def draw_base(ax, n, m, k, start_deg=45.0, label_points=True, first=0):
    radius = n / math.sqrt(2)  # square inscribed in circle: diagonal = diameter
    half = n / 2

    # Circle
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="black", lw=1.5))

    # Sub-square grid lines (every m units across the square)
    steps = np.arange(-half, half + 1e-9, m)
    if not math.isclose(steps[-1], half):
        steps = np.append(steps, half)  # last strip is narrower if m doesn't divide n
    for s in steps:
        ax.plot([s, s], [-half, half], color="lightgray", lw=0.8, zorder=1)
        ax.plot([-half, half], [s, s], color="lightgray", lw=0.8, zorder=1)

    # Square outline
    ax.add_patch(plt.Rectangle((-half, -half), n, n, fill=False,
                               color="tab:blue", lw=1.5, zorder=2))

    # Points on the circle
    pts = circle_points(k, radius, start_deg)
    ax.scatter(pts[:, 0], pts[:, 1], color="tab:red", s=20, zorder=4)
    if label_points:
        for i, (x, y) in enumerate(pts):
            ax.annotate(str(i + first), (x * 1.08, y * 1.08), ha="center",
                        va="center", fontsize=8)

    lim = radius * 1.2
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
    return pts


EDGE_RE = re.compile(r"^\s*e\s*([^,=]+?)\s*,\s*([^,=]+?)\s*=\s*([01])\s*$", re.I)

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.floordiv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod}


def eval_point(expr, k):
    """Evaluate a point number such as '5', 'k-1', 'k/2' or '(k/4)*3'.
    Only whole numbers, k, + - * / // % and brackets are allowed.
    Division rounds down, so k/2 with k=25 gives 12."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name) and node.id.lower() == "k":
            return k
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        raise ValueError(f"can't understand point '{expr}'")
    try:
        return ev(ast.parse(expr.strip(), mode="eval"))
    except (SyntaxError, ZeroDivisionError):
        raise ValueError(f"can't understand point '{expr}'")


def read_edges(path):
    """Read lines like 'e1,2 = 1', 'e0,k-1 = 1', 'e0,* = 1' or 'e0,1..5 = 0'.
    Returns a list of (u_spec, v_spec, on) in file order; they're expanded
    for a particular k by expand_edges()."""
    rules = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            match = EDGE_RE.match(line)
            if not match:
                raise ValueError(f"{path} line {lineno}: can't read '{line}' "
                                 f"(expected something like e1,2 = 1)")
            u, v, on = match.groups()
            try:
                expand_spec(u, 4, 0), expand_spec(v, 4, 0)  # check it makes sense
            except ValueError as e:
                raise ValueError(f"{path} line {lineno}: {e}")
            rules.append((u, v, on == "1"))
    return rules


def expand_spec(spec, k, first):
    """Turn one side of an edge into a list of point numbers (as written in
    the file): '*' = every point, 'a..b' = a to b inclusive, else one point."""
    spec = spec.strip()
    if spec == "*":
        return list(range(first, k + first))
    if ".." in spec:
        lo, hi = spec.split("..", 1)
        lo, hi = eval_point(lo, k), eval_point(hi, k)
        return list(range(lo, hi + 1))
    return [eval_point(spec, k)]


def expand_edges(rules, k, first):
    """Apply the rules in order (later lines override earlier ones) and
    return the set of 0-based (u, v) pairs, u < v, that are switched on."""
    on_edges = set()
    for u_spec, v_spec, on in rules:
        for u in expand_spec(u_spec, k, first):
            for v in expand_spec(v_spec, k, first):
                if u == v:
                    continue
                pair = (min(u, v) - first, max(u, v) - first)
                if on:
                    on_edges.add(pair)
                else:
                    on_edges.discard(pair)
    return sorted(on_edges)


def chords_to_edges(used, k):
    """Turn a 0/1 list (one per pair u<v) into a list of (u, v) pairs."""
    pairs = chord_pairs(k)
    if len(used) != len(pairs):
        return None
    return [pair for pair, on in zip(pairs, used) if on]


def draw_edges(ax, pts, edges):
    """Draw each (u, v) chord. Returns how many were skipped because a point
    number is out of range for the current k."""
    k = len(pts)
    skipped = 0
    for u, v in edges:
        if not (0 <= u < k and 0 <= v < k) or u == v:
            skipped += 1
            continue
        ax.plot([pts[u, 0], pts[v, 0]], [pts[u, 1], pts[v, 1]],
                color="tab:green", lw=0.8, zorder=3)
    return skipped


def get_edges(args, k):
    first = 1 if args.one_based else 0
    edges = []
    if args.edges:
        edges += expand_edges(read_edges(args.edges), k, first)
    if args.chords:
        from_list = chords_to_edges([int(c) for c in args.chords.split(",")], k)
        if from_list is None:
            print("Note: --chords list doesn't match k, ignoring it")
        else:
            edges += from_list
    return edges


def render(ax, n, m, k, start, labels, args):
    ax.clear()
    first = 1 if args.one_based else 0
    pts = draw_base(ax, n, m, k, start, labels, first)
    note = ""
    try:
        skipped = draw_edges(ax, pts, get_edges(args, k))
        if skipped:
            note = (f"\n({skipped} edge(s) skipped: point number outside "
                    f"{first}..{k - 1 + first})")
    except (OSError, ValueError) as e:
        note = f"\n(edges file error: {e})"
    ax.set_title(f"n={n:g}, m={m:g}, k={k}{note}", fontsize=10)


def interactive(args):
    from matplotlib.widgets import Button, CheckButtons, Slider

    fig = plt.figure(figsize=(8, 9.5))
    ax = fig.add_axes([0.05, 0.30, 0.9, 0.65])

    s_n = Slider(fig.add_axes([0.20, 0.20, 0.50, 0.03]), "n (square)", 1, 20,
                 valinit=args.n, valstep=0.5)
    s_m = Slider(fig.add_axes([0.20, 0.15, 0.50, 0.03]), "m (sub-square)", 0.25, 10,
                 valinit=args.m, valstep=0.25)
    s_k = Slider(fig.add_axes([0.20, 0.10, 0.50, 0.03]), "k (points)", 3, 120,
                 valinit=args.k, valstep=1)
    s_start = Slider(fig.add_axes([0.20, 0.05, 0.50, 0.03]), "start angle", 0, 360,
                     valinit=args.start, valstep=1)
    check = CheckButtons(fig.add_axes([0.82, 0.11, 0.14, 0.06]), ["labels"],
                         [not args.no_labels])
    reload_btn = Button(fig.add_axes([0.82, 0.04, 0.14, 0.05]), "Reload edges")

    def update(_=None):
        n = s_n.val
        m = min(s_m.val, n)  # sub-squares can't be bigger than the square
        render(ax, n, m, int(s_k.val), s_start.val,
               check.get_status()[0], args)
        fig.canvas.draw_idle()

    for s in (s_n, s_m, s_k, s_start):
        s.on_changed(update)
    check.on_clicked(update)
    reload_btn.on_clicked(update)  # re-reads the edges file after you edit it

    update()
    # keep references alive so the widgets keep responding
    fig._widgets = (s_n, s_m, s_k, s_start, check, reload_btn)
    return fig


def main():
    p = argparse.ArgumentParser(description="String art visualiser")
    p.add_argument("--n", type=float, default=4, help="side length of the square")
    p.add_argument("--m", type=float, default=1, help="side length of the sub-squares")
    p.add_argument("--k", type=int, default=24, help="number of points on the circle")
    p.add_argument("--start", type=float, default=45.0,
                   help="angle (degrees) of point 0; default 45 puts it on a square corner")
    p.add_argument("--chords", type=str, default=None,
                   help="comma-separated 0/1 list, one per pair (u,v) with u<v")
    p.add_argument("--edges", type=str, default=None,
                   help="file with lines like 'e1,2 = 1' saying which chords to draw")
    p.add_argument("--one-based", action="store_true",
                   help="number points 1..k instead of 0..k-1 (labels and edges file)")
    p.add_argument("--no-labels", action="store_true", help="hide point numbers")
    p.add_argument("--save", type=str, default=None,
                   help="save to file (no window, no sliders)")
    args = p.parse_args()

    if args.save:
        fig, ax = plt.subplots(figsize=(7, 7))
        render(ax, args.n, args.m, args.k, args.start, not args.no_labels, args)
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Saved to {args.save}")
    else:
        interactive(args)
        plt.show()


if __name__ == "__main__":
    main()
