"""
String art visualiser.

Draws a circle, the square of side n inscribed in it (divided into a grid of
m x m sub-squares), and k points evenly spaced around the circle.

Chords: pass a 0/1 list with one entry per pair (u, v), u < v, in the order
(0,1), (0,2), ..., (0,k-1), (1,2), ..., (k-2,k-1)  ->  k*(k-1)/2 entries.
A 1 means chord u-v is drawn.

Examples:
    python string_art.py --n 4 --m 1 --k 24
    python string_art.py --n 6 --m 2 --k 36 --save out.png
"""

import argparse
import itertools
import math

import matplotlib.pyplot as plt
import numpy as np


def circle_points(k, radius, start_deg=45.0):
    """k evenly spaced points on the circle. Starting at 45 deg means the
    square's corners land on points whenever k is a multiple of 4."""
    angles = np.deg2rad(start_deg) + 2 * np.pi * np.arange(k) / k
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def chord_pairs(k):
    """All (u, v) with u < v, in the order the 0/1 list uses."""
    return list(itertools.combinations(range(k), 2))


def draw_base(ax, n, m, k, start_deg=45.0, label_points=True):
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
            ax.annotate(str(i), (x * 1.08, y * 1.08), ha="center", va="center",
                        fontsize=8)

    lim = radius * 1.2
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
    return pts


def draw_chords(ax, pts, used):
    """Draw chord (u, v) wherever used[index] == 1."""
    pairs = chord_pairs(len(pts))
    if len(used) != len(pairs):
        raise ValueError(f"Expected {len(pairs)} chord values for k={len(pts)}, "
                         f"got {len(used)}")
    for (u, v), on in zip(pairs, used):
        if on:
            ax.plot([pts[u, 0], pts[v, 0]], [pts[u, 1], pts[v, 1]],
                    color="tab:green", lw=0.8, zorder=3)


def main():
    p = argparse.ArgumentParser(description="String art visualiser")
    p.add_argument("--n", type=float, default=4, help="side length of the square")
    p.add_argument("--m", type=float, default=1, help="side length of the sub-squares")
    p.add_argument("--k", type=int, default=24, help="number of points on the circle")
    p.add_argument("--start", type=float, default=45.0,
                   help="angle (degrees) of point 0; default 45 puts it on a square corner")
    p.add_argument("--chords", type=str, default=None,
                   help="comma-separated 0/1 list, one per pair (u,v) with u<v")
    p.add_argument("--no-labels", action="store_true", help="hide point numbers")
    p.add_argument("--save", type=str, default=None, help="save to file instead of showing")
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(7, 7))
    pts = draw_base(ax, args.n, args.m, args.k, args.start, not args.no_labels)
    if args.chords:
        draw_chords(ax, pts, [int(c) for c in args.chords.split(",")])
    ax.set_title(f"n={args.n:g}, m={args.m:g}, k={args.k}")

    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Saved to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
