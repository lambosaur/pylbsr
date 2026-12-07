"""Flat-exterior-loop layout of an RNA secondary structure.

The exterior loop is a straight horizontal backbone read 5'->3' from left to right, and the
helices rooted on it stand on it, above it (the VARNA "Radiate + flat exterior loop" style).
A helix at either end of the structure, with no backbone segment beyond it, can reach below
the backbone on that outer side.
ViennaRNA has no such layout (its layouts all curve the exterior loop), so each helix subtree
is laid out by a ViennaRNA layout engine and then rigidly placed on the backbone.

Spacing rules, all in units of one backbone step:

- an unpaired exterior nucleotide advances the cursor by `spacing`;
- a helix subtree advances the cursor past its *full* width (a layout can lean a helix
  outside its closing pair), plus `gap`.

Consecutive exterior nucleotides are therefore unevenly spaced around helices, which is what
keeps neighbouring helices from overlapping. Each subtree is scaled uniformly (scaling only x
would shear the helix).

A hairpin loop with fewer than 3 unpaired nucleotides (as when a consensus structure is
projected onto a gapped alignment row) is laid out as if it had 3, and the placeholders are
dropped: the loop is drawn open. Without this, the layout engines crowd or cross such loops,
and RNApuzzler can crash on them.

Only nested structures in `(`/`)`/`.` dot-bracket notation are supported (no pseudoknots).
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import numpy as np
import RNA

Engine = Literal["auto", "naview", "simple", "puzzler"]

# ViennaRNA plot types, as in RNA.PLOT_TYPE_* (missing as named constants before 2.7).
_PLOT_TYPE = {"simple": 0, "naview": 1, "puzzler": 4}
# Smallest hairpin loop the layout engines get (ViennaRNA's minimal hairpin size).
_MIN_HAIRPIN = 3
# RNA.cvar.rna_plot_type is process-wide: one layout at a time, across threads.
_PLOT_TYPE_LOCK = threading.Lock()


def pair_table(structure: str) -> list[int]:
    """Return the 0-based partner of each position, or -1 if unpaired.

    Args:
        structure: Nested dot-bracket string; only `(`, `)` and `.` are allowed.

    Returns:
        List of length `len(structure)`.

    Raises:
        ValueError: if the brackets are unbalanced or another character is present.
    """
    table = [-1] * len(structure)
    stack: list[int] = []
    for k, c in enumerate(structure):
        if c == "(":
            stack.append(k)
        elif c == ")":
            if not stack:
                raise ValueError(f"unbalanced ')' at position {k}")
            i = stack.pop()
            table[i], table[k] = k, i
        elif c != ".":
            raise ValueError(f"unsupported character {c!r} at position {k}")
    if stack:
        raise ValueError(f"unbalanced '(' at position {stack[-1]}")
    return table


def pair_list(structure: str) -> list[tuple[int, int]]:
    """Return the base pairs as 0-based (i, j) tuples with i < j, in 5'->3' order of i."""
    return [(i, j) for i, j in enumerate(pair_table(structure)) if j > i]


@contextmanager
def _plot_type(engine: str) -> Iterator[None]:
    """Temporarily set ViennaRNA's global layout type (read by RNA.get_xy_coordinates).

    Holds a lock, so threads laying out at once do not get each other's engine. Code outside
    pylbsr that sets `RNA.cvar.rna_plot_type` itself is not covered.
    """
    with _PLOT_TYPE_LOCK:
        old = RNA.cvar.rna_plot_type
        RNA.cvar.rna_plot_type = _PLOT_TYPE[engine]
        try:
            yield
        finally:
            RNA.cvar.rna_plot_type = old


def engine_coordinates(structure: str, engine: Literal["naview", "simple", "puzzler"]) -> np.ndarray:
    """Return the raw ViennaRNA layout of `structure`, scaled so one backbone step = 1.

    Args:
        structure: Dot-bracket string.
        engine: ViennaRNA layout: `naview`, `simple` (radial) or `puzzler` (RNApuzzler).

    Returns:
        Float array of shape (len(structure), 2).

    Raises:
        ValueError: if `engine` is `puzzler` and `structure` has a hairpin loop without
            unpaired nucleotides (`()`), on which RNApuzzler crashes or never returns; or if
            the layout has non-finite coordinates (RNApuzzler, on some tiny hairpin loops).
    """
    if engine == "puzzler" and "()" in structure:
        raise ValueError("RNApuzzler cannot lay out a hairpin loop without unpaired nucleotides")
    with _plot_type(engine):
        c = RNA.get_xy_coordinates(structure)
        p = np.array([[c.get(k).X, c.get(k).Y] for k in range(len(structure))], dtype=float)
    if not np.isfinite(p).all():
        raise ValueError(f"the {engine} layout has non-finite coordinates")
    if len(p) < 2:
        return p
    return p / max(float(np.median(np.linalg.norm(np.diff(p, axis=0), axis=1))), 1e-9)


def min_distance(xy: np.ndarray) -> float:
    """Return the smallest distance between two distinct nucleotides (inf if fewer than 2).

    Note: builds the full n x n distance matrix, fine up to a few thousand nucleotides
    (see issue #9).
    """
    if len(xy) < 2:
        return float("inf")
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def _pad_hairpins(structure: str, size: int = _MIN_HAIRPIN) -> tuple[str, np.ndarray]:
    """Widen each hairpin loop to at least `size` unpaired nucleotides.

    Returns the padded structure and, for each nucleotide of `structure`, its position in it.
    """
    parts: list[str] = []
    idx: list[int] = []
    i = n = 0
    for m in re.finditer(r"\(\.*\)", structure):
        b = m.end() - 1  # the loop's closing ")"
        extra = max(size - (b - m.start() - 1), 0)
        parts.append(structure[i:b] + "." * extra)
        idx.extend(range(n, n + b - i))
        n += b - i + extra
        i = b
    parts.append(structure[i:])
    idx.extend(range(n, n + len(structure) - i))
    return "".join(parts), np.array(idx)


def _oriented(p: np.ndarray) -> np.ndarray:
    """Return a subtree layout with its closing pair on the x axis, 5' base at the origin.

    The helix grows upward (positive y).
    """
    p = p - (p[0] + p[-1]) / 2
    v = p[-1] - p[0]
    ang = -np.arctan2(v[1], v[0])  # closing pair along +x
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    p = p @ rot.T
    if p[:, 1].mean() < 0:  # grow upward
        p[:, 1] *= -1
    return np.asarray(p - p[0])


def _defects(
    p: np.ndarray, sub: str, min_dist: float, sides: tuple[bool, bool]
) -> tuple[int, int, float]:
    """Return (crossings, nucleotides under the backbone, -min distance) of a subtree.

    All three are minimal when the layout is clean. `sides` tells whether an exterior
    backbone segment enters the subtree on the left (5') / leaves it on the right (3'); a
    nucleotide below the backbone on such a side, outside the closing pair, would cross it.
    """
    inner = p[1:-1]
    low = inner[:, 1] < -0.05
    below = int((low & sides[0] & (inner[:, 0] < p[0, 0])).sum())
    below += int((low & sides[1] & (inner[:, 0] > p[-1, 0])).sum())
    return segment_crossings(p, sub), below, -min(min_distance(p), min_dist)


def _subtree_coordinates(
    sub: str, engine: Engine, min_dist: float, sides: tuple[bool, bool] = (True, True)
) -> np.ndarray:
    """Lay out and orient one helix subtree.

    `auto` tries naview, then the radial layout, then RNApuzzler, and keeps the first clean
    layout (no crossing, nothing under the backbone next to it, no nucleotides closer than
    `min_dist`);
    if none is clean, the one with the fewest defects. naview packs multiloops with few
    unpaired bases so tightly that nodes collide; the radial layout is roomier for small
    domains, RNApuzzler is safe for large ones. A candidate that raises `ValueError` (see
    `engine_coordinates`) is skipped.

    Tiny hairpin loops are padded for the engines (see `_pad_hairpins`), and the placeholders
    are dropped before the layout is checked.
    """
    padded, idx = _pad_hairpins(sub)
    if engine != "auto":
        return _oriented(engine_coordinates(padded, engine)[idx])
    best, best_defects = None, None
    for candidate in ("naview", "simple", "puzzler"):
        try:
            p = _oriented(engine_coordinates(padded, candidate)[idx])
        except ValueError:
            continue
        defects = _defects(p, sub, min_dist, sides)
        if defects == (0, 0, -min_dist):
            return p
        if best_defects is None or defects < best_defects:
            best, best_defects = p, defects
    if best is None:
        raise ValueError(f"no layout engine gave finite coordinates for {sub!r}")
    return best


def flat_coordinates(
    structure: str,
    engine: Engine = "auto",
    spacing: float = 1.0,
    gap: float = 2.6,
    min_dist: float = 0.6,
) -> np.ndarray:
    """Return 2D coordinates with the exterior loop on y = 0 and helices above it.

    Example:
        >>> xy = flat_coordinates("..((((...))))..")
        >>> xy.shape
        (15, 2)
        >>> bool((xy[[0, 1, 13, 14], 1] == 0).all())
        True

    Note: `auto` checks each helix domain (a helix on the backbone and everything inside it)
    for collisions and crossings, with memory quadratic in its size. Fine up to ~2 kb per
    domain; a 4 kb domain takes about +650 MB (see issue #9).

    Args:
        structure: Nested dot-bracket string.
        engine: Layout of each helix subtree. `auto` (default) uses naview and falls back,
            per subtree, to the radial layout and then to RNApuzzler while the subtree has
            two nucleotides closer than `min_dist`, crossing segments, or nucleotides under
            an adjacent backbone segment. A fixed engine is used as is. Either way, a hairpin
            loop with fewer than 3 unpaired nucleotides is laid out as if it had 3 and drawn
            open.
        spacing: Length of one backbone step, in plot units.
        gap: Extra space after each helix subtree, in backbone steps.
        min_dist: Collision threshold of the `auto` fallback, in backbone steps.

    Returns:
        Float array of shape (len(structure), 2).

    Raises:
        ValueError: if the structure is not valid dot-bracket, or if no layout engine can lay
            out one of its subtrees (see `engine_coordinates`).
    """
    table = pair_table(structure)
    n = len(structure)
    xy = np.zeros((n, 2))
    x, i = 0.0, 0
    while i < n:
        j = table[i]
        if j < 0:  # unpaired exterior nucleotide: on the backbone
            xy[i] = (x, 0.0)
            x += spacing
            i += 1
            continue

        sides = (i > 0, j < n - 1)  # exterior backbone segments next to the subtree
        p = _subtree_coordinates(structure[i : j + 1], engine, min_dist, sides) * spacing
        p[:, 0] += x - min(p[:, 0].min(), 0.0)  # 5' base at the cursor, subtree right of it
        xy[i : j + 1] = p
        x = p[:, 0].max() + gap * spacing  # advance past its full width
        i = j + 1
    return xy


def segment_crossings(xy: np.ndarray, structure: str) -> int:
    """Count crossings between drawn segments (backbone steps and base-pair lines).

    Segments that share a nucleotide are not counted. Useful to check a layout.

    Note: compares all segment pairs at once, so memory grows with the square of the
    number of segments: about +650 MB for 4 kb (see issue #9).

    Args:
        xy: Coordinates from `flat_coordinates`.
        structure: The dot-bracket string the coordinates were computed for.

    Returns:
        Number of crossing segment pairs.
    """
    segs = np.array([(k, k + 1) for k in range(len(xy) - 1)] + pair_list(structure))
    if len(segs) < 2:
        return 0
    a, b = xy[segs[:, 0]], xy[segs[:, 1]]

    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        cross_z = (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
            r[..., 0] - p[..., 0]
        )
        return np.asarray(np.sign(cross_z))

    p, q = a[:, None], b[:, None]
    r, s = a[None], b[None]
    cross = (orient(p, q, r) * orient(p, q, s) < 0) & (orient(r, s, p) * orient(r, s, q) < 0)
    shared = (segs[:, None, :, None] == segs[None, :, None, :]).any(axis=(2, 3))
    return int(np.triu(cross & ~shared, 1).sum())
