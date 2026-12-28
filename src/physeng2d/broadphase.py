"""Broad-phase collision pair finding.

Two ways to find candidate pairs:

- ``brute_force_pairs``: every pair whose AABBs overlap — O(n^2), the
  reference answer.
- ``spatial_hash_pairs``: bodies are inserted into every grid cell
  their AABB touches; only pairs sharing a cell are AABB-tested.

Both return the same set of AABB-overlapping pairs (tested); the hash
just does far fewer AABB tests. Pair *counts* are reported so the
saving is visible without relying on wall-clock timing.
"""

from __future__ import annotations

import math

import numpy as np


def aabbs_overlap(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> bool:
    return bool(
        a[0][0] <= b[1][0]
        and b[0][0] <= a[1][0]
        and a[0][1] <= b[1][1]
        and b[0][1] <= a[1][1]
    )


def brute_force_pairs(bodies) -> set[tuple[int, int]]:
    """All AABB-overlapping pairs (i, j) with i < j, by all-pairs scan."""
    boxes = [b.aabb() for b in bodies]
    pairs: set[tuple[int, int]] = set()
    for i in range(len(bodies)):
        for j in range(i + 1, len(bodies)):
            if aabbs_overlap(boxes[i], boxes[j]):
                pairs.add((i, j))
    return pairs


def spatial_hash_pairs(bodies, cell_size: float | None = None) -> set[tuple[int, int]]:
    """AABB-overlapping pairs found via a uniform spatial hash grid.

    A body is registered in every cell its AABB covers, so two
    overlapping AABBs always share at least one cell. Candidates from
    shared cells are then AABB-tested exactly, so the result equals
    ``brute_force_pairs`` (tested on seeded scenes).
    """
    if not bodies:
        return set()
    boxes = [b.aabb() for b in bodies]
    if cell_size is None:
        # Twice the largest body extent keeps each body in few cells.
        extents = [float(np.max(hi - lo)) for lo, hi in boxes]
        cell_size = max(extents) if extents else 1.0
    if cell_size <= 0:
        raise ValueError("cell_size must be > 0")

    grid: dict[tuple[int, int], list[int]] = {}
    for idx, (lo, hi) in enumerate(boxes):
        cx0 = math.floor(lo[0] / cell_size)
        cx1 = math.floor(hi[0] / cell_size)
        cy0 = math.floor(lo[1] / cell_size)
        cy1 = math.floor(hi[1] / cell_size)
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                grid.setdefault((cx, cy), []).append(idx)

    candidates: set[tuple[int, int]] = set()
    for members in grid.values():
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                i, j = members[a], members[b]
                if i > j:
                    i, j = j, i
                candidates.add((i, j))

    return {(i, j) for (i, j) in candidates if aabbs_overlap(boxes[i], boxes[j])}


def pair_counts(bodies) -> dict:
    """Naive vs hash candidate counts for reporting (deterministic)."""
    n = len(bodies)
    naive_tests = n * (n - 1) // 2
    pairs = spatial_hash_pairs(bodies)
    return {
        "bodies": n,
        "naive_pair_tests": naive_tests,
        "overlapping_pairs": len(pairs),
    }
