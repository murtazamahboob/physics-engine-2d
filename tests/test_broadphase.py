"""Broad phase: spatial hash must find exactly the brute-force pairs."""

import numpy as np
import pytest

from physeng2d import box, circle
from physeng2d.broadphase import (
    aabbs_overlap,
    brute_force_pairs,
    pair_counts,
    spatial_hash_pairs,
)
from physeng2d.scenes import crowded_field


def test_hash_equals_brute_force_on_crowded_field():
    bodies = crowded_field()
    assert spatial_hash_pairs(bodies) == brute_force_pairs(bodies)


@pytest.mark.parametrize("seed", [1, 2, 3, 42])
@pytest.mark.parametrize("cell_size", [0.5, 1.0, 2.5, 10.0])
def test_hash_equals_brute_force_many_seeds_and_cells(seed, cell_size):
    rng = np.random.default_rng(seed)
    bodies = []
    for i in range(60):
        x, y = float(rng.uniform(-5, 5)), float(rng.uniform(0, 8))
        if i % 4 == 0:
            bodies.append(box(f"b{i}", (x, y), (0.4, 0.3)))
        else:
            bodies.append(circle(f"c{i}", (x, y), radius=float(rng.uniform(0.2, 0.7))))
    assert spatial_hash_pairs(bodies, cell_size=cell_size) == brute_force_pairs(bodies)


def test_overlapping_pair_is_found():
    a = circle("a", (0.0, 1.0), radius=0.5)
    b = circle("b", (0.6, 1.0), radius=0.5)
    c = circle("c", (5.0, 1.0), radius=0.5)
    assert brute_force_pairs([a, b, c]) == {(0, 1)}
    assert spatial_hash_pairs([a, b, c]) == {(0, 1)}


def test_empty_and_single_body():
    assert spatial_hash_pairs([]) == set()
    assert brute_force_pairs([]) == set()
    one = [circle("x", (0.0, 1.0), radius=0.5)]
    assert spatial_hash_pairs(one) == set()


def test_aabb_overlap_edges_touching_counts():
    a = (np.array([0.0, 0.0]), np.array([1.0, 1.0]))
    b = (np.array([1.0, 0.0]), np.array([2.0, 1.0]))
    c = (np.array([1.1, 0.0]), np.array([2.0, 1.0]))
    assert aabbs_overlap(a, b)
    assert not aabbs_overlap(a, c)


def test_pair_counts_reports_naive_tests():
    bodies = crowded_field(count=10)
    counts = pair_counts(bodies)
    assert counts["bodies"] == 10
    assert counts["naive_pair_tests"] == 45
    assert counts["overlapping_pairs"] == len(brute_force_pairs(bodies))


def test_bad_cell_size_rejected():
    with pytest.raises(ValueError):
        spatial_hash_pairs([circle("x", (0, 1), radius=0.5)], cell_size=0.0)
