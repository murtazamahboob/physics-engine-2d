"""2D Physics Engine from Scratch — rigid-body simulation in pure NumPy.

Circles and axis-aligned boxes under gravity, semi-implicit Euler at
a fixed timestep, impulse-based collision response with restitution
and Coulomb friction, and a spatial-hash broad phase. Fully offline
and deterministic: fixed steps, seeded scenes, no wall clock.
"""

from .bodies import Body, box, circle
from .broadphase import brute_force_pairs, spatial_hash_pairs
from .scenes import SCENES
from .world import World

__all__ = [
    "Body",
    "World",
    "SCENES",
    "box",
    "brute_force_pairs",
    "circle",
    "spatial_hash_pairs",
]

__version__ = "1.0.0"
