"""Rigid bodies: circles and axis-aligned boxes.

A body is a point mass with a shape. There is no rotation in this
teaching engine — boxes stay axis-aligned, which keeps the collision
maths exact and easy to verify. Positions and velocities are 2-D
NumPy arrays in metres and metres/second; ``y`` points up.
"""

from __future__ import annotations

import numpy as np

CIRCLE = "circle"
BOX = "box"


class Body:
    """One rigid body (dynamic, or static when ``inv_mass == 0``)."""

    __slots__ = (
        "name",
        "shape",
        "pos",
        "vel",
        "radius",
        "half_extents",
        "mass",
        "inv_mass",
        "restitution",
        "friction",
        "asleep",
        "sleep_timer",
    )

    def __init__(
        self,
        name: str,
        shape: str,
        pos,
        vel=(0.0, 0.0),
        radius: float = 0.0,
        half_extents=(0.0, 0.0),
        mass: float = 1.0,
        restitution: float = 0.5,
        friction: float = 0.3,
        static: bool = False,
    ) -> None:
        if shape not in (CIRCLE, BOX):
            raise ValueError(f"unknown shape {shape!r}")
        if shape == CIRCLE and radius <= 0:
            raise ValueError("a circle needs radius > 0")
        if shape == BOX and (half_extents[0] <= 0 or half_extents[1] <= 0):
            raise ValueError("a box needs half_extents > 0")
        if not static and mass <= 0:
            raise ValueError("a dynamic body needs mass > 0")
        if not 0.0 <= restitution <= 1.0:
            raise ValueError("restitution must be in [0, 1]")
        if friction < 0:
            raise ValueError("friction must be >= 0")
        self.name = name
        self.shape = shape
        self.pos = np.array(pos, dtype=float)
        self.vel = np.array(vel, dtype=float)
        self.radius = float(radius)
        self.half_extents = np.array(half_extents, dtype=float)
        self.mass = float(mass)
        self.inv_mass = 0.0 if static else 1.0 / float(mass)
        self.restitution = float(restitution)
        self.friction = float(friction)
        # Sleeping state, managed by World: a body that stays slow
        # while in contact falls asleep (velocity zeroed, treated as
        # static) until something hits it hard enough to wake it.
        self.asleep = False
        self.sleep_timer = 0

    @property
    def is_static(self) -> bool:
        return self.inv_mass == 0.0

    def aabb(self) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned bounding box as (min_corner, max_corner)."""
        if self.shape == CIRCLE:
            ext = np.array([self.radius, self.radius])
        else:
            ext = self.half_extents
        return self.pos - ext, self.pos + ext

    def half_height(self) -> float:
        """Vertical distance from centre to lowest point."""
        return self.radius if self.shape == CIRCLE else float(self.half_extents[1])

    def half_width(self) -> float:
        """Horizontal distance from centre to side point."""
        return self.radius if self.shape == CIRCLE else float(self.half_extents[0])

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Body({self.name!r}, {self.shape}, pos={self.pos.tolist()}, "
            f"vel={self.vel.tolist()}, m={self.mass})"
        )


def circle(name: str, pos, radius: float, **kw) -> Body:
    return Body(name, CIRCLE, pos, radius=radius, **kw)


def box(name: str, pos, half_extents, **kw) -> Body:
    return Body(name, BOX, pos, half_extents=half_extents, **kw)
