"""Bundled fictional scenes — invented bodies only, no real data.

Each scene builder returns a fresh ``World`` so runs never share
state. Randomness, where used, comes from ``numpy`` generators with
fixed seeds, keeping every scene bit-for-bit reproducible.
"""

from __future__ import annotations

import numpy as np

from .bodies import box, circle
from .world import World


def elastic_duo() -> World:
    """Two equal circles collide head-on in zero gravity (e = 1).

    Equal masses in a perfectly elastic head-on collision swap
    velocities; momentum and kinetic energy are conserved exactly.
    """
    a = circle("left", (-2.0, 3.0), radius=0.5, vel=(2.0, 0.0),
               mass=1.0, restitution=1.0, friction=0.0)
    b = circle("right", (2.0, 3.0), radius=0.5, vel=(-2.0, 0.0),
               mass=1.0, restitution=1.0, friction=0.0)
    return World([a, b], gravity=(0.0, 0.0))


def unequal_elastic() -> World:
    """A light circle hits a heavy resting circle (e = 1, no gravity)."""
    light = circle("light", (-3.0, 3.0), radius=0.4, vel=(3.0, 0.0),
                   mass=1.0, restitution=1.0, friction=0.0)
    heavy = circle("heavy", (0.0, 3.0), radius=0.8, vel=(0.0, 0.0),
                   mass=4.0, restitution=1.0, friction=0.0)
    return World([light, heavy], gravity=(0.0, 0.0))


def bounce_drop(restitution: float = 0.8, height: float = 5.0) -> World:
    """One circle dropped onto the floor; apex heights follow e^2."""
    ball = circle("ball", (0.0, height + 0.5), radius=0.5,
                  mass=1.0, restitution=restitution, friction=0.0)
    return World([ball])


def box_stack() -> World:
    """Three boxes stacked on the floor — they should settle at rest."""
    bodies = [
        box("base", (0.0, 0.5), (0.5, 0.5), mass=2.0, restitution=0.1, friction=0.6),
        box("middle", (0.05, 1.6), (0.45, 0.45), mass=1.5, restitution=0.1, friction=0.6),
        box("top", (-0.05, 2.6), (0.4, 0.4), mass=1.0, restitution=0.1, friction=0.6),
    ]
    return World(bodies)


def body_shower(seed: int = 7, count: int = 24) -> World:
    """Mixed circles and boxes dropped into a walled bin (inelastic)."""
    rng = np.random.default_rng(seed)
    bodies = []
    for i in range(count):
        x = float(rng.uniform(-3.0, 3.0))
        y = float(3.0 + 0.9 * (i // 6) + rng.uniform(0.0, 0.3))
        if i % 3 == 2:
            h = float(rng.uniform(0.25, 0.45))
            bodies.append(box(f"box-{i}", (x, y), (h, h),
                              mass=float(rng.uniform(0.5, 2.0)),
                              restitution=0.4, friction=0.3))
        else:
            bodies.append(circle(f"ball-{i}", (x, y),
                                 radius=float(rng.uniform(0.25, 0.45)),
                                 mass=float(rng.uniform(0.5, 2.0)),
                                 restitution=0.4, friction=0.3))
    return World(bodies, x_min=-3.6, x_max=3.6)


def cannon_ball() -> World:
    """A fast circle fired down at the floor — must never tunnel."""
    ball = circle("shell", (-4.0, 4.0), radius=0.3, vel=(18.0, -12.0),
                  mass=1.0, restitution=0.6, friction=0.2)
    return World([ball], x_min=-6.0, x_max=6.0)


def crowded_field(seed: int = 11, count: int = 200) -> list:
    """Many scattered bodies for broad-phase pair-count reporting."""
    rng = np.random.default_rng(seed)
    bodies = []
    for i in range(count):
        x = float(rng.uniform(-20.0, 20.0))
        y = float(rng.uniform(0.5, 20.0))
        bodies.append(circle(f"c-{i}", (x, y), radius=float(rng.uniform(0.2, 0.6))))
    return bodies


SCENES = {
    "elastic-duo": elastic_duo,
    "unequal-elastic": unequal_elastic,
    "bounce-drop": bounce_drop,
    "box-stack": box_stack,
    "body-shower": body_shower,
    "cannon-ball": cannon_ball,
}


def apex_heights(world: World, body_index: int, seconds: float) -> list[float]:
    """Run the world and record successive bounce apex heights.

    An apex is a local maximum of the body's centre height after it
    has touched the floor at least once. Heights are measured from
    the floor to the body's lowest point, so a resting body reads 0.
    """
    body = world.bodies[body_index]
    steps = int(round(seconds / world.dt))
    heights: list[float] = []
    prev_y = float(body.pos[1])
    prev_vy = float(body.vel[1])
    touched = False
    for _ in range(steps):
        world.step()
        y = float(body.pos[1])
        vy = float(body.vel[1])
        if y - body.half_height() <= world.floor_y + 1e-9:
            touched = True
        if touched and prev_vy > 0.0 and vy <= 0.0:
            heights.append(prev_y - body.half_height() - world.floor_y)
        prev_y, prev_vy = y, vy
    return heights
