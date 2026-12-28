"""The simulation world: fixed-timestep integration + impulse solver.

Integration is semi-implicit (symplectic) Euler at a fixed timestep:
velocity first, then position. Time is counted in logical steps —
nothing here reads a wall clock, so a scene replays identically on
every run.

Collision response is impulse-based:

- normal impulse with restitution ``e = min(e1, e2)`` applied equally
  and oppositely, so total momentum is conserved by construction;
- Coulomb friction: a tangential impulse clamped to ``mu * jn``;
- positional correction splits penetration beyond a small slop by
  inverse mass (it moves positions only, never velocities, so it
  cannot add momentum);
- sleeping: a body that stays slow while in contact falls asleep —
  velocity zeroed, treated as static — until a hard enough impact
  wakes it. This is what lets stacks and piles truly come to rest.

The floor is the plane ``y = 0``; optional walls at ``x = x_min`` /
``x = x_max`` and a ceiling at ``y = y_max`` behave the same way.
Bodies are clamped out of penetration every step, so nothing tunnels
through the floor at the bundled timestep.
"""

from __future__ import annotations

import numpy as np

from .bodies import BOX, CIRCLE, Body
from .broadphase import spatial_hash_pairs

# Below this approach speed (m/s) a contact is treated as resting:
# restitution is suppressed so bodies can come to rest instead of
# jittering forever.
REST_SPEED = 0.5

# Sleeping: a body slower than SLEEP_SPEED while in contact for
# SLEEP_STEPS consecutive steps falls asleep (velocity zeroed, acts
# static). A collision approaching faster than WAKE_SPEED wakes it.
SLEEP_SPEED = 0.08
SLEEP_STEPS = 12
WAKE_SPEED = 0.4

# Positional correction ignores penetration shallower than SLOP and
# removes only CORRECTION_FACTOR of the rest per iteration — the
# standard trick that keeps stacks stable without injecting energy
# by teleporting bodies apart in one jump.
SLOP = 0.002
CORRECTION_FACTOR = 0.8


class World:
    def __init__(
        self,
        bodies: list[Body],
        gravity=(0.0, -9.81),
        dt: float = 1.0 / 240.0,
        floor_y: float = 0.0,
        x_min: float | None = None,
        x_max: float | None = None,
        y_max: float | None = None,
        floor_restitution: float = 1.0,
        floor_friction: float = 1.0,
        solver_iterations: int = 4,
    ) -> None:
        if dt <= 0:
            raise ValueError("dt must be > 0")
        self.bodies = list(bodies)
        self.gravity = np.array(gravity, dtype=float)
        self.dt = float(dt)
        self.floor_y = float(floor_y)
        self.x_min = x_min
        self.x_max = x_max
        self.y_max = y_max
        self.floor_restitution = float(floor_restitution)
        self.floor_friction = float(floor_friction)
        self.solver_iterations = int(solver_iterations)
        self.step_count = 0
        self.collision_count = 0

    # -- queries ------------------------------------------------------
    def dynamic_bodies(self) -> list[Body]:
        return [b for b in self.bodies if not b.is_static]

    def total_momentum(self) -> np.ndarray:
        p = np.zeros(2)
        for b in self.dynamic_bodies():
            p += b.mass * b.vel
        return p

    def kinetic_energy(self) -> float:
        return float(sum(0.5 * b.mass * float(b.vel @ b.vel) for b in self.dynamic_bodies()))

    def potential_energy(self) -> float:
        g = float(-self.gravity[1])  # positive when gravity points down
        return float(sum(b.mass * g * (b.pos[1] - self.floor_y) for b in self.dynamic_bodies()))

    def mechanical_energy(self) -> float:
        return self.kinetic_energy() + self.potential_energy()

    def max_penetration(self) -> float:
        """Largest current overlap depth (0 when nothing overlaps)."""
        worst = 0.0
        for i, j in spatial_hash_pairs(self.bodies):
            hit = _narrowphase(self.bodies[i], self.bodies[j])
            if hit is not None:
                worst = max(worst, hit[1])
        for b in self.dynamic_bodies():
            worst = max(worst, self.floor_y + b.half_height() - b.pos[1])
        return worst

    # -- stepping -----------------------------------------------------
    def step(self) -> None:
        dt = self.dt
        contacts: set[int] = set()
        for b in self.bodies:
            if b.is_static or b.asleep:
                continue
            b.vel = b.vel + self.gravity * dt
            b.pos = b.pos + b.vel * dt
        for _ in range(self.solver_iterations):
            for i, j in sorted(spatial_hash_pairs(self.bodies)):
                self._resolve_pair(i, j, contacts)
            for idx, b in enumerate(self.bodies):
                if not b.is_static and not b.asleep:
                    self._resolve_bounds(b, idx, contacts)
        self._update_sleep(contacts)
        self.step_count += 1

    def _update_sleep(self, contacts: set[int]) -> None:
        for idx, b in enumerate(self.bodies):
            if b.is_static or b.asleep:
                continue
            speed = float(np.linalg.norm(b.vel))
            if idx in contacts and speed < SLEEP_SPEED:
                b.sleep_timer += 1
                if b.sleep_timer >= SLEEP_STEPS:
                    b.asleep = True
                    b.vel = np.zeros(2)
            else:
                b.sleep_timer = 0

    @staticmethod
    def _effective_inv_mass(b: Body) -> float:
        return 0.0 if b.asleep else b.inv_mass

    def run(self, seconds: float, record_every: int | None = None) -> list[np.ndarray]:
        """Advance ``seconds`` of simulated time.

        Returns position snapshots (one row per body, xy) taken every
        ``record_every`` steps when asked, else an empty list.
        """
        steps = int(round(seconds / self.dt))
        frames: list[np.ndarray] = []
        for s in range(steps):
            self.step()
            if record_every and (s + 1) % record_every == 0:
                frames.append(np.array([b.pos.copy() for b in self.bodies]))
        return frames

    # -- collision resolution -----------------------------------------
    def _resolve_pair(self, i: int, j: int, contacts: set[int]) -> None:
        a, b = self.bodies[i], self.bodies[j]
        hit = _narrowphase(a, b)
        if hit is None:
            return
        normal, depth = hit  # normal points from a to b
        contacts.add(i)
        contacts.add(j)

        # Wake a sleeper if the other body hits it hard enough.
        rv = b.vel - a.vel
        vn = float(rv @ normal)
        if vn < -WAKE_SPEED:
            for body in (a, b):
                if body.asleep:
                    body.asleep = False
                    body.sleep_timer = 0

        inv_a = self._effective_inv_mass(a)
        inv_b = self._effective_inv_mass(b)
        inv_sum = inv_a + inv_b
        if inv_sum == 0:
            return
        self.collision_count += 1

        # Positional correction: split the penetration (beyond slop)
        # by inverse mass. Positions only — cannot add momentum.
        push = max(depth - SLOP, 0.0) * CORRECTION_FACTOR
        if push > 0.0:
            correction = normal * (push / inv_sum)
            a.pos = a.pos - correction * inv_a
            b.pos = b.pos + correction * inv_b

        # Normal impulse (only when approaching).
        rv = b.vel - a.vel
        vn = float(rv @ normal)
        if vn < 0.0:
            e = min(a.restitution, b.restitution)
            if -vn < REST_SPEED:
                e = 0.0
            jn = -(1.0 + e) * vn / inv_sum
            impulse = jn * normal
            a.vel = a.vel - impulse * inv_a
            b.vel = b.vel + impulse * inv_b

            # Coulomb friction along the tangent, clamped to mu * jn.
            rv = b.vel - a.vel
            tangent = rv - float(rv @ normal) * normal
            t_len = float(np.linalg.norm(tangent))
            if t_len > 1e-12:
                tangent = tangent / t_len
                jt = -float(rv @ tangent) / inv_sum
                mu = min(a.friction, b.friction)
                jt = float(np.clip(jt, -mu * jn, mu * jn))
                f_impulse = jt * tangent
                a.vel = a.vel - f_impulse * inv_a
                b.vel = b.vel + f_impulse * inv_b

    def _resolve_bounds(self, b: Body, idx: int, contacts: set[int]) -> None:
        # Floor.
        lowest = b.pos[1] - b.half_height()
        if lowest < self.floor_y:
            b.pos[1] += self.floor_y - lowest
            contacts.add(idx)
            self._bounce(b, axis=1, sign=+1.0)
        # Ceiling.
        if self.y_max is not None:
            highest = b.pos[1] + b.half_height()
            if highest > self.y_max:
                b.pos[1] -= highest - self.y_max
                contacts.add(idx)
                self._bounce(b, axis=1, sign=-1.0)
        # Walls.
        if self.x_min is not None:
            leftmost = b.pos[0] - b.half_width()
            if leftmost < self.x_min:
                b.pos[0] += self.x_min - leftmost
                contacts.add(idx)
                self._bounce(b, axis=0, sign=+1.0)
        if self.x_max is not None:
            rightmost = b.pos[0] + b.half_width()
            if rightmost > self.x_max:
                b.pos[0] -= rightmost - self.x_max
                contacts.add(idx)
                self._bounce(b, axis=0, sign=-1.0)

    def _bounce(self, b: Body, axis: int, sign: float) -> None:
        """Reflect the velocity component pointing into a bound."""
        vn = b.vel[axis] * sign  # < 0 means moving into the bound
        if vn < 0.0:
            e = min(b.restitution, self.floor_restitution)
            if -vn < REST_SPEED:
                e = 0.0
            b.vel[axis] = -e * b.vel[axis]
            # Friction: oppose tangential slide, Coulomb-clamped.
            other = 1 - axis
            mu = min(b.friction, self.floor_friction)
            dv = mu * abs(vn) * (1.0 + e)
            slide = b.vel[other]
            if abs(slide) <= dv:
                b.vel[other] = 0.0
            else:
                b.vel[other] = slide - np.sign(slide) * dv


def _narrowphase(a: Body, b: Body) -> tuple[np.ndarray, float] | None:
    """Return (unit normal from a to b, penetration depth) or None."""
    if a.shape == CIRCLE and b.shape == CIRCLE:
        delta = b.pos - a.pos
        dist = float(np.linalg.norm(delta))
        depth = a.radius + b.radius - dist
        if depth <= 0:
            return None
        normal = delta / dist if dist > 1e-12 else np.array([1.0, 0.0])
        return normal, depth
    if a.shape == BOX and b.shape == BOX:
        delta = b.pos - a.pos
        overlap = (a.half_extents + b.half_extents) - np.abs(delta)
        if overlap[0] <= 0 or overlap[1] <= 0:
            return None
        axis = int(np.argmin(overlap))
        normal = np.zeros(2)
        normal[axis] = 1.0 if delta[axis] >= 0 else -1.0
        return normal, float(overlap[axis])
    # Mixed: _circle_box returns a normal pointing from box to circle.
    # The _narrowphase contract is "normal points from a to b".
    if a.shape == CIRCLE:
        hit = _circle_box(a, b)  # normal: box(b) -> circle(a) == b -> a
        if hit is None:
            return None
        normal, depth = hit
        return -normal, depth
    hit = _circle_box(b, a)  # normal: box(a) -> circle(b) == a -> b
    return hit


def _circle_box(circ: Body, box_body: Body) -> tuple[np.ndarray, float] | None:
    """Normal points from the box toward the circle."""
    lo = box_body.pos - box_body.half_extents
    hi = box_body.pos + box_body.half_extents
    closest = np.clip(circ.pos, lo, hi)
    delta = circ.pos - closest
    dist = float(np.linalg.norm(delta))
    if dist > 1e-12:
        depth = circ.radius - dist
        if depth <= 0:
            return None
        return delta / dist, depth
    # Circle centre inside the box: exit along the shallowest axis.
    to_lo = circ.pos - lo
    to_hi = hi - circ.pos
    gaps = np.concatenate([to_lo, to_hi])
    k = int(np.argmin(gaps))
    normal = np.zeros(2)
    if k == 0:
        normal[0] = -1.0
    elif k == 1:
        normal[1] = -1.0
    elif k == 2:
        normal[0] = 1.0
    else:
        normal[1] = 1.0
    return normal, float(gaps[k] + circ.radius)
