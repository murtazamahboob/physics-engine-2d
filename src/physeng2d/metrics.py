"""Invariant reporting: momentum, energy, rest state, trajectories."""

from __future__ import annotations

import hashlib

import numpy as np


def energy_trace(world, seconds: float) -> list[float]:
    """Mechanical energy after every step of a run."""
    steps = int(round(seconds / world.dt))
    trace = [world.mechanical_energy()]
    for _ in range(steps):
        world.step()
        trace.append(world.mechanical_energy())
    return trace


def max_energy_increase(trace: list[float]) -> float:
    """Largest single-step energy increase in a trace (should be ~0)."""
    if len(trace) < 2:
        return 0.0
    return float(max(b - a for a, b in zip(trace, trace[1:])))


def max_speed(world) -> float:
    speeds = [float(np.linalg.norm(b.vel)) for b in world.dynamic_bodies()]
    return max(speeds) if speeds else 0.0


def trajectory_fingerprint(world, seconds: float, record_every: int = 24) -> str:
    """SHA-256 over rounded positions — identical runs hash identically."""
    frames = world.run(seconds, record_every=record_every)
    h = hashlib.sha256()
    for frame in frames:
        h.update(np.round(frame, 9).tobytes())
    return h.hexdigest()


def momentum_error(world, reference: np.ndarray) -> float:
    """Norm of (current momentum - reference momentum)."""
    return float(np.linalg.norm(world.total_momentum() - reference))
