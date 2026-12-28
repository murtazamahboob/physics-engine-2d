"""Physics invariants: momentum, energy, bounce heights, rest, tunneling."""

import numpy as np
import pytest

from physeng2d import SCENES, World, box, circle
from physeng2d.metrics import (
    energy_trace,
    max_energy_increase,
    max_speed,
    momentum_error,
    trajectory_fingerprint,
)
from physeng2d.scenes import apex_heights


def test_elastic_duo_conserves_momentum_and_energy():
    w = SCENES["elastic-duo"]()
    p0 = w.total_momentum().copy()
    ke0 = w.kinetic_energy()
    w.run(2.0)
    assert momentum_error(w, p0) < 1e-9
    assert w.kinetic_energy() == pytest.approx(ke0, rel=1e-9)


def test_elastic_duo_equal_masses_swap_velocities():
    w = SCENES["elastic-duo"]()
    w.run(2.0)
    assert w.bodies[0].vel[0] == pytest.approx(-2.0, abs=1e-9)
    assert w.bodies[1].vel[0] == pytest.approx(2.0, abs=1e-9)
    assert abs(w.bodies[0].vel[1]) < 1e-12
    assert abs(w.bodies[1].vel[1]) < 1e-12


def test_unequal_elastic_matches_textbook_formula():
    # 1 kg at 3 m/s into a resting 4 kg body, e = 1:
    # v1' = (m1-m2)/(m1+m2) * v1 = -9/5, v2' = 2*m1/(m1+m2) * v1 = 6/5.
    w = SCENES["unequal-elastic"]()
    p0 = w.total_momentum().copy()
    w.run(2.0)
    assert momentum_error(w, p0) < 1e-9
    assert w.bodies[0].vel[0] == pytest.approx(-9.0 / 5.0, abs=1e-6)
    assert w.bodies[1].vel[0] == pytest.approx(6.0 / 5.0, abs=1e-6)


def test_inelastic_shower_energy_never_increases():
    w = SCENES["body-shower"]()
    trace = energy_trace(w, 6.0)
    assert trace[-1] < trace[0]  # energy is dissipated overall
    # Sampled every 0.25 s the energy is strictly non-increasing.
    sampled = trace[::60]
    assert all(b <= a for a, b in zip(sampled, sampled[1:]))
    # A single step can gain a trace of energy when positional
    # correction lifts a penetrating body (measured: 0.016 J out of
    # ~1255 J, i.e. ~1e-5 relative). Bound it honestly.
    assert max_energy_increase(trace) < 0.05
    assert max_energy_increase(trace) < 1e-4 * trace[0]


def test_bounce_apex_heights_follow_restitution_squared():
    e = 0.8
    w = SCENES["bounce-drop"]()
    heights = apex_heights(w, 0, 6.0)
    assert len(heights) >= 3
    # First apex after dropping from 5 m should be ~e^2 * 5 = 3.2 m.
    assert heights[0] == pytest.approx(e * e * 5.0, rel=0.05)
    for a, b in zip(heights, heights[1:]):
        if a > 0.2:
            assert b / a == pytest.approx(e * e, rel=0.05)


def test_perfectly_inelastic_drop_does_not_bounce():
    ball = circle("dead", (0.0, 3.5), radius=0.5, restitution=0.0, friction=0.0)
    w = World([ball])
    w.run(3.0)
    assert abs(ball.vel[1]) < 1e-9
    assert ball.pos[1] == pytest.approx(0.5, abs=1e-9)


def test_box_stack_settles_at_rest():
    w = SCENES["box-stack"]()
    w.run(4.0)
    assert max_speed(w) < 1e-3
    assert all(b.asleep for b in w.bodies)
    # Residual overlap is bounded by the solver slop (0.002 m).
    assert w.max_penetration() < 0.003
    # Stack order preserved: base below middle below top.
    ys = [b.pos[1] for b in w.bodies]
    assert ys[0] < ys[1] < ys[2]


def test_fast_body_never_tunnels_through_floor():
    w = SCENES["cannon-ball"]()
    ball = w.bodies[0]
    for _ in range(int(round(3.0 / w.dt))):
        w.step()
        assert ball.pos[1] - ball.half_height() >= w.floor_y - 1e-9
        assert ball.pos[0] - ball.half_width() >= w.x_min - 1e-9
        assert ball.pos[0] + ball.half_width() <= w.x_max + 1e-9


def test_shower_bodies_stay_in_bin_and_rest():
    w = SCENES["body-shower"]()
    w.run(8.0)
    for b in w.bodies:
        assert b.pos[0] - b.half_width() >= w.x_min - 1e-9
        assert b.pos[0] + b.half_width() <= w.x_max + 1e-9
        assert b.pos[1] - b.half_height() >= w.floor_y - 1e-9
    assert max_speed(w) < 0.05


def test_circle_lands_on_static_box_and_rests():
    platform = box("platform", (0.0, 1.0), (2.0, 0.25), static=True,
                   restitution=0.2, friction=0.5)
    ball = circle("ball", (0.3, 3.0), radius=0.4, restitution=0.2, friction=0.5)
    w = World([platform, ball])
    w.run(4.0)
    # Rests on the platform top (1.25) plus its radius, within slop.
    assert ball.pos[1] == pytest.approx(1.25 + 0.4, abs=0.003)
    assert float(np.linalg.norm(ball.vel)) < 1e-3


def test_trajectories_are_deterministic():
    w1 = SCENES["body-shower"]()
    w2 = SCENES["body-shower"]()
    assert trajectory_fingerprint(w1, 3.0) == trajectory_fingerprint(w2, 3.0)


def test_free_fall_matches_gravity():
    ball = circle("fall", (0.0, 10.0), radius=0.5, friction=0.0)
    w = World([ball])
    w.run(1.0)
    # Semi-implicit Euler: v = g * t exactly (velocity updated first).
    assert ball.vel[1] == pytest.approx(-9.81, abs=1e-9)
    # Distance fallen is within one step of the analytic 4.905 m.
    fallen = 10.0 - ball.pos[1]
    assert fallen == pytest.approx(4.905, abs=9.81 * w.dt)
