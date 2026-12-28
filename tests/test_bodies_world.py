"""Body validation, world queries, rendering and the CLI."""

import numpy as np
import pytest

from physeng2d import SCENES, Body, World, box, circle
from physeng2d.cli import main
from physeng2d.render import ascii_frame, replay_ascii, svg_snapshot


def test_body_validation():
    with pytest.raises(ValueError):
        Body("x", "triangle", (0, 0))
    with pytest.raises(ValueError):
        circle("x", (0, 0), radius=0.0)
    with pytest.raises(ValueError):
        box("x", (0, 0), (0.0, 1.0))
    with pytest.raises(ValueError):
        circle("x", (0, 0), radius=1.0, mass=0.0)
    with pytest.raises(ValueError):
        circle("x", (0, 0), radius=1.0, restitution=1.5)
    with pytest.raises(ValueError):
        circle("x", (0, 0), radius=1.0, friction=-0.1)


def test_static_body_has_zero_inv_mass_and_never_moves():
    platform = box("p", (0.0, 1.0), (2.0, 0.25), static=True)
    assert platform.inv_mass == 0.0
    ball = circle("b", (0.0, 3.0), radius=0.4)
    w = World([platform, ball])
    w.run(2.0)
    assert np.allclose(platform.pos, [0.0, 1.0])
    assert np.allclose(platform.vel, [0.0, 0.0])


def test_aabb_and_half_extents():
    c = circle("c", (1.0, 2.0), radius=0.5)
    lo, hi = c.aabb()
    assert np.allclose(lo, [0.5, 1.5]) and np.allclose(hi, [1.5, 2.5])
    b = box("b", (1.0, 2.0), (0.3, 0.7))
    assert b.half_width() == pytest.approx(0.3)
    assert b.half_height() == pytest.approx(0.7)


def test_world_rejects_bad_dt():
    with pytest.raises(ValueError):
        World([], dt=0.0)


def test_momentum_and_energy_queries():
    a = circle("a", (0.0, 5.0), radius=0.5, vel=(1.0, 2.0), mass=2.0)
    w = World([a], gravity=(0.0, 0.0))
    assert np.allclose(w.total_momentum(), [2.0, 4.0])
    assert w.kinetic_energy() == pytest.approx(0.5 * 2.0 * 5.0)
    assert w.potential_energy() == pytest.approx(0.0)


def test_svg_snapshot_is_well_formed():
    w = SCENES["box-stack"]()
    w.run(0.5)
    svg = svg_snapshot(w)
    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert svg.count("<rect") == 4  # background + 3 boxes


def test_ascii_frame_and_replay():
    w = SCENES["bounce-drop"]()
    frame = ascii_frame(w)
    assert "o" in frame
    replay = replay_ascii(SCENES["bounce-drop"](), 1.0, frames=3)
    assert replay.count("--- t =") == 3


def test_cli_demo_and_benchmark_exit_zero(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "elastic-duo" in out
    assert "body-shower" in out
    assert main(["benchmark"]) == 0
    out = capsys.readouterr().out
    assert "hash == brute force : True" in out


def test_cli_scene_writes_svg(tmp_path, capsys):
    target = tmp_path / "frame.svg"
    assert main(["scene", "box-stack", "--seconds", "1", "--frames", "2",
                 "--svg", str(target)]) == 0
    assert target.read_text(encoding="utf-8").startswith("<svg")
    capsys.readouterr()


def test_cli_rejects_unknown_scene():
    with pytest.raises(SystemExit):
        main(["scene", "no-such-scene"])


def test_all_scenes_build_and_step():
    for name, builder in SCENES.items():
        w = builder()
        w.run(0.25)
        assert w.step_count == int(round(0.25 / w.dt)), name
        assert all(np.all(np.isfinite(b.pos)) for b in w.bodies), name
