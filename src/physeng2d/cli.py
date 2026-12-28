"""Command-line interface: ``phys2d demo|scene|benchmark``.

Everything is deterministic: fixed timesteps, seeded scenes, no wall
clock anywhere in the output.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .broadphase import brute_force_pairs, pair_counts, spatial_hash_pairs
from .metrics import energy_trace, max_energy_increase, max_speed, momentum_error
from .render import replay_ascii, svg_snapshot
from .scenes import SCENES, apex_heights, crowded_field


def _fmt_vec(v) -> str:
    return f"({v[0]:+.3f}, {v[1]:+.3f})"


def cmd_demo(_args) -> int:
    print("2D Physics Engine from Scratch — invariant demo")
    print("=" * 56)

    # Elastic duo: momentum + KE conserved, velocities swap.
    w = SCENES["elastic-duo"]()
    p0 = w.total_momentum().copy()
    ke0 = w.kinetic_energy()
    w.run(2.0)
    print("\nelastic-duo (zero gravity, e=1, equal masses):")
    print(f"  momentum error      : {momentum_error(w, p0):.2e}")
    print(f"  kinetic energy      : {ke0:.3f} -> {w.kinetic_energy():.3f}")
    print(f"  final velocities    : {_fmt_vec(w.bodies[0].vel)} / {_fmt_vec(w.bodies[1].vel)}")

    # Unequal elastic: momentum conserved, light ball rebounds.
    w = SCENES["unequal-elastic"]()
    p0 = w.total_momentum().copy()
    ke0 = w.kinetic_energy()
    w.run(2.0)
    print("\nunequal-elastic (1 kg into 4 kg, e=1):")
    print(f"  momentum error      : {momentum_error(w, p0):.2e}")
    print(f"  kinetic energy      : {ke0:.3f} -> {w.kinetic_energy():.3f}")

    # Bounce drop: apex heights follow e^2.
    w = SCENES["bounce-drop"]()
    heights = apex_heights(w, 0, 6.0)
    ratios = [f"{b / a:.3f}" for a, b in zip(heights, heights[1:]) if a > 0.05]
    print("\nbounce-drop (e=0.8, dropped from 5 m):")
    print(f"  apex heights (m)    : {[round(h, 3) for h in heights[:5]]}")
    print(f"  successive ratios   : {ratios[:4]}  (e^2 = 0.640)")

    # Box stack: settles at rest.
    w = SCENES["box-stack"]()
    w.run(4.0)
    print("\nbox-stack (3 boxes, 4 s):")
    print(f"  max speed at end    : {max_speed(w):.2e} m/s")
    print(f"  max penetration     : {w.max_penetration():.2e} m")

    # Body shower: energy never increases, nothing escapes the bin.
    w = SCENES["body-shower"]()
    trace = energy_trace(w, 6.0)
    inside = all(
        w.x_min - 1e-9 <= b.pos[0] - b.half_width() and b.pos[0] + b.half_width() <= w.x_max + 1e-9
        for b in w.bodies
    )
    print("\nbody-shower (24 bodies, inelastic, 6 s):")
    print(f"  energy              : {trace[0]:.2f} -> {trace[-1]:.2f}")
    print(f"  max step increase   : {max_energy_increase(trace):.2e}")
    print(f"  all bodies in bin   : {inside}")
    print(f"  collisions resolved : {w.collision_count}")

    # Cannon ball: no tunneling.
    w = SCENES["cannon-ball"]()
    min_gap = float("inf")
    for _ in range(int(round(3.0 / w.dt))):
        w.step()
        b = w.bodies[0]
        min_gap = min(min_gap, float(b.pos[1] - b.half_height() - w.floor_y))
    print("\ncannon-ball (18 m/s shell, 3 s):")
    print(f"  min floor gap       : {min_gap:.2e} m  (>= 0 means no tunneling)")
    return 0


def cmd_scene(args) -> int:
    if args.name not in SCENES:
        print(f"unknown scene {args.name!r}; choose from {sorted(SCENES)}", file=sys.stderr)
        return 2
    w = SCENES[args.name]()
    print(replay_ascii(w, args.seconds, frames=args.frames))
    if args.svg:
        with open(args.svg, "w", encoding="utf-8") as fh:
            fh.write(svg_snapshot(w))
        print(f"\nSVG snapshot written to {args.svg}")
    return 0


def cmd_benchmark(_args) -> int:
    bodies = crowded_field()
    counts = pair_counts(bodies)
    hash_pairs = spatial_hash_pairs(bodies)
    brute_pairs = brute_force_pairs(bodies)
    print("Broad-phase benchmark (200 scattered circles, seeded):")
    print(f"  naive pair tests    : {counts['naive_pair_tests']}")
    print(f"  overlapping pairs   : {counts['overlapping_pairs']}")
    print(f"  hash == brute force : {hash_pairs == brute_pairs}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phys2d", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="run the invariant demo over all scenes")
    p_scene = sub.add_parser("scene", help="ASCII replay of one scene")
    p_scene.add_argument("name", choices=sorted(SCENES))
    p_scene.add_argument("--seconds", type=float, default=3.0)
    p_scene.add_argument("--frames", type=int, default=6)
    p_scene.add_argument("--svg", metavar="PATH", help="also write an SVG snapshot")
    sub.add_parser("benchmark", help="spatial-hash vs brute-force pair counts")
    args = parser.parse_args(argv)
    if args.command == "demo":
        return cmd_demo(args)
    if args.command == "scene":
        return cmd_scene(args)
    return cmd_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
