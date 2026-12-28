# 2D Physics Engine from Scratch

A rigid-body physics engine built from scratch in pure NumPy:
circles and axis-aligned boxes under gravity, semi-implicit Euler
integration at a fixed timestep, impulse-based collision response
with restitution and Coulomb friction, body sleeping, and a
spatial-hash broad phase — with honest invariant checks on bundled
fictional scenes.

Fully offline and deterministic: fixed logical timesteps (never a
wall clock), seeded scenes, no API key, no real-world data — every
body is invented in `src/physeng2d/scenes.py`.

## How it works

```
bodies ──► gravity + integrate (semi-implicit Euler, dt = 1/240 s)
       ──► broad phase (spatial hash) ──► narrow phase (exact shapes)
       ──► impulse solver x4 iterations ──► bounds (floor/walls)
       ──► sleep update ──► next step
```

- **Bodies** (`bodies.py`): circles and axis-aligned boxes (no
  rotation — boxes stay axis-aligned, keeping the collision maths
  exact). Static bodies have zero inverse mass.
- **Integration** (`world.py`): semi-implicit (symplectic) Euler —
  velocity first, then position — at a fixed `dt`. Time is counted
  in steps, so every scene replays bit-for-bit identically.
- **Collision response**: normal impulse with restitution
  `e = min(e1, e2)`, applied equally and oppositely so total
  momentum is conserved by construction; Coulomb friction clamped
  to `mu * jn`; positional correction splits penetration beyond a
  2 mm slop by inverse mass (positions only — it cannot add
  momentum).
- **Sleeping**: a body slower than 0.08 m/s while in contact for 12
  consecutive steps falls asleep (velocity zeroed, treated as
  static) until an impact faster than 0.4 m/s wakes it. This is
  what lets stacks and piles truly come to rest instead of
  jittering on gravity forever.
- **Broad phase** (`broadphase.py`): bodies are registered in every
  grid cell their AABB touches; only cell-sharing pairs are tested.
  The result is exactly the brute-force pair set (tested), found
  with far fewer tests.
- **Bounds**: floor at `y = 0`, optional walls/ceiling. Bodies are
  clamped out of penetration every step, so nothing tunnels through
  the floor at the bundled timestep (tested with an 18 m/s shell).

## Invariants (measured, not claimed)

From `python examples/demo.py`:

- **Elastic collisions conserve momentum and energy exactly.**
  Equal masses head-on swap velocities (`+2.000 → -2.000 m/s`);
  momentum error `0.00e+00`, kinetic energy `4.000 → 4.000`. A 1 kg
  body hitting a resting 4 kg body rebounds at `-1.8 m/s` while the
  heavy body leaves at `+1.2 m/s` — the textbook formulas, tested
  to `1e-6`.
- **Bounce heights follow e².** Dropped from 5 m with `e = 0.8`,
  apex heights are `3.175, 2.025, 1.287, 0.811 m` — successive
  ratios `0.638 / 0.635 / 0.630` against the predicted `0.640`
  (the small deficit is the discrete-timestep cost, stated rather
  than hidden).
- **Inelastic scenes dissipate energy.** 24 mixed bodies dropped
  into a walled bin: mechanical energy `1255.40 → 296.76 J` over
  6 s, non-increasing at 0.25 s sampling. A single step can gain
  at most `0.016 J` (~1e-5 relative) when positional correction
  lifts a penetrating body during a mass landing — measured and
  bounded in the tests, not rounded away.
- **Stacks rest.** A 3-box stack reaches exactly `0.00 m/s` (all
  bodies asleep) with residual overlap `2.03e-03 m` — the solver
  slop, by design.
- **No tunneling.** An 18 m/s shell fired at the floor keeps a
  floor gap of `>= 0` on every one of 720 steps.
- **Broad phase is exact.** On 200 seeded scattered circles the
  spatial hash finds the same 73 overlapping pairs as the
  19,900-test brute-force scan.

## Usage

```bash
pip install -r requirements.txt

phys2d demo                          # invariant report over all scenes
phys2d scene body-shower             # ASCII replay of one scene
phys2d scene box-stack --svg out.svg # also write an SVG snapshot
phys2d benchmark                     # hash vs brute-force pair counts

python examples/demo.py
python examples/benchmark.py
python -m pytest                     # 45 tests
```

Scenes: `elastic-duo`, `unequal-elastic`, `bounce-drop`,
`box-stack`, `body-shower`, `cannon-ball`.

## Layout

```
src/physeng2d/
  bodies.py      circles + axis-aligned boxes, AABBs
  world.py       fixed-step integrator, impulse solver, sleeping
  broadphase.py  spatial hash + brute-force reference
  scenes.py      bundled fictional scenes (seeded, reproducible)
  metrics.py     momentum / energy / trajectory fingerprints
  render.py      SVG snapshots + ASCII replay
  cli.py         phys2d demo|scene|benchmark
examples/        demo.py, benchmark.py
tests/           45 tests: invariants, broad phase, bodies/world/CLI
```

## Honest limitations

- No rotation, joints, or continuous collision detection — a body
  moving more than its own size per step could pass through a thin
  body (the floor is clamped every step, so the floor itself is
  safe at any speed).
- Restitution uses `min(e1, e2)` and friction `min(mu1, mu2)` —
  simple, documented choices, not a materials database.
- Sequential impulses converge over 4 iterations; very deep piles
  may keep a trace of overlap (bounded by the 2 mm slop).

## License

MIT — see `LICENSE`.
