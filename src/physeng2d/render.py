"""Replay rendering: SVG snapshots and an ASCII frame view.

Rendering is a pure function of body positions — no graphics library,
no files written unless the caller asks. SVG uses a flipped y axis
so physics ``y`` (up) matches the picture.
"""

from __future__ import annotations

import numpy as np

from .bodies import CIRCLE


def svg_snapshot(world, width: int = 640, height: int = 400, pad: float = 1.0) -> str:
    """One SVG frame of the world's current state."""
    bodies = world.bodies
    xs = [b.pos[0] for b in bodies] or [0.0]
    ys = [b.pos[1] for b in bodies] or [0.0]
    x_lo = min(min(xs) - 1.0, world.x_min if world.x_min is not None else min(xs) - 1.0)
    x_hi = max(max(xs) + 1.0, world.x_max if world.x_max is not None else max(xs) + 1.0)
    y_lo = world.floor_y
    y_hi = max(max(ys) + 1.0, 2.0)
    sx = (width - 2 * pad * 10) / max(x_hi - x_lo, 1e-9)
    sy = (height - 2 * pad * 10) / max(y_hi - y_lo, 1e-9)
    s = min(sx, sy)

    def px(x: float) -> float:
        return pad * 10 + (x - x_lo) * s

    def py(y: float) -> float:
        return height - pad * 10 - (y - y_lo) * s

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#101418"/>',
        f'<line x1="{px(x_lo):.1f}" y1="{py(world.floor_y):.1f}" '
        f'x2="{px(x_hi):.1f}" y2="{py(world.floor_y):.1f}" stroke="#8b949e" stroke-width="2"/>',
    ]
    for b in bodies:
        fill = "#58a6ff" if not b.is_static else "#6e7681"
        if b.shape == CIRCLE:
            parts.append(
                f'<circle cx="{px(b.pos[0]):.1f}" cy="{py(b.pos[1]):.1f}" '
                f'r="{b.radius * s:.1f}" fill="{fill}" fill-opacity="0.85"/>'
            )
        else:
            w = 2 * b.half_extents[0] * s
            h = 2 * b.half_extents[1] * s
            parts.append(
                f'<rect x="{px(b.pos[0]) - w / 2:.1f}" y="{py(b.pos[1]) - h / 2:.1f}" '
                f'width="{w:.1f}" height="{h:.1f}" fill="{fill}" fill-opacity="0.85"/>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def ascii_frame(world, cols: int = 64, rows: int = 20) -> str:
    """A coarse text frame: ``o`` circles, ``#`` boxes, ``_`` floor."""
    bodies = world.bodies
    if not bodies:
        return "(empty world)"
    xs = [b.pos[0] for b in bodies]
    ys = [b.pos[1] for b in bodies]
    x_lo = world.x_min if world.x_min is not None else min(xs) - 1.0
    x_hi = world.x_max if world.x_max is not None else max(xs) + 1.0
    y_lo = world.floor_y
    y_hi = max(max(ys) + 0.5, 2.0)
    grid = [[" "] * cols for _ in range(rows)]
    for b in bodies:
        cx = int((b.pos[0] - x_lo) / max(x_hi - x_lo, 1e-9) * (cols - 1))
        cy = int((b.pos[1] - y_lo) / max(y_hi - y_lo, 1e-9) * (rows - 1))
        cx = min(max(cx, 0), cols - 1)
        cy = min(max(cy, 0), rows - 1)
        grid[rows - 1 - cy][cx] = "o" if b.shape == CIRCLE else "#"
    lines = ["".join(row) for row in grid]
    lines.append("_" * cols)
    return "\n".join(lines)


def replay_ascii(world, seconds: float, frames: int = 6) -> str:
    """Run the world, returning ``frames`` ASCII snapshots over time."""
    total_steps = int(round(seconds / world.dt))
    every = max(total_steps // frames, 1)
    out = []
    for f in range(frames):
        for _ in range(every):
            world.step()
        out.append(f"--- t = {(f + 1) * every * world.dt:.2f} s ---")
        out.append(ascii_frame(world))
    return "\n".join(out)
