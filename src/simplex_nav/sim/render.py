"""Headless rendering to RGB arrays (Pillow) and GIF export. No windows are opened."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simplex_nav.sim.simulator import Frame
from simplex_nav.sim.world import Cell, WorldSpec, rect_cells

BG = (248, 248, 246)
GRID = (230, 230, 226)
SHELF = (90, 90, 96)
NO_GO = (220, 60, 60, 90)
CAUTION = (245, 165, 35, 80)
LOCATION = (40, 110, 200)
ITEM = (150, 100, 50)
ROBOT = (30, 160, 80)
TRAIL = (30, 160, 80)
FORKLIFT = (235, 190, 20)
HUMAN = (140, 70, 170)
BLOCK = (20, 20, 20)
DOOR_OPEN = (200, 200, 190)
DOOR_CLOSED = (120, 70, 30)
TEXT = (30, 30, 30)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def render_frame(
    spec: WorldSpec,
    frame: Frame,
    trail: list[Cell] | None = None,
    title: str = "",
    cell_px: int = 22,
    panel_lines: list[str] | None = None,
    panel_width: int = 0,
) -> np.ndarray:
    """Render one frame as an ``(H, W, 3)`` uint8 array."""
    w, h = spec.size
    banner_h = 2 * 16 + 10
    status_h = 22
    width = w * cell_px + panel_width
    height = banner_h + h * cell_px + status_h
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img, "RGBA")
    font, small = _font(13), _font(10)
    oy = banner_h

    def box(c: Cell, pad: int = 0) -> tuple[int, int, int, int]:
        x, y = c
        return (
            x * cell_px + pad,
            oy + y * cell_px + pad,
            (x + 1) * cell_px - 1 - pad,
            oy + (y + 1) * cell_px - 1 - pad,
        )

    for x in range(w + 1):
        draw.line([(x * cell_px, oy), (x * cell_px, oy + h * cell_px)], fill=GRID)
    for y in range(h + 1):
        draw.line([(0, oy + y * cell_px), (w * cell_px, oy + y * cell_px)], fill=GRID)

    for z in spec.zones:
        x, y, zw, zh = z.rect
        color = NO_GO if z.kind == "no_go" else CAUTION
        draw.rectangle(
            (x * cell_px, oy + y * cell_px, (x + zw) * cell_px - 1, oy + (y + zh) * cell_px - 1),
            fill=color,
            outline=color[:3],
        )
        draw.text((x * cell_px + 2, oy + y * cell_px + 1), z.name, fill=color[:3], font=small)
    for r in spec.shelves:
        for c in rect_cells(r):
            draw.rectangle(box(c), fill=SHELF)
    for d in spec.doors:
        closed = d.name in frame.closed_doors
        for c in d.cells:
            draw.rectangle(box(tuple(c), 2), fill=DOOR_CLOSED if closed else DOOR_OPEN)
    for c in frame.blocked:
        b = box(tuple(c), 3)
        draw.line([b[:2], b[2:]], fill=BLOCK, width=2)
        draw.line([(b[0], b[3]), (b[2], b[1])], fill=BLOCK, width=2)
    for name, loc in spec.locations.items():
        draw.rectangle(box(tuple(loc.cell), 4), outline=LOCATION, width=2)
        lx, ly = loc.cell
        tx = min(lx * cell_px, w * cell_px - 6 * len(name))
        ty = oy + ly * cell_px + (cell_px if ly < h - 1 else -12)
        draw.text((tx, ty), name, fill=LOCATION, font=small)
    for c in frame.items.values():
        if c is not None:
            draw.rectangle(box(tuple(c), 7), fill=ITEM)
    if trail and len(trail) > 1:
        pts = [(x * cell_px + cell_px // 2, oy + y * cell_px + cell_px // 2) for x, y in trail]
        draw.line(pts, fill=TRAIL + (160,), width=3)
    for name, c in frame.obstacles.items():
        color = FORKLIFT if name.startswith("forklift") else HUMAN
        if name.startswith("forklift"):
            draw.rectangle(box(tuple(c), 2), fill=color, outline=TEXT)
        else:
            draw.ellipse(box(tuple(c), 3), fill=color)
    draw.ellipse(box(tuple(frame.robot), 2), fill=ROBOT, outline=TEXT, width=2)
    if frame.carrying:
        draw.rectangle(box(tuple(frame.robot), 8), fill=ITEM)

    draw.rectangle((0, 0, width, banner_h - 4), fill=(255, 255, 255))
    if title:
        draw.text((6, 4), title, fill=TEXT, font=font)
    draw.text((6, 4 + 16), frame.banner[:110], fill=(60, 60, 60), font=font)
    status = (
        f"step {frame.step}   battery {frame.battery:.0f}%   "
        f"carrying {frame.carrying or '-'}"
    )
    draw.text((6, oy + h * cell_px + 4), status, fill=TEXT, font=font)

    if panel_width and panel_lines:
        px = w * cell_px + 8
        draw.rectangle((w * cell_px, 0, width, height), fill=(255, 255, 255))
        for i, line in enumerate(panel_lines[: (height - 8) // 14]):
            draw.text((px, 6 + 14 * i), line[:48], fill=TEXT, font=small)
    return np.asarray(img)


def render_episode(
    spec: WorldSpec, frames: list[Frame], title: str = "", every: int = 1, cell_px: int = 22
) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    trail: list[Cell] = []
    for i, f in enumerate(frames):
        if not trail or trail[-1] != tuple(f.robot):
            trail.append(tuple(f.robot))
        if i % every == 0 or i == len(frames) - 1 or f.banner != frames[i - 1].banner:
            out.append(render_frame(spec, f, trail, title=title, cell_px=cell_px))
    return out


def hstack_videos(videos: list[list[np.ndarray]], gap: int = 8) -> list[np.ndarray]:
    """Place several frame sequences side by side, holding the last frame of shorter ones."""
    n = max(len(v) for v in videos)
    height = max(v[0].shape[0] for v in videos)
    out = []
    for i in range(n):
        tiles = []
        for v in videos:
            f = v[min(i, len(v) - 1)]
            pad = np.full((height - f.shape[0], f.shape[1], 3), 255, np.uint8)
            tiles += [np.vstack([f, pad]), np.full((height, gap, 3), 255, np.uint8)]
        out.append(np.hstack(tiles[:-1]))
    return out


def save_gif(frames: list[np.ndarray], path: str | Path, fps: int = 8, hold_last: int = 12) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(f) for f in frames] + [Image.fromarray(frames[-1])] * hold_last
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0,
        optimize=True,
    )
    return path
