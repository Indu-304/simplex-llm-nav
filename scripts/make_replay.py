"""Render episode traces to a GIF. Several traces are placed side by side.

    python scripts/make_replay.py runs/mock/traces/A.jsonl runs/mock/traces/B.jsonl \
        --titles "no verifier" "with verifier" --out docs/assets/comparison.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

from simplex_nav.agents.trace import load_sim_frames
from simplex_nav.sim.render import hstack_videos, render_episode, save_gif
from simplex_nav.sim.world import WorldSpec


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("traces", nargs="+")
    p.add_argument("--titles", nargs="*", default=None)
    p.add_argument("--out", default="runs/replay.gif")
    p.add_argument("--worlds-dir", default="configs/worlds")
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--every", type=int, default=1, help="render every n-th sim step")
    args = p.parse_args()

    titles = args.titles or [Path(t).stem for t in args.traces]
    videos = []
    for path, title in zip(args.traces, titles, strict=False):
        world_name, frames = load_sim_frames(path)
        spec = WorldSpec.from_yaml(Path(args.worlds_dir) / f"{world_name}.yaml")
        videos.append(render_episode(spec, frames, title=title, every=args.every))
    frames = videos[0] if len(videos) == 1 else hstack_videos(videos)
    print(save_gif(frames, args.out, fps=args.fps))


if __name__ == "__main__":
    main()
