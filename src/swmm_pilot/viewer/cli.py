"""CLI for SWMM episode video rendering."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .paths import resolve_episode_paths
from .video import render_video


def main() -> None:
    parser = argparse.ArgumentParser(description="SWMM episode video renderer")
    parser.add_argument("--episode-dir", type=str, default=None)
    parser.add_argument("--episode-path", type=str, default=None)
    parser.add_argument("--inp", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--mode", type=str, default="mp4", choices=["mp4", "gif"])
    parser.add_argument("--nodes", nargs="*", default=None)
    parser.add_argument("--links", nargs="*", default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--max-links", type=int, default=None)
    parser.add_argument("--topk-flood-nodes", type=int, default=10)
    parser.add_argument("--color-by", type=str, default="depth", choices=["depth", "flood_rate"])
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--mlflow-uri", type=str, default=None)
    parser.add_argument("--mlflow-exp", type=str, default=None)
    args = parser.parse_args()

    if args.episode_path:
        base = Path(args.episode_path)
        args.inp = str(base.with_suffix(".inp"))
        args.out = str(base.with_suffix(".out"))
        if args.csv is None:
            csv_path = base.with_suffix(".csv")
            args.csv = str(csv_path) if csv_path.exists() else None

    inp_path, out_path, meta_path = resolve_episode_paths(
        episode_dir=args.episode_dir, inp=args.inp, out=args.out
    )

    out_dir = Path(args.episode_dir) if args.episode_dir else Path(out_path).parent
    out_file = out_dir / f"render.{args.mode}"
    render_video(
        str(inp_path),
        str(out_path),
        str(out_file),
        nodes=args.nodes,
        links=args.links,
        color_by=args.color_by,
        stride=args.stride,
        fps=args.fps,
    )
    if args.mlflow_uri or args.mlflow_exp:
        try:
            import mlflow
        except Exception:
            print("MLflow not available; skipping artifact logging.")
            return
        if args.mlflow_uri:
            mlflow.set_tracking_uri(args.mlflow_uri)
        if args.mlflow_exp:
            mlflow.set_experiment(args.mlflow_exp)
        active = mlflow.active_run()
        started_run = False
        if active is None:
            run_id = os.environ.get("MLFLOW_RUN_ID")
            mlflow.start_run(run_id=run_id, run_name=out_dir.name)
            started_run = True
        try:
            mlflow.log_artifact(str(out_file))
            mlflow.log_params(
                {
                    "render_mode": args.mode,
                    "render_color_by": args.color_by,
                    "render_stride": args.stride,
                    "render_fps": args.fps,
                }
            )
        finally:
            if started_run:
                mlflow.end_run()


if __name__ == "__main__":
    main()
