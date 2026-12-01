"""Video renderer for SWMM episodes."""

from __future__ import annotations

import imageio.v3 as iio
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .geom import load_geometry
from .outdata import get_dt_seconds, get_times, load_output, read_link_matrix, read_node_matrix
from .shared import compute_link_widths, load_control_targets, output_ids


def render_video(
    inp_path: str,
    out_path: str,
    out_path_video: str,
    nodes: Optional[Iterable[str]] = None,
    links: Optional[Iterable[str]] = None,
    color_by: str = "depth",
    csv_path: Optional[str] = None,
    stride: int = 1,
    fps: int = 10,
    max_frames: Optional[int] = None,
) -> None:
    """Render an episode to MP4 or GIF."""
    matplotlib.use("Agg")
    geom = load_geometry(inp_path)
    output = load_output(out_path)
    try:
        times = get_times(output)
        get_dt_seconds(times)

        out_node_ids = output_ids(output.nodes)
        node_ids = list(nodes) if nodes else out_node_ids
        node_ids = [n for n in node_ids if n in out_node_ids]

        depth_TN = read_node_matrix(output, node_ids, "depth")
        flood_TN = read_node_matrix(output, node_ids, "flood_rate")

        coord_node_ids = [n for n in node_ids if n in geom.node_xy]
        node_coords = np.asarray([geom.node_xy[n] for n in coord_node_ids], dtype=float)
        coord_indices = [node_ids.index(n) for n in coord_node_ids]

        control_target_labels = []
        control_target_TA = np.zeros((0, 0), dtype=float)
        control_target_time_nums = np.asarray([], dtype=float)
        if csv_path:
            control_target_labels, control_target_TA, control_target_time_nums = load_control_targets(csv_path)

        fig = plt.figure(figsize=(8, 6.08))
        grid = fig.add_gridspec(2, 1, height_ratios=[4, 1])
        ax = fig.add_subplot(grid[0, 0])
        ax_act = fig.add_subplot(grid[1, 0]) if control_target_TA.size else None

        line_segments = []
        map_link_ids = [lid for lid in geom.link_poly if lid in output.links]
        for link_id in map_link_ids:
            poly = geom.link_poly.get(link_id)
            if poly is None:
                continue
            line_segments.append(poly)
        if line_segments:
            link_flow_map = read_link_matrix(output, map_link_ids, "flow_rate")
            widths = compute_link_widths(link_flow_map[0], base=0.6, scale=3.0) if link_flow_map.size else None
            lc = LineCollection(line_segments, colors="gray", linewidths=widths, alpha=0.7)
            ax.add_collection(lc)
        else:
            lc = None
            link_flow_map = np.zeros((0, 0), dtype=float)

        if color_by == "flood_rate":
            base_values = flood_TN
        else:
            base_values = depth_TN

        color_values = (
            base_values[0, coord_indices] if base_values.size else np.zeros(len(coord_indices))
        )
        vmin = float(np.nanmin(base_values)) if base_values.size else 0.0
        vmax = float(np.nanmax(base_values)) if base_values.size else 1.0
        scat = ax.scatter(
            node_coords[:, 0],
            node_coords[:, 1],
            c=color_values,
            cmap="viridis",
        )
        if vmin != vmax:
            scat.set_clim(vmin, vmax)
        flood_mask = (
            flood_TN[0, coord_indices] > 0
            if flood_TN.size
            else np.zeros(len(coord_indices), dtype=bool)
        )
        flood_scat = ax.scatter(
            node_coords[flood_mask, 0],
            node_coords[flood_mask, 1],
            facecolors="none",
            edgecolors="red",
            s=60,
            linewidths=1.2,
        )

        time_text = ax.text(
            0.02,
            0.98,
            "",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.6, "edgecolor": "none"},
        )

        if ax_act is not None and control_target_TA.size:
            action_time_nums = (
                control_target_time_nums
                if len(control_target_time_nums) == control_target_TA.shape[0]
                else np.arange(control_target_TA.shape[0], dtype=float)
            )
            for j in range(control_target_TA.shape[1]):
                ax_act.plot(action_time_nums, control_target_TA[:, j], label=control_target_labels[j])
            act_cursor = ax_act.axvline(0, color="black", alpha=0.5)
            ax_act.set_title("Control Target Settings")
            ax_act.set_xlabel("Time")
            ax_act.legend(loc="upper right", fontsize="small")
        else:
            act_cursor = None

        frames = []
        frame_count = 0
        indices = list(range(0, len(times), stride))
        for i in indices:
            if max_frames is not None and frame_count >= max_frames:
                break
            if base_values.size:
                scat.set_array(base_values[i, coord_indices])
                if vmin != vmax:
                    scat.set_clim(vmin, vmax)
            if flood_TN.size:
                mask = flood_TN[i, coord_indices] > 0
                flood_scat.set_offsets(node_coords[mask])
            if lc is not None and link_flow_map.size:
                lc.set_linewidths(compute_link_widths(link_flow_map[i], base=0.6, scale=3.0))
            time_text.set_text(str(times[i]))
            if act_cursor is not None:
                cursor_x = (
                    matplotlib.dates.date2num(times[i])
                    if len(control_target_time_nums) == control_target_TA.shape[0]
                    else i
                )
                act_cursor.set_xdata([cursor_x, cursor_x])
            fig.canvas.draw()
            frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            frames.append(frame)
            frame_count += 1

        iio.imwrite(out_path_video, frames, fps=fps)
    finally:
        try:
            output.close()
        except Exception:
            pass
