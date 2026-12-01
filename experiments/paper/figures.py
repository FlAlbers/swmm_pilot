"""Plot helpers for the paper reproduction report."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd


COLORS = {"PPO": "#1f77b4", "SAC": "#d62728", "EFD": "#2ca02c", "Fixed": "#ff7f0e", "Uncontrolled": "#777777"}


def action_penalty(sweep: pd.DataFrame) -> Figure:
    figure, axis = plt.subplots(figsize=(6.8, 4.2), dpi=180)
    for label, group in sweep.groupby("algorithm"):
        axis.scatter(group.setting_changes, group.validation_cso_m3, color=COLORS[label], label=label,
                     marker="o" if label == "PPO" else "s", s=48, alpha=.9)
        for row in group.itertuples():
            weight = row.action_penalty_weight
            axis.annotate(f"{weight:g}" if weight else "no penalty", (row.setting_changes, row.validation_cso_m3),
                          xytext=(5, 4), textcoords="offset points", fontsize=8)
    axis.set(xlabel="Setting changes [count]", ylabel="Total CSO volume [m³]", title="Action-penalty trade-off")
    axis.legend(fontsize=8)
    axis.grid(alpha=.25)
    figure.text(.5, .01, "Lower-left is preferable. Labels show penalty weight.", ha="center", fontsize=8)
    figure.tight_layout(rect=(0, .04, 1, 1))
    return figure
