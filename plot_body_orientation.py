#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# PLOT CONFIGURATION
# ==========================================

ROLL_COLOR = "#0072BD"
PITCH_COLOR = "#D95319"
YAW_COLOR = "#EDB120"
DESIRED_COLOR = "#7E2F8E"

LINEWIDTH = 1.5
BACKGROUND = "#FFFFFF"

FIGSIZE = (8, 3.5)
DPI = 300


# ==========================================
# LOAD DATA
# ==========================================

def load_data(csv_path):

    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    required = [
        "t_end_s",
        "rpy_deg_roll",
        "rpy_deg_pitch",
        "rpy_deg_yaw"
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    t = df["t_end_s"].to_numpy(dtype=float)

    roll = df["rpy_deg_roll"].to_numpy(dtype=float)
    pitch = df["rpy_deg_pitch"].to_numpy(dtype=float)
    yaw = df["rpy_deg_yaw"].to_numpy(dtype=float)

    desired = np.zeros_like(t)

    return t, roll, pitch, yaw, desired


# ==========================================
# PLOT BODY ORIENTATION
# ==========================================

def plot_orientation(
    t, roll, pitch, yaw, desired, out
):

    fig, ax = plt.subplots(figsize=FIGSIZE)

    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    ax.plot(
        t, roll,
        color=ROLL_COLOR,
        linewidth=LINEWIDTH,
        label="Roll"
    )

    ax.plot(
        t, pitch,
        color=PITCH_COLOR,
        linewidth=LINEWIDTH,
        label="Pitch"
    )

    ax.plot(
        t, yaw,
        color=YAW_COLOR,
        linewidth=LINEWIDTH,
        label="Yaw"
    )

    ax.plot(
        t, desired,
        color=DESIRED_COLOR,
        linewidth=LINEWIDTH,
        linestyle=(0, (5, 5)),
        label="Desired"
    )

    # Title and axis labels
    ax.set_title(
        "Body Orientation in Euler Angles",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Rotation (deg.)", fontsize=12)

    # Axis limits
    ax.set_xlim(0, round(t[-1], 8))

    max_angle = np.max(
        np.abs(np.column_stack((roll, pitch, yaw)))
    )

    y_limit = max(5, np.ceil(max_angle / 5) * 5)

    ax.set_ylim(-y_limit, y_limit)
    ax.set_yticks([-y_limit, 0, y_limit])

    ax.set_xticks(
        np.linspace(0, round(t[-1], 8), 7)
    )

    # MATLAB-like axis style
    ax.tick_params(
        axis="both",
        direction="in",
        top=True,
        right=True,
        labelsize=10,
        length=4,
        width=0.8,
        colors="#404040"
    )

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#606060")

    ax.grid(False)

    # Legend
    ax.legend(
        loc="lower right",
        ncol=4,
        fontsize=10,
        frameon=True,
        fancybox=False,
        edgecolor="black",
        facecolor="white",
        framealpha=1.0,
        handlelength=3,
        columnspacing=0.8,
        handletextpad=0.4
    )

    fig.tight_layout()

    out.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        out,
        dpi=DPI,
        bbox_inches="tight",
        facecolor=BACKGROUND
    )

    plt.close(fig)

    print(f"Saved figure: {out.resolve()}")


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--control",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "figures_body_orientation/proposed_orientation.png"
        )
    )

    args = parser.parse_args()

    data = load_data(args.control)

    plot_orientation(*data, args.out)


if __name__ == "__main__":
    main()