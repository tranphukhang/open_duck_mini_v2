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

POSITION_COLOR = "#0072BD"
VELOCITY_COLOR = "#FF0000"
ANGULAR_COLOR = "#FF0000"

LINEWIDTH = 1.3
BACKGROUND = "#FFFFFF"

FIGSIZE = (11, 7.5)
DPI = 300


# ==========================================
# LOAD CONTROL DATA
# ==========================================

def load_data(csv_path):

    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    required = [
        "t_end_s",
        "com_x", "com_y", "com_z",
        "vel_x", "vel_y", "vel_z",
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

    position = df[
        ["com_x", "com_y", "com_z"]
    ].to_numpy(dtype=float)

    velocity = df[
        ["vel_x", "vel_y", "vel_z"]
    ].to_numpy(dtype=float)

    if np.any(np.diff(t) <= 0):
        raise ValueError("Invalid time sequence")

    # Euler angles: roll, pitch, yaw
    rpy = np.deg2rad(
        df[
            [
                "rpy_deg_roll",
                "rpy_deg_pitch",
                "rpy_deg_yaw"
            ]
        ].to_numpy(dtype=float)
    )

    # Avoid discontinuities at +/- pi
    rpy = np.unwrap(rpy, axis=0)

    # ======================================
    # ESTIMATED ANGULAR VELOCITY
    # ======================================

    rpy_rate = np.gradient(
        rpy, t, axis=0, edge_order=2
    )

    roll = rpy[:, 0]
    pitch = rpy[:, 1]
    yaw = rpy[:, 2]

    roll_rate = rpy_rate[:, 0]
    pitch_rate = rpy_rate[:, 1]
    yaw_rate = rpy_rate[:, 2]

    # R_WB = Rz(yaw) Ry(pitch) Rx(roll)
    # Angular velocity expressed in W

    wx = (
        np.cos(yaw)
        * np.cos(pitch)
        * roll_rate
        - np.sin(yaw)
        * pitch_rate
    )

    wy = (
        np.sin(yaw)
        * np.cos(pitch)
        * roll_rate
        + np.cos(yaw)
        * pitch_rate
    )

    wz = (
        yaw_rate
        - np.sin(pitch)
        * roll_rate
    )

    omega = np.column_stack(
        (wx, wy, wz)
    )

    return t, position, velocity, omega


# ==========================================
# FIGURE STYLE
# ==========================================

def style_axis(ax):

    ax.set_facecolor(BACKGROUND)

    ax.tick_params(
        axis="both",
        direction="in",
        top=True,
        right=True,
        labelsize=10,
        length=3.5,
        width=0.7,
        colors="#404040"
    )

    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#606060")

    ax.grid(False)

    ax.set_xlabel(
        "Time (s)",
        fontsize=11
    )


# ==========================================
# GENERATE FIGURE
# ==========================================

def plot_com_state(
    t,
    position,
    velocity,
    omega,
    out
):

    fig, axes = plt.subplots(
        3, 3,
        figsize=FIGSIZE
    )

    fig.patch.set_facecolor(BACKGROUND)

    labels = ["X", "Y", "Z"]

    titles = [
        "Body CoM Position",
        "Body CoM Velocity",
        "Estimated Angular Velocity"
    ]

    for j, title in enumerate(titles):

        axes[0, j].set_title(
            title,
            fontsize=12,
            fontweight="bold",
            pad=6
        )

    for i in range(3):

        # COLUMN 1: POSITION

        axes[i, 0].plot(
            t,
            position[:, i],
            color=POSITION_COLOR,
            linewidth=LINEWIDTH
        )

        axes[i, 0].set_ylabel(
            f"Position {labels[i]} (m)",
            fontsize=11
        )

        # COLUMN 2: LINEAR VELOCITY

        axes[i, 1].plot(
            t,
            velocity[:, i],
            color=VELOCITY_COLOR,
            linewidth=LINEWIDTH
        )

        axes[i, 1].set_ylabel(
            f"Velocity {labels[i]} (m/s)",
            fontsize=11
        )

        # COLUMN 3: ANGULAR VELOCITY

        axes[i, 2].plot(
            t,
            omega[:, i],
            color=ANGULAR_COLOR,
            linewidth=LINEWIDTH
        )

        axes[i, 2].set_ylabel(
            rf"$\omega_{labels[i]}$ (rad/s)",
            fontsize=11
        )

        # COMMON AXIS STYLE

        for j in range(3):

            ax = axes[i, j]

            style_axis(ax)

            ax.set_xlim(0, round(t[-1], 8))

            ax.set_xticks(
                np.linspace(
                    0,
                    round(t[-1], 8),
                    3
                )
            )

            ax.margins(y=0.08)

            ax.ticklabel_format(
                axis="y",
                style="plain",
                useOffset=False
            )

    fig.tight_layout(
        pad=1.2,
        w_pad=1.5,
        h_pad=1.0
    )

    out.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # PNG
    fig.savefig(
        out,
        dpi=DPI,
        bbox_inches="tight",
        facecolor=BACKGROUND
    )

    # Vector PDF for paper
    fig.savefig(
        out.with_suffix(".pdf"),
        bbox_inches="tight",
        facecolor=BACKGROUND
    )

    plt.close(fig)

    print(f"Saved PNG: {out.resolve()}")
    print(f"Saved PDF: {out.with_suffix('.pdf').resolve()}")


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
            "figures_com_state/proposed_com_state.png"
        )
    )

    args = parser.parse_args()

    t, position, velocity, omega = load_data(
        args.control
    )

    plot_com_state(
        t,
        position,
        velocity,
        omega,
        args.out
    )


if __name__ == "__main__":
    main()