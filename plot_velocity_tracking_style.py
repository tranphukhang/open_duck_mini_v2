#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot velocity tracking figures with a MATLAB-like layout/style.

Generate:
1) baseline only
2) compensated only
3) baseline vs compensated

Expected CSV columns:
- t_end_s (preferred) or t_start_s
- vel_x
- vx_command_mps (preferred)
Fallback columns are also supported.

Example:
python plot_velocity_tracking_style.py \
  --baseline velocity_ff_results/20261214_183538_061298/vx60mmps_OFF/walk_LIPM20msN40_SRBD20msN10_60mmps_50Hz_D40_S160_H8_6s_euler_split0_emf0.8_vg0_qy15_qvy1_nominal_ahead1_control.csv \
  --comp velocity_ff_results/20261214_183538_061298/vx60mmps_ON/walk_LIPM20msN40_SRBD20msN10_60mmps_50Hz_D40_S160_H8_6s_euler_split0_emf0.8_vg2_qy15_qvy1_nominal_ahead1_control.csv \
  --outdir figures_velocity_tracking
"""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =========================
# Helpers
# =========================
def pick_first_existing(df, candidates, name_for_error):
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(
        f"Cannot find column for {name_for_error}. "
        f"Tried: {candidates}. Available columns: {list(df.columns)}"
    )


def load_tracking_csv(csv_path):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    t_col = pick_first_existing(df, ["t_end_s", "t_start_s", "time_s", "t"], "time")
    v_col = pick_first_existing(df, ["vel_x", "vx_actual_mps", "com_vel_x", "vx"], "actual velocity")
    d_col = pick_first_existing(df, ["vx_command_mps", "vx_ref_mps", "vx_des_mps", "vx_ff_mps"], "desired velocity")

    data = pd.DataFrame({
        "t": df[t_col].astype(float),
        "v_actual": df[v_col].astype(float),
        "v_desired": df[d_col].astype(float),
    })

    return data


def apply_style(ax, title, xlim=None, ylim=None):
    # MATLAB-like feeling
    fig = ax.figure
    fig.patch.set_facecolor((0.94, 0.94, 0.94))
    ax.set_facecolor((0.94, 0.94, 0.94))

    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("Time (s)", fontsize=14)
    ax.set_ylabel("CoM velocity X (m/s)", fontsize=14)

    ax.tick_params(
        axis="both",
        labelsize=12,
        direction="in",
        top=True,
        right=True,
        length=4,
        width=0.8,
        colors="0.35"
    )

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("0.35")

    if xlim is not None:
        ax.set_xlim(xlim)

    if ylim is not None:
        ax.set_ylim(ylim)

    ax.grid(False)


def save_single_plot(data, save_path, actual_label, title):
    fig, ax = plt.subplots(figsize=(7.8, 5.0), dpi=120)

    # Actual: blue solid
    ax.plot(
        data["t"], data["v_actual"],
        color="#0072BD", linewidth=2.0, linestyle="-",
        label=actual_label
    )

    # Desired: orange dotted
    ax.plot(
        data["t"], data["v_desired"],
        color="#D95319", linewidth=2.0, linestyle=(0, (1.0, 1.2)),
        label="Desired Velocity"
    )

    xmin = float(data["t"].min())
    xmax = float(data["t"].max())

    ymin = min(data["v_actual"].min(), data["v_desired"].min())
    ymax = max(data["v_actual"].max(), data["v_desired"].max())

    margin_y = 0.05 * (ymax - ymin if ymax > ymin else 1.0)
    ylim = (ymin - margin_y, ymax + margin_y)

    apply_style(ax, title=title, xlim=(xmin, xmax), ylim=ylim)

    leg = ax.legend(
        loc="lower right",
        fontsize=10,
        frameon=True,
        fancybox=False,
        edgecolor="black",
        facecolor="white",
        framealpha=1.0,
        borderpad=0.6,
        handlelength=3.0,
        handletextpad=0.5
    )
    for line in leg.get_lines():
        line.set_linewidth(2.0)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_combined_plot(base_data, comp_data, save_path, title):
    fig, ax = plt.subplots(figsize=(7.8, 5.0), dpi=120)

    # Desired once
    ax.plot(
        base_data["t"], base_data["v_desired"],
        color="#D95319", linewidth=2.0, linestyle=(0, (1.0, 1.2)),
        label="Desired Velocity"
    )

    # Baseline: blue solid
    ax.plot(
        base_data["t"], base_data["v_actual"],
        color="#0072BD", linewidth=2.0, linestyle="-",
        label="Baseline"
    )

    # Compensated: green solid (distinct but still clean)
    ax.plot(
        comp_data["t"], comp_data["v_actual"],
        color="#77AC30", linewidth=2.0, linestyle="-",
        label="Compensated"
    )

    xmin = min(float(base_data["t"].min()), float(comp_data["t"].min()))
    xmax = max(float(base_data["t"].max()), float(comp_data["t"].max()))

    ymin = min(
        base_data["v_actual"].min(),
        comp_data["v_actual"].min(),
        base_data["v_desired"].min(),
    )
    ymax = max(
        base_data["v_actual"].max(),
        comp_data["v_actual"].max(),
        base_data["v_desired"].max(),
    )

    margin_y = 0.05 * (ymax - ymin if ymax > ymin else 1.0)
    ylim = (ymin - margin_y, ymax + margin_y)

    apply_style(ax, title=title, xlim=(xmin, xmax), ylim=ylim)

    leg = ax.legend(
        loc="lower right",
        fontsize=10,
        frameon=True,
        fancybox=False,
        edgecolor="black",
        facecolor="white",
        framealpha=1.0,
        borderpad=0.6,
        handlelength=3.0,
        handletextpad=0.5
    )
    for line in leg.get_lines():
        line.set_linewidth(2.0)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser(description="Plot velocity tracking figures in a MATLAB-like style.")
    parser.add_argument("--baseline", type=Path, required=True, help="Path to baseline/OFF control CSV")
    parser.add_argument("--comp", type=Path, required=True, help="Path to compensated/ON control CSV")
    parser.add_argument("--outdir", type=Path, default=Path("figures_velocity_tracking"), help="Output directory")
    parser.add_argument("--baseline-title", type=str, default="Velocity Tracking")
    parser.add_argument("--comp-title", type=str, default="Velocity Tracking")
    parser.add_argument("--combined-title", type=str, default="Velocity Tracking")

    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    baseline_data = load_tracking_csv(args.baseline)
    comp_data = load_tracking_csv(args.comp)

    # 1) baseline only
    save_single_plot(
        baseline_data,
        args.outdir / "baseline_velocity_tracking.png",
        actual_label="Actual Velocity",
        title=args.baseline_title
    )

    # 2) compensated only
    save_single_plot(
        comp_data,
        args.outdir / "compensated_velocity_tracking.png",
        actual_label="Actual Velocity",
        title=args.comp_title
    )

    # 3) both together
    save_combined_plot(
        baseline_data,
        comp_data,
        args.outdir / "baseline_vs_compensated_velocity_tracking.png",
        title=args.combined_title
    )

    print(f"Saved figures to: {args.outdir.resolve()}")
    print(" - baseline_velocity_tracking.png")
    print(" - compensated_velocity_tracking.png")
    print(" - baseline_vs_compensated_velocity_tracking.png")


if __name__ == "__main__":
    main()