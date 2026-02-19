"""
plots.py — Publication-quality plots for the Beer Game MARL paper.

Generates all figures needed for the paper:
  Fig 1: Bullwhip effect visualization (orders vs demand per echelon)
  Fig 2: Variance Ratio comparison (MARL vs Baseline)
  Fig 3: Learning curves (system cost over training)
  Fig 4: Inventory dynamics over time
  Fig 5: Order variance across echelons (bar chart)
  Fig 6: Stress test response (demand shock)

Usage:
    from evaluation.plots import plot_all
    plot_all(env_history, marl_metrics, baseline_metrics, training_log)
"""

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/headless
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import Optional, Dict

sys.path.insert(0, str(Path(__file__).parent.parent))
from env.configs import ENV_CONFIG

# ── Style settings ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

AGENT_COLORS = ["#2196F3", "#FF9800", "#4CAF50", "#9C27B0"]
AGENT_NAMES = ENV_CONFIG["agent_names"]


def plot_bullwhip_effect(env_history: dict, save_path: str = "results/fig1_bullwhip.png",
                          title_suffix: str = ""):
    """
    Fig 1: Classic bullwhip visualization.
    Shows orders and demand for each echelon — variance should amplify upstream.
    """
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f"Bullwhip Effect: Orders vs Demand per Echelon {title_suffix}",
                 fontsize=14, fontweight="bold", y=1.01)

    demands = np.array(env_history["demands"])
    T = len(demands)
    t = np.arange(T)

    for i, (ax, name, color) in enumerate(zip(axes, AGENT_NAMES, AGENT_COLORS)):
        orders = np.array(env_history["orders"][i])

        if i == 0:
            ax.plot(t, demands, color="gray", alpha=0.7, linewidth=1.2,
                    label="Customer Demand", linestyle="--")
        ax.plot(t, orders, color=color, linewidth=1.5,
                label=f"{name} Orders", alpha=0.9)
        ax.fill_between(t, orders, alpha=0.15, color=color)

        var_ratio = np.var(orders) / (np.var(demands) + 1e-9)
        ax.set_ylabel("Units")
        ax.set_title(f"{name}  |  Order Variance Ratio = {var_ratio:.3f}",
                     fontsize=11)
        ax.legend(loc="upper right")
        ax.set_ylim(0, max(orders.max(), demands.max()) * 1.3)

    axes[-1].set_xlabel("Time Period")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


def plot_variance_ratio_comparison(
    marl_metrics: dict,
    baseline_metrics: dict,
    save_path: str = "results/fig2_variance_ratios.png",
):
    """
    Fig 2: Side-by-side variance ratio bar chart (MARL vs Baseline).
    This is the KEY result figure for the paper.
    """
    x = np.arange(len(AGENT_NAMES))
    width = 0.35

    baseline_vrs = [baseline_metrics[n]["variance_ratio"] for n in AGENT_NAMES]
    marl_vrs = [marl_metrics[n]["variance_ratio"] for n in AGENT_NAMES]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(x - width / 2, baseline_vrs, width, label="Order-Up-To (Baseline)",
                   color="#EF5350", alpha=0.85, edgecolor="black", linewidth=0.8)
    bars2 = ax.bar(x + width / 2, marl_vrs, width, label="MARL-RPPO (Ours)",
                   color="#42A5F5", alpha=0.85, edgecolor="black", linewidth=0.8)

    # Annotate bars with values
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    # Horizontal line at VR=1 (no bullwhip)
    ax.axhline(y=1.0, color="green", linestyle="--", alpha=0.7,
               label="VR=1 (No Bullwhip)")

    ax.set_xlabel("Echelon")
    ax.set_ylabel("Variance Ratio  [Var(Orders) / Var(Customer Demand)]")
    ax.set_title("Bullwhip Effect Reduction: MARL vs Order-Up-To Baseline\n"
                 "(Lower VR = Less Bullwhip)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(AGENT_NAMES)
    ax.legend()
    ax.set_ylim(0, max(max(baseline_vrs), max(marl_vrs)) * 1.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


def plot_learning_curves(
    training_log: list,
    save_path: str = "results/fig3_learning_curves.png",
    window: int = 20,
):
    """
    Fig 3: System cost and variance ratio over training episodes.
    Shows convergence of MARL training.
    """
    episodes = [m["episode"] for m in training_log]
    system_costs = [m["total_system_cost"] for m in training_log]
    agent_names = ENV_CONFIG["agent_names"]

    vrs_per_echelon = {
        name: [m[name]["variance_ratio"] for m in training_log]
        for name in agent_names
    }

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # System cost
    smoothed_costs = np.convolve(system_costs, np.ones(window) / window, mode="valid")
    ax1.plot(episodes[window - 1:], smoothed_costs, color="#1565C0", linewidth=2)
    ax1.fill_between(episodes[window - 1:], smoothed_costs * 0.95, smoothed_costs * 1.05,
                     alpha=0.2, color="#1565C0")
    ax1.set_ylabel("Total System Cost")
    ax1.set_title(f"Learning Curve — System Cost (smoothed window={window})",
                  fontweight="bold")
    ax1.set_xlabel("Episode")

    # Variance ratios per echelon
    for name, color in zip(agent_names, AGENT_COLORS):
        vrs = vrs_per_echelon[name]
        smoothed = np.convolve(vrs, np.ones(window) / window, mode="valid")
        ax2.plot(episodes[window - 1:], smoothed, color=color, linewidth=1.8, label=name)

    ax2.axhline(y=1.0, color="gray", linestyle="--", alpha=0.6, label="VR=1 (no bullwhip)")
    ax2.set_ylabel("Variance Ratio VR")
    ax2.set_xlabel("Episode")
    ax2.set_title("Variance Ratio per Echelon During Training", fontweight="bold")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


def plot_inventory_dynamics(
    env_history: dict,
    save_path: str = "results/fig4_inventory.png",
    t_start: int = 0,
    t_end: int = 200,
):
    """
    Fig 4: Inventory and backlog dynamics over time for each echelon.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()

    for i, (name, color) in enumerate(zip(AGENT_NAMES, AGENT_COLORS)):
        ax = axes[i]
        inv = np.array(env_history["inventories"][i])[t_start:t_end]
        bl = np.array(env_history["backlogs"][i])[t_start:t_end]
        t = np.arange(t_start, t_start + len(inv))

        ax.fill_between(t, 0, inv, alpha=0.3, color=color, label="Inventory")
        ax.plot(t, inv, color=color, linewidth=1.5)
        ax.fill_between(t, 0, -bl, alpha=0.3, color="red", label="Backlog (neg)")
        ax.plot(t, -bl, color="red", linewidth=1.0, linestyle="--")
        ax.axhline(y=0, color="black", linewidth=0.8)

        ax.set_title(f"{name}", fontweight="bold")
        ax.set_xlabel("Period")
        ax.set_ylabel("Units")
        ax.legend(loc="upper right")

    fig.suptitle("Inventory & Backlog Dynamics", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


def plot_service_levels(
    marl_metrics: dict,
    baseline_metrics: dict,
    save_path: str = "results/fig5_service_levels.png",
):
    """Fig 5: Service level comparison bar chart."""
    x = np.arange(len(AGENT_NAMES))
    width = 0.35

    baseline_sl = [baseline_metrics[n]["service_level"] for n in AGENT_NAMES]
    marl_sl = [marl_metrics[n]["service_level"] for n in AGENT_NAMES]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, baseline_sl, width, label="Order-Up-To",
           color="#EF5350", alpha=0.85)
    ax.bar(x + width / 2, marl_sl, width, label="MARL-RPPO",
           color="#42A5F5", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(AGENT_NAMES)
    ax.set_ylabel("Service Level (fraction of periods with zero backlog)")
    ax.set_title("Service Level Comparison", fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


def plot_all(
    env_history: dict,
    marl_metrics: dict,
    baseline_metrics: dict,
    training_log: list,
    output_dir: str = "results",
    policy_label: str = "MARL",
):
    """
    Generate all paper figures at once.

    Args:
        env_history:       env.history dict from a MARL evaluation episode
        marl_metrics:      Output from evaluate_agents()
        baseline_metrics:  Output from run_baseline()
        training_log:      List of metric dicts from train()
        output_dir:        Where to save plots
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("\nGenerating paper figures...")
    plot_bullwhip_effect(env_history, f"{output_dir}/fig1_bullwhip_{policy_label}.png",
                          title_suffix=f"({policy_label})")
    plot_variance_ratio_comparison(marl_metrics, baseline_metrics,
                                    f"{output_dir}/fig2_variance_ratios.png")

    if training_log:
        plot_learning_curves(training_log, f"{output_dir}/fig3_learning_curves.png")

    plot_inventory_dynamics(env_history, f"{output_dir}/fig4_inventory.png")
    plot_service_levels(marl_metrics, baseline_metrics, f"{output_dir}/fig5_service_levels.png")

    print(f"\nAll figures saved to {output_dir}/")
