"""
metrics.py — Evaluation metrics for the Beer Game MARL paper.

This module computes ALL metrics required for the paper's evaluation section:
  1. Total Cost (efficiency)
  2. Inventory Variance (stability)
  3. Order Variance (bullwhip indicator)
  4. Variance Ratio — VR = Var(Orders_upstream) / Var(Customer_Demand) [KEY METRIC]
  5. Service Level (practicality)
  6. Bullwhip Effect index across echelons

Usage:
    from evaluation.metrics import evaluate_agents, compare_policies
"""

import sys
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from env.beer_game_env import BeerGameEnv
from env.configs import ENV_CONFIG, TRAIN_CONFIG


def evaluate_agents(
    agents,                     # list of RPPOAgent objects (trained)
    env: BeerGameEnv,
    n_episodes: int = 10,
    seed_offset: int = 9999,    # use different seeds from training
) -> dict:
    """
    Evaluate trained RPPO agents on the Beer Game environment.

    Args:
        agents:      List of 4 trained RPPOAgent objects
        env:         BeerGameEnv instance
        n_episodes:  Number of evaluation episodes
        seed_offset: Start seed (different from training seeds)

    Returns:
        dict with averaged metrics across evaluation episodes
    """
    import torch

    cfg = env.cfg
    agent_names = cfg["agent_names"]
    all_episode_metrics = []

    for ep in range(n_episodes):
        observations, _ = env.reset(seed=seed_offset + ep)

        # Reset LSTM states
        for agent in agents:
            agent.reset_lstm()

        for t in range(cfg["episode_length"]):
            actions = {}
            for i, agent in enumerate(agents):
                with torch.no_grad():
                    action, _, _ = agent.select_action(observations[i])
                actions[i] = action

            observations, rewards, terminated, truncated, infos = env.step(actions)
            if terminated[0]:
                break

        metrics = env.get_metrics()
        all_episode_metrics.append(metrics)

    return _average_metrics(all_episode_metrics, agent_names)


def _average_metrics(episode_metrics: list, agent_names: list) -> dict:
    """Average metrics across multiple episodes."""
    avg = {}
    for name in agent_names:
        avg[name] = {}
        keys = episode_metrics[0][name].keys()
        for key in keys:
            avg[name][key] = float(
                np.mean([m[name][key] for m in episode_metrics])
            )
            avg[name][f"{key}_std"] = float(
                np.std([m[name][key] for m in episode_metrics])
            )

    avg["total_system_cost"] = float(
        np.mean([m["total_system_cost"] for m in episode_metrics])
    )
    avg["total_system_cost_std"] = float(
        np.std([m["total_system_cost"] for m in episode_metrics])
    )
    avg["customer_demand_variance"] = float(
        np.mean([m["customer_demand_variance"] for m in episode_metrics])
    )
    return avg


def compare_policies(
    marl_metrics: dict,
    baseline_metrics: dict,
    agent_names: list = None,
) -> dict:
    """
    Generate a comparison table between MARL and baseline.
    Outputs the numbers for your paper's results table.

    Args:
        marl_metrics:     Output from evaluate_agents()
        baseline_metrics: Output from baselines.order_up_to.run_baseline()
        agent_names:      List of echelon names

    Returns:
        Comparison dict with absolute and relative improvements
    """
    if agent_names is None:
        agent_names = ENV_CONFIG["agent_names"]

    comparison = {}
    key_metrics = [
        ("total_cost", "Total Cost", "lower"),
        ("order_variance", "Order Variance", "lower"),
        ("variance_ratio", "Variance Ratio (VR)", "lower"),
        ("service_level", "Service Level", "higher"),
        ("mean_inventory", "Mean Inventory", "neutral"),
        ("mean_backlog", "Mean Backlog", "lower"),
    ]

    for name in agent_names:
        comparison[name] = {}
        for key, label, direction in key_metrics:
            marl_val = marl_metrics[name].get(key, 0)
            base_val = baseline_metrics[name].get(key, 0)

            if base_val != 0:
                rel_change = (marl_val - base_val) / abs(base_val) * 100
            else:
                rel_change = 0.0

            comparison[name][key] = {
                "label": label,
                "baseline": base_val,
                "marl": marl_val,
                "relative_change_pct": rel_change,
                "improved": (
                    (rel_change < 0 if direction == "lower" else rel_change > 0)
                    if direction != "neutral" else None
                ),
            }

    # System-level
    base_sys = baseline_metrics.get("total_system_cost", 0)
    marl_sys = marl_metrics.get("total_system_cost", 0)
    comparison["system"] = {
        "total_cost": {
            "label": "Total System Cost",
            "baseline": base_sys,
            "marl": marl_sys,
            "relative_change_pct": (marl_sys - base_sys) / abs(base_sys) * 100 if base_sys else 0,
        }
    }

    return comparison


def print_paper_table(comparison: dict, agent_names: list = None):
    """
    Print a formatted table suitable for copying into a paper.
    """
    if agent_names is None:
        agent_names = ENV_CONFIG["agent_names"]

    print("\n" + "=" * 80)
    print("  RESULTS TABLE — MARL vs Order-Up-To Baseline")
    print("=" * 80)
    print(f"{'Metric':<25} {'Agent':<15} {'Baseline':>12} {'MARL':>12} {'Δ%':>10}")
    print("-" * 80)

    key_metrics = [
        "total_cost", "order_variance", "variance_ratio", "service_level"
    ]

    for key in key_metrics:
        for name in agent_names:
            if key in comparison.get(name, {}):
                c = comparison[name][key]
                improved = "✓" if c.get("improved") else ("✗" if c.get("improved") is False else "")
                delta_str = f"{c['relative_change_pct']:+.1f}% {improved}"
                print(f"  {c['label']:<23} {name:<15} "
                      f"{c['baseline']:>12.3f} {c['marl']:>12.3f} {delta_str:>10}")
        print("-" * 80)

    sys_c = comparison.get("system", {}).get("total_cost", {})
    if sys_c:
        print(f"\n  SYSTEM TOTAL COST: Baseline={sys_c['baseline']:.1f} | "
              f"MARL={sys_c['marl']:.1f} | "
              f"Δ={sys_c['relative_change_pct']:+.1f}%")
    print("=" * 80)


def compute_bullwhip_amplification(metrics: dict, agent_names: list = None) -> List[float]:
    """
    Compute bullwhip amplification ratio across the supply chain.
    VR should increase as we move upstream — this confirms bullwhip.
    MARL should reduce this amplification.
    """
    if agent_names is None:
        agent_names = ENV_CONFIG["agent_names"]
    return [metrics[name]["variance_ratio"] for name in agent_names]


def save_metrics(metrics: dict, path: str):
    """Save metrics to JSON for later analysis."""
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved → {path}")


def load_metrics(path: str) -> dict:
    """Load previously saved metrics."""
    with open(path, "r") as f:
        return json.load(f)
