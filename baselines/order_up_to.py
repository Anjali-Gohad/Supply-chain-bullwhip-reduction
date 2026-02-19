"""
order_up_to.py — Base-Stock (Order-Up-To) Policy Baseline.

This is the standard operations research baseline for the Beer Game.
Each node maintains a target stock level S* and orders to replenish
back to that level every period.

This is the BASELINE your MARL agents must beat.
Run this first to:
1. Confirm bullwhip effect exists under rule-based policy
2. Establish cost & variance benchmarks
3. Validate environment correctness

Usage:
    python -m baselines.order_up_to
"""

import sys
import numpy as np
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from env.beer_game_env import BeerGameEnv
from env.configs import ENV_CONFIG


class OrderUpToPolicy:
    """
    Base-Stock Policy for one echelon.

    Decision rule:
        O_i(t) = max(0, S* - IP_i(t))

    where IP_i(t) = on-hand inventory + pipeline inventory - backlog
                  = inventory position

    S* (target stock level) is set heuristically as:
        S* = mean_demand * (lead_time + 1) + safety_stock
    """

    def __init__(self, target_stock: float, max_order: int = 29):
        self.target_stock = target_stock
        self.max_order = max_order

    def act(self, inventory: float, backlog: float, pipeline: float,
            demand: float) -> int:
        """Compute order quantity to reach target stock level."""
        # Inventory position = inventory - backlog + pipeline
        inventory_position = inventory - backlog + pipeline
        order = max(0.0, self.target_stock - inventory_position)
        return int(min(order, self.max_order))


def run_baseline(
    target_stocks: list = None,
    n_episodes: int = 5,
    demand_mode: str = "stationary",
    verbose: bool = True,
) -> dict:
    """
    Run Order-Up-To baseline and collect metrics.

    Args:
        target_stocks: Target S* for each agent [Retailer, Wholesaler,
                       Distributor, Manufacturer]. Default = 30 for all.
        n_episodes:    Number of episodes to average over.
        demand_mode:   Demand type.

    Returns:
        Averaged metrics dict across episodes.
    """
    cfg = dict(ENV_CONFIG)
    env = BeerGameEnv(config=cfg, demand_mode=demand_mode)

    # Default: conservative target stock (mean_demand=10, lead_time=2 → S*=30)
    if target_stocks is None:
        mean_demand = (cfg["demand_low"] + cfg["demand_high"]) / 2  # = 10
        lead = cfg["order_lead_time"]
        # S* = mean_demand * (lead_time + review_period) + safety_stock
        target_stocks = [mean_demand * (lead + 1) + 5] * cfg["n_agents"]  # = 35

    policies = [
        OrderUpToPolicy(target_stock=s, max_order=cfg["max_order"])
        for s in target_stocks
    ]

    all_episode_metrics = []

    for ep in range(n_episodes):
        observations, _ = env.reset(seed=ep)

        for t in range(cfg["episode_length"]):
            actions = {}
            for i, (policy, node) in enumerate(zip(policies, env.nodes)):
                action = policy.act(
                    inventory=node.inventory,
                    backlog=node.backlog,
                    pipeline=node.get_pipeline_inventory(),
                    demand=node.demand_history[-1] if len(node.demand_history) > 0 else 10,
                )
                actions[i] = action

            observations, rewards, terminated, truncated, infos = env.step(actions)
            if terminated[0]:
                break

        metrics = env.get_metrics()
        all_episode_metrics.append(metrics)

    # Average across episodes
    avg_metrics = {}
    agent_names = cfg["agent_names"]

    for name in agent_names:
        avg_metrics[name] = {}
        keys = all_episode_metrics[0][name].keys()
        for key in keys:
            avg_metrics[name][key] = float(np.mean([m[name][key] for m in all_episode_metrics]))

    avg_metrics["total_system_cost"] = float(
        np.mean([m["total_system_cost"] for m in all_episode_metrics])
    )
    avg_metrics["customer_demand_variance"] = float(
        np.mean([m["customer_demand_variance"] for m in all_episode_metrics])
    )

    if verbose:
        print(f"\n{'='*60}")
        print(f"  ORDER-UP-TO BASELINE RESULTS ({demand_mode})")
        print(f"  Target Stocks: {target_stocks}")
        print(f"{'='*60}")
        print(f"  Total System Cost (avg): {avg_metrics['total_system_cost']:.1f}")
        print(f"  Customer Demand Var:     {avg_metrics['customer_demand_variance']:.4f}\n")

        for name in agent_names:
            m = avg_metrics[name]
            print(f"  [{name}]")
            print(f"    Total Cost:     {m['total_cost']:.1f}")
            print(f"    Order Variance: {m['order_variance']:.4f}")
            print(f"    Variance Ratio: {m['variance_ratio']:.4f}  ← Bullwhip metric")
            print(f"    Service Level:  {m['service_level']:.3f}")
            print(f"    Mean Inventory: {m['mean_inventory']:.2f}")
            print(f"    Mean Backlog:   {m['mean_backlog']:.2f}")
            print()

        # Check bullwhip amplification across echelons
        vrs = [avg_metrics[n]["variance_ratio"] for n in agent_names]
        print(f"  Variance Ratio progression (should increase upstream):")
        for name, vr in zip(agent_names, vrs):
            bar = "█" * int(vr * 5)
            print(f"    {name:15s}: VR={vr:.3f}  {bar}")
        print()

    return avg_metrics


if __name__ == "__main__":
    print("Running Order-Up-To Baseline (validates bullwhip exists)...")
    metrics = run_baseline(n_episodes=5, demand_mode="stationary")

    # Save for comparison against MARL
    import json, os
    os.makedirs("results", exist_ok=True)
    with open("results/baseline_order_up_to.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Baseline saved → results/baseline_order_up_to.json")
