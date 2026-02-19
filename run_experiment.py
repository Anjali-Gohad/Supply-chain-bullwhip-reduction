"""
run_experiment.py — One-click full experiment runner.

Runs the complete pipeline:
  1. Baseline (Order-Up-To) evaluation
  2. MARL training (RPPO agents)
  3. MARL evaluation
  4. Comparison table
  5. All paper figures

Usage:
    python run_experiment.py                    # Quick run (100 episodes)
    python run_experiment.py --episodes 500     # Full paper run
    python run_experiment.py --alpha 0.0        # Test without bullwhip penalty
    python run_experiment.py --alpha 1.0        # Strong bullwhip suppression
    python run_experiment.py --stress_test      # Also run demand shock test
"""

import sys
import argparse
import json
import os
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from env.beer_game_env import BeerGameEnv
from env.configs import ENV_CONFIG, TRAIN_CONFIG
from baselines.order_up_to import run_baseline
from training.train_multi_agent import train
from evaluation.metrics import evaluate_agents, compare_policies, print_paper_table, save_metrics
from evaluation.plots import plot_all


def run_full_experiment(
    episodes: int = 100,
    alpha: float = 0.5,
    seed: int = 42,
    stress_test: bool = False,
    output_dir: str = "results",
):
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "█" * 65)
    print("█  BEER GAME MARL — FULL EXPERIMENT PIPELINE")
    print("█" * 65)
    print(f"\n  Episodes: {episodes} | Alpha: {alpha} | Seed: {seed}")
    print(f"  Output:   {output_dir}/\n")

    # ── STEP 1: Baseline ──────────────────────────────────────────────
    print("\n[STEP 1/4] Running Order-Up-To Baseline...")
    baseline_metrics = run_baseline(n_episodes=5, demand_mode="stationary")
    save_metrics(baseline_metrics, f"{output_dir}/baseline_metrics.json")

    # ── STEP 2: Train MARL ────────────────────────────────────────────
    print("\n[STEP 2/4] Training MARL Agents...")
    agents, training_log = train(
        n_episodes=episodes,
        alpha=alpha,
        seed=seed,
        demand_mode="stationary",
        save_dir=output_dir,
        verbose=True,
    )

    # ── STEP 3: Evaluate MARL ─────────────────────────────────────────
    print("\n[STEP 3/4] Evaluating trained MARL agents...")
    cfg = dict(ENV_CONFIG)
    cfg["alpha"] = alpha
    eval_env = BeerGameEnv(config=cfg, demand_mode="stationary")
    marl_metrics = evaluate_agents(agents, eval_env, n_episodes=10, seed_offset=9999)
    save_metrics(marl_metrics, f"{output_dir}/marl_metrics.json")

    # ── STEP 4: Compare & Plot ────────────────────────────────────────
    print("\n[STEP 4/4] Generating comparison table and paper figures...")
    agent_names = cfg["agent_names"]
    comparison = compare_policies(marl_metrics, baseline_metrics, agent_names)
    print_paper_table(comparison, agent_names)

    # Get a full env history for plotting
    eval_env.reset(seed=8888)
    for agent in agents:
        agent.reset_lstm()
    import torch
    obs, _ = eval_env.reset(seed=8888)
    for _ in range(cfg["episode_length"]):
        actions = {}
        for i, agent in enumerate(agents):
            with torch.no_grad():
                action, _, _ = agent.select_action(obs[i])
            actions[i] = action
        obs, _, terminated, _, _ = eval_env.step(actions)
        if terminated[0]:
            break

    plot_all(
        env_history=eval_env.history,
        marl_metrics=marl_metrics,
        baseline_metrics=baseline_metrics,
        training_log=training_log,
        output_dir=output_dir,
        policy_label="MARL",
    )

    # Also plot baseline env history
    from baselines.order_up_to import OrderUpToPolicy
    baseline_env = BeerGameEnv(config=cfg, demand_mode="stationary")
    baseline_env.reset(seed=7777)
    mean_d = (cfg["demand_low"] + cfg["demand_high"]) / 2
    lead = cfg["order_lead_time"]
    target_stocks = [mean_d * (lead + 1) + 5] * 4
    policies = [OrderUpToPolicy(s) for s in target_stocks]
    obs, _ = baseline_env.reset(seed=7777)
    for _ in range(cfg["episode_length"]):
        actions = {i: policies[i].act(
            baseline_env.nodes[i].inventory,
            baseline_env.nodes[i].backlog,
            baseline_env.nodes[i].get_pipeline_inventory(),
            baseline_env.nodes[i].demand_history[-1],
        ) for i in range(4)}
        obs, _, terminated, _, _ = baseline_env.step(actions)
        if terminated[0]:
            break

    from evaluation.plots import plot_bullwhip_effect
    plot_bullwhip_effect(baseline_env.history,
                          f"{output_dir}/fig1_bullwhip_Baseline.png",
                          title_suffix="(Order-Up-To Baseline)")

    # ── STRESS TEST (optional) ────────────────────────────────────────
    if stress_test:
        print("\n[BONUS] Running Stress Test (demand shock)...")
        shock_env = BeerGameEnv(
            config=cfg, demand_mode="shock",
            demand_shock_period=300, demand_shock_value=28
        )
        shock_metrics = evaluate_agents(agents, shock_env, n_episodes=5, seed_offset=5555)
        save_metrics(shock_metrics, f"{output_dir}/stress_test_metrics.json")
        print("Stress test metrics saved.")

    # ── Summary ───────────────────────────────────────────────────────
    print("\n" + "█" * 65)
    print("█  EXPERIMENT COMPLETE")
    print("█" * 65)
    print(f"\n  Key results:")
    print(f"  Baseline system cost:  {baseline_metrics['total_system_cost']:.1f}")
    print(f"  MARL system cost:      {marl_metrics['total_system_cost']:.1f}")
    improvement = (baseline_metrics["total_system_cost"] - marl_metrics["total_system_cost"])
    pct = improvement / baseline_metrics["total_system_cost"] * 100
    print(f"  Cost reduction:        {improvement:.1f}  ({pct:+.1f}%)")
    print(f"\n  Variance Ratios (Bullwhip):")
    for name in agent_names:
        b_vr = baseline_metrics[name]["variance_ratio"]
        m_vr = marl_metrics[name]["variance_ratio"]
        arrow = "↓" if m_vr < b_vr else "↑"
        print(f"    {name:<15}: Baseline={b_vr:.3f}  MARL={m_vr:.3f}  {arrow}")
    print(f"\n  All results saved to: {output_dir}/")
    print(f"  Paper figures:        {output_dir}/fig*.png\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100,
                        help="Training episodes (use 500+ for paper)")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Bullwhip aversion weight (0=no penalty, 1=strong)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stress_test", action="store_true",
                        help="Also run demand shock stress test")
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    run_full_experiment(
        episodes=args.episodes,
        alpha=args.alpha,
        seed=args.seed,
        stress_test=args.stress_test,
        output_dir=args.output_dir,
    )
