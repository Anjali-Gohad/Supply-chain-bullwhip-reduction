"""
train_multi_agent.py — Training loop for 4 independent RPPO agents.

Each agent trains independently (decentralized execution + decentralized learning).
No shared gradients, no shared parameters, no communication.

Usage:
    python -m training.train_multi_agent
    python -m training.train_multi_agent --episodes 500 --alpha 0.5
"""

import os
import sys
import argparse
import numpy as np
import torch
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from env.beer_game_env import BeerGameEnv
from env.configs import ENV_CONFIG, TRAIN_CONFIG
from agents.rppo_agent import RPPOAgent


def train(
    n_episodes: int = 500,
    alpha: float = 0.5,
    seed: int = 42,
    demand_mode: str = "stationary",
    save_dir: str = "results",
    verbose: bool = True,
):
    """
    Full multi-agent training run.

    Args:
        n_episodes:   Number of training episodes (each = 1000 timesteps)
        alpha:        Bullwhip aversion penalty weight (key hyperparameter)
        seed:         Random seed for reproducibility
        demand_mode:  'stationary' | 'nonstationary' | 'shock'
        save_dir:     Directory to save models and logs
        verbose:      Print progress every N episodes

    Returns:
        agents: list of trained RPPOAgent objects
        all_metrics: list of metric dicts, one per episode
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Override alpha in config
    cfg = dict(ENV_CONFIG)
    cfg["alpha"] = alpha

    # Build environment
    env = BeerGameEnv(config=cfg, demand_mode=demand_mode)

    # Build one agent per echelon
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    obs_dim = cfg["obs_dim"]
    action_dim = cfg["max_order"] + 1  # 30 discrete actions

    agents = [
        RPPOAgent(
            agent_id=i,
            obs_dim=obs_dim,
            action_dim=action_dim,
            config=TRAIN_CONFIG,
            device=device,
        )
        for i in range(cfg["n_agents"])
    ]
    agent_names = cfg["agent_names"]

    # Logging
    all_metrics = []
    episode_returns = [[] for _ in range(cfg["n_agents"])]
    system_costs = []

    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, "training_log.json")

    print(f"\n{'='*60}")
    print(f"  Beer Game MARL Training")
    print(f"  Episodes: {n_episodes} | Alpha: {alpha} | Demand: {demand_mode}")
    print(f"  Agents: {agent_names}")
    print(f"{'='*60}\n")

    for episode in range(n_episodes):
        # ── Reset ─────────────────────────────────────────────────────
        observations, _ = env.reset(seed=seed + episode)
        for agent in agents:
            agent.reset_lstm()
            agent.buffer.reset()

        episode_reward_totals = [0.0] * cfg["n_agents"]

        # ── Rollout ───────────────────────────────────────────────────
        for t in range(cfg["episode_length"]):
            # Each agent independently selects an action
            actions = {}
            log_probs = {}
            values = {}

            for i, agent in enumerate(agents):
                action, log_prob, value = agent.select_action(observations[i])
                actions[i] = action
                log_probs[i] = log_prob
                values[i] = value

            # Environment step
            next_obs, rewards, terminated, truncated, infos = env.step(actions)

            done = terminated[0]  # All agents terminate together

            # Store transitions
            for i, agent in enumerate(agents):
                agent.store_transition(
                    obs=observations[i],
                    action=actions[i],
                    log_prob=log_probs[i],
                    reward=rewards[i],
                    value=values[i],
                    done=float(done),
                )
                episode_reward_totals[i] += rewards[i]

            observations = next_obs

            if done:
                break

        # ── PPO Update (each agent updates independently) ─────────────
        update_stats = []
        for agent in agents:
            stats = agent.update(n_epochs=4)
            update_stats.append(stats)

        # ── Metrics ───────────────────────────────────────────────────
        metrics = env.get_metrics()
        metrics["episode"] = episode
        metrics["alpha"] = alpha
        all_metrics.append(metrics)

        total_reward = sum(episode_reward_totals)
        system_cost = metrics["total_system_cost"]
        system_costs.append(system_cost)

        for i in range(cfg["n_agents"]):
            episode_returns[i].append(episode_reward_totals[i])

        # ── Logging ───────────────────────────────────────────────────
        if verbose and (episode % 50 == 0 or episode == n_episodes - 1):
            print(f"Episode {episode:4d}/{n_episodes} | "
                  f"System Cost: {system_cost:8.1f} | "
                  f"Total Reward: {total_reward:8.1f}")

            # Print per-agent variance ratios (bullwhip metric)
            vrs = [
                f"{name}: VR={metrics[name]['variance_ratio']:.3f}"
                for name in agent_names
            ]
            print(f"  Variance Ratios → " + " | ".join(vrs))

            policy_losses = [f"{s['policy_loss']:.4f}" for s in update_stats]
            print(f"  Policy Losses  → {' | '.join(policy_losses)}\n")

        # ── Curriculum: save checkpoint every 100 episodes ────────────
        if episode % 100 == 0:
            for i, agent in enumerate(agents):
                agent.save(os.path.join(save_dir, f"agent_{i}_ep{episode}.pt"))

    # ── Save final models ─────────────────────────────────────────────
    for i, agent in enumerate(agents):
        agent.save(os.path.join(save_dir, f"agent_{i}_final.pt"))
        print(f"Saved agent {i} ({agent_names[i]}) → {save_dir}/agent_{i}_final.pt")

    # Save metrics log
    with open(log_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nTraining log saved → {log_path}")

    # ── Final summary ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  TRAINING COMPLETE")
    print(f"  Final 50-episode avg system cost: "
          f"{np.mean(system_costs[-50:]):.1f}")
    print(f"{'='*60}")

    return agents, all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Beer Game MARL agents")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Bullwhip aversion penalty weight")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demand_mode", type=str, default="stationary",
                        choices=["stationary", "nonstationary", "shock"])
    parser.add_argument("--save_dir", type=str, default="results")
    args = parser.parse_args()

    train(
        n_episodes=args.episodes,
        alpha=args.alpha,
        seed=args.seed,
        demand_mode=args.demand_mode,
        save_dir=args.save_dir,
    )
