"""
beer_game_env.py — Multi-Agent Beer Game Environment (Gym-style).

4-echelon supply chain:
  Agent 0: Retailer      (faces customer demand)
  Agent 1: Wholesaler
  Agent 2: Distributor
  Agent 3: Manufacturer  (produces goods)

Compatible with standard Gym API + multi-agent extension.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from collections import deque
from typing import Dict, List, Tuple, Optional

from env.dynamics import SupplyChainNode
from env.configs import ENV_CONFIG


class BeerGameEnv(gym.Env):
    """
    Decentralized Multi-Agent Beer Game Environment.

    Key properties:
    - Partial observability: each agent sees only local state
    - No inter-agent communication
    - Coordination emerges solely through the order stream
    - 2-period lead times for both orders and shipments
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: dict = None, demand_mode: str = "stationary",
                 demand_shock_period: int = None, demand_shock_value: float = None):
        super().__init__()
        self.cfg = config or ENV_CONFIG
        self.n_agents = self.cfg["n_agents"]
        self.episode_length = self.cfg["episode_length"]
        self.max_order = self.cfg["max_order"]
        self.alpha = self.cfg["alpha"]
        self.lead_time = self.cfg["order_lead_time"]

        # Demand mode: 'stationary', 'nonstationary', 'shock'
        self.demand_mode = demand_mode
        self.demand_shock_period = demand_shock_period
        self.demand_shock_value = demand_shock_value

        # --- Spaces ---
        obs_dim = self.cfg["obs_dim"]
        self.observation_space = spaces.Box(
            low=-500.0, high=500.0, shape=(obs_dim,), dtype=np.float32
        )
        # Discrete order quantity O ∈ {0, 1, ..., max_order}
        self.action_space = spaces.Discrete(self.max_order + 1)

        # Multi-agent spaces (one per agent)
        self.observation_spaces = {
            i: self.observation_space for i in range(self.n_agents)
        }
        self.action_spaces = {
            i: self.action_space for i in range(self.n_agents)
        }

        # Initialize nodes (will be fully reset in reset())
        self._build_nodes()
        self.t = 0
        self.done = False

        # Logging buffers (for metrics & plots)
        self.history = {
            "demands": [],          # customer demand each period
            "orders": [[] for _ in range(self.n_agents)],
            "inventories": [[] for _ in range(self.n_agents)],
            "backlogs": [[] for _ in range(self.n_agents)],
            "rewards": [[] for _ in range(self.n_agents)],
            "costs": [[] for _ in range(self.n_agents)],
        }

    def _build_nodes(self):
        """Instantiate one SupplyChainNode per agent."""
        self.nodes: List[SupplyChainNode] = []
        for i in range(self.n_agents):
            node = SupplyChainNode(
                node_id=i,
                holding_cost=self.cfg["holding_costs"][i],
                backlog_cost=self.cfg["backlog_costs"][i],
                lead_time=self.lead_time,
                init_inventory=self.cfg["init_inventory"],
                init_pipeline=self.cfg["init_pipeline"],
            )
            self.nodes.append(node)

    def _sample_demand(self) -> float:
        """Sample customer demand for this period."""
        if self.demand_mode == "stationary":
            return float(np.random.randint(
                self.cfg["demand_low"], self.cfg["demand_high"] + 1
            ))
        elif self.demand_mode == "nonstationary":
            # Sinusoidal trend — good for stress testing
            base = (self.cfg["demand_low"] + self.cfg["demand_high"]) / 2
            amp = (self.cfg["demand_high"] - self.cfg["demand_low"]) / 2
            trend = base + amp * np.sin(2 * np.pi * self.t / 50)
            noise = np.random.normal(0, 1.0)
            return float(np.clip(trend + noise,
                                  self.cfg["demand_low"], self.cfg["demand_high"] + 4))
        elif self.demand_mode == "shock":
            # Sudden demand spike at a given period
            if self.demand_shock_period and self.t == self.demand_shock_period:
                return float(self.demand_shock_value or 25)
            return float(np.random.randint(
                self.cfg["demand_low"], self.cfg["demand_high"] + 1
            ))
        else:
            raise ValueError(f"Unknown demand_mode: {self.demand_mode}")

    def reset(self, seed: int = None, options: dict = None):
        """Reset environment to initial state. Returns (observations, infos)."""
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        self.t = 0
        self.done = False

        # Reset all nodes
        for node in self.nodes:
            node.reset(self.cfg["init_inventory"], self.cfg["init_pipeline"])

        # Clear history
        self.history = {
            "demands": [],
            "orders": [[] for _ in range(self.n_agents)],
            "inventories": [[] for _ in range(self.n_agents)],
            "backlogs": [[] for _ in range(self.n_agents)],
            "rewards": [[] for _ in range(self.n_agents)],
            "costs": [[] for _ in range(self.n_agents)],
        }

        observations = {i: self.nodes[i].get_observation() for i in range(self.n_agents)}
        infos = {i: {} for i in range(self.n_agents)}
        return observations, infos

    def step(self, actions: Dict[int, int]) -> Tuple[dict, dict, dict, dict, dict]:
        """
        Execute one timestep of the Beer Game.

        Args:
            actions: dict mapping agent_id → order_quantity (int)

        Returns:
            observations, rewards, terminated, truncated, infos
        """
        assert not self.done, "Environment is done. Call reset()."

        # ── Step 1: Sample customer demand ────────────────────────────────
        customer_demand = self._sample_demand()
        self.history["demands"].append(customer_demand)

        # ── Step 2: Receive shipments (pipelines advance) ──────────────────
        # Each node pulls from its shipment pipeline
        for node in self.nodes:
            node.receive_shipment()

        # ── Step 3: Fulfill demand (downstream → upstream) ────────────────
        # Retailer faces customer demand; each upstream node faces
        # the order placed by the node directly downstream.
        # We use LAST PERIOD'S orders as demand for upstream nodes,
        # because orders are what propagate upstream.
        # Note: current_demand[i] = order placed by node i-1 this step
        # For retailer (i=0): demand = customer_demand
        # For others: demand = what downstream node ordered (actions[i-1])
        # IMPORTANT: actions = orders placed THIS period, so upstream nodes
        # fulfill the order demand arriving from pipeline (previous orders).
        # We use the arriving order from the order pipeline.

        # Compute what each node must fulfill (demand for each node)
        # For Retailer: customer demand
        # For others: the order that just "arrived" from downstream
        # (orders travel upstream with lead_time delay — for simplicity in
        # this standard Beer Game, orders are received instantly by upstream,
        # but shipments are delayed. This matches standard Beer Game rules.)
        node_demands = [customer_demand] + [
            float(actions[i - 1]) for i in range(1, self.n_agents)
        ]

        shipments = []
        for i, node in enumerate(self.nodes):
            # Update demand history for observation
            node.demand_history.append(node_demands[i])
            shipment = node.fulfill_demand(node_demands[i])
            shipments.append(shipment)

        # ── Step 4: Push shipments into downstream pipelines ──────────────
        # Retailer (node 0) ships to customer (no pipeline needed)
        # Node i ships to node i-1 (downstream)
        for i in range(1, self.n_agents):
            # Node i ships `shipments[i]` units to node i-1
            self.nodes[i - 1].push_to_shipment_pipeline(shipments[i])

        # Manufacturer (node 3) receives raw materials instantly (simplified)
        # In full model, manufacturer has production lead time too
        # Here we push its ordered qty directly into its own pipeline
        # to simulate 2-period manufacturing delay
        self.nodes[self.n_agents - 1].push_to_shipment_pipeline(
            float(actions[self.n_agents - 1])
        )

        # ── Step 5: Place orders (agents' actions) ─────────────────────────
        for i, node in enumerate(self.nodes):
            node.place_order(float(actions[i]))

        # ── Step 6: Compute rewards ────────────────────────────────────────
        rewards = {}
        costs = {}
        for i, node in enumerate(self.nodes):
            local_cost = node.compute_local_cost()
            demand_i = node_demands[i]
            order_i = float(actions[i])

            # Bullwhip aversion penalty
            bullwhip_penalty = self.alpha * abs(order_i - demand_i)

            reward = -(local_cost + bullwhip_penalty)
            rewards[i] = reward
            costs[i] = local_cost

        # ── Step 7: Record history ─────────────────────────────────────────
        for i, node in enumerate(self.nodes):
            self.history["orders"][i].append(float(actions[i]))
            self.history["inventories"][i].append(node.inventory)
            self.history["backlogs"][i].append(node.backlog)
            self.history["rewards"][i].append(rewards[i])
            self.history["costs"][i].append(costs[i])

        # ── Step 8: Advance time ───────────────────────────────────────────
        self.t += 1
        self.done = (self.t >= self.episode_length)

        terminated = {i: self.done for i in range(self.n_agents)}
        truncated = {i: False for i in range(self.n_agents)}
        observations = {i: self.nodes[i].get_observation() for i in range(self.n_agents)}
        infos = {
            i: {
                "cost": costs[i],
                "inventory": self.nodes[i].inventory,
                "backlog": self.nodes[i].backlog,
                "customer_demand": customer_demand,
            }
            for i in range(self.n_agents)
        }

        return observations, rewards, terminated, truncated, infos

    def get_metrics(self) -> dict:
        """
        Compute summary metrics over the episode.
        Call at the end of an episode.
        Returns dict with all metrics needed for paper evaluation.
        """
        customer_demand_var = np.var(self.history["demands"])
        metrics = {}

        for i in range(self.n_agents):
            name = self.cfg["agent_names"][i]
            orders = np.array(self.history["orders"][i])
            inventories = np.array(self.history["inventories"][i])
            backlogs = np.array(self.history["backlogs"][i])
            costs = np.array(self.history["costs"][i])

            order_var = np.var(orders)
            vr = order_var / customer_demand_var if customer_demand_var > 0 else 0

            # Service level: fraction of periods with zero backlog
            service_level = np.mean(backlogs == 0)

            metrics[name] = {
                "total_cost": float(np.sum(costs)),
                "mean_inventory": float(np.mean(inventories)),
                "inventory_variance": float(np.var(inventories)),
                "mean_backlog": float(np.mean(backlogs)),
                "order_variance": float(order_var),
                "variance_ratio": float(vr),       # KEY bullwhip metric
                "service_level": float(service_level),
                "mean_order": float(np.mean(orders)),
            }

        metrics["customer_demand_variance"] = float(customer_demand_var)
        metrics["total_system_cost"] = sum(
            metrics[self.cfg["agent_names"][i]]["total_cost"]
            for i in range(self.n_agents)
        )
        return metrics

    def render(self, mode="human"):
        """Simple text render for debugging."""
        print(f"\n--- Period {self.t} ---")
        for i, node in enumerate(self.nodes):
            name = self.cfg["agent_names"][i]
            print(f"  {name}: inv={node.inventory:.1f}, "
                  f"backlog={node.backlog:.1f}, "
                  f"pipeline={node.get_pipeline_inventory():.1f}")
