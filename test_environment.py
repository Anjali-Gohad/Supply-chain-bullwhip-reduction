"""
test_environment.py
────────────────────────────────────────────────────────────────
Self-contained Beer Game environment test.

This file has ZERO dependencies on the rest of the project.
Copy it anywhere and run it with just: python test_environment.py

What it does:
  1. Builds the Beer Game environment from scratch (inside this file)
  2. Generates a demand dataset (CSV) — or you can feed your own
  3. Runs the Order-Up-To policy on it
  4. Prints detailed results + saves plots

HOW TO FEED YOUR OWN DATA:
  - Your CSV needs 1 column:  customer_demand
  - One row per time period
  - Values should be positive numbers (units ordered per period)
  - Example: 8, 10, 12, 9, 11 ...

  Then change line ~330:
      demand = load_my_csv("your_file.csv")

Run options:
  python test_environment.py                 # full test (all 4 modes)
  python test_environment.py --mode uniform  # stationary demand only
  python test_environment.py --mode shock    # demand spike
  python test_environment.py --mode mydata   # use your own CSV
  python test_environment.py --plot          # save plots (needs matplotlib)
"""

import os
import csv
import sys
import math
import random
import argparse
import numpy as np
from collections import deque


# ════════════════════════════════════════════════════════════════
#  SECTION 1 — SUPPLY CHAIN NODE
#  Represents one echelon (Retailer / Wholesaler / etc.)
# ════════════════════════════════════════════════════════════════

class SupplyChainNode:
    """
    One node in the Beer Game supply chain.

    Tracks:
      - inventory  : units currently in stock
      - backlog    : unfilled orders from downstream
      - shipment_pipeline : units in transit from upstream supplier
    """

    def __init__(self, name, holding_cost, backlog_cost,
                 lead_time=2, init_inventory=12, init_pipeline=4):
        self.name = name
        self.holding_cost = holding_cost
        self.backlog_cost = backlog_cost
        self.lead_time = lead_time

        # Current state
        self.inventory = float(init_inventory)
        self.backlog   = 0.0

        # Pipeline queues (deque of fixed length = lead_time)
        # shipment_pipeline[0] = arriving NEXT period
        # shipment_pipeline[1] = arriving in 2 periods
        self.shipment_pipeline = deque(
            [float(init_pipeline)] * lead_time, maxlen=lead_time
        )

        self.last_order  = float(init_pipeline)
        self.total_cost  = 0.0

    # ── Physical flow methods ──────────────────────────────────

    def receive_shipment(self):
        """
        Pull the next shipment from the pipeline.
        Call this at the START of each period.
        """
        arriving = self.shipment_pipeline[0]   # peek at front
        self.inventory += arriving
        # The deque will shift left when we append a new value later

    def fulfill_demand(self, demand: float) -> float:
        """
        Try to fill `demand` units from inventory.
        Any shortfall becomes backlog.
        Returns how many units were actually shipped.
        """
        total_needed = demand + self.backlog       # include existing backlog
        shipped      = min(self.inventory, total_needed)
        self.inventory -= shipped
        self.backlog    = total_needed - shipped   # leftover = new backlog
        return shipped

    def receive_upstream_shipment(self, qty: float):
        """
        Called by the upstream neighbor: they're sending `qty` units
        which will arrive after lead_time periods.
        Appends to the pipeline queue.
        """
        self.shipment_pipeline.append(float(qty))

    def compute_period_cost(self) -> float:
        """
        Holding cost + backlog/penalty cost for this period.
        Adds to cumulative total_cost.
        """
        period_cost = (
            self.holding_cost * max(self.inventory, 0.0)
            + self.backlog_cost * self.backlog
        )
        self.total_cost += period_cost
        return period_cost

    # ── Utility ───────────────────────────────────────────────

    def pipeline_inventory(self) -> float:
        """Total units currently in transit."""
        return sum(self.shipment_pipeline)

    def inventory_position(self) -> float:
        """IP = on-hand inventory - backlog + pipeline (for ordering decisions)."""
        return self.inventory - self.backlog + self.pipeline_inventory()

    def reset(self, init_inventory=12, init_pipeline=4):
        self.inventory = float(init_inventory)
        self.backlog   = 0.0
        self.shipment_pipeline = deque(
            [float(init_pipeline)] * self.lead_time, maxlen=self.lead_time
        )
        self.last_order = float(init_pipeline)
        self.total_cost = 0.0


# ════════════════════════════════════════════════════════════════
#  SECTION 2 — BEER GAME ENVIRONMENT
# ════════════════════════════════════════════════════════════════

class BeerGameEnvironment:
    """
    4-echelon Beer Game simulation.

    Supply chain layout:
        [Manufacturer] → ships to → [Distributor]
        [Distributor]  → ships to → [Wholesaler]
        [Wholesaler]   → ships to → [Retailer]
        [Retailer]     → ships to → [Customer]

    Information / order flow (opposite direction):
        [Customer] → orders from → [Retailer]
        [Retailer] → orders from → [Wholesaler]
        ... etc.

    Key parameters you can change in __init__:
        lead_time      : how many periods for a shipment to arrive
        holding_costs  : cost per unit held in inventory per period
        backlog_costs  : penalty per unit of unfilled demand per period
        init_inventory : starting inventory at each node
        init_pipeline  : units already in transit at start
        max_order      : maximum order quantity per period (action limit)
    """

    # ── Node definitions ──────────────────────────────────────
    NODE_NAMES     = ["Retailer", "Wholesaler", "Distributor", "Manufacturer"]
    # Index 0 = Retailer (most downstream), 3 = Manufacturer (most upstream)

    # Costs from the proposal spec:
    #   Retailer holding=4, backlog=10
    #   Others   holding=2, backlog=4
    HOLDING_COSTS  = [4,  2,  2,  2]
    BACKLOG_COSTS  = [10, 4,  4,  4]

    LEAD_TIME      = 2     # periods for shipment to arrive
    MAX_ORDER      = 29    # max units any agent can order per period
    INIT_INVENTORY = 12    # starting inventory at each node
    INIT_PIPELINE  = 4     # units already in transit at start

    def __init__(self, demand_sequence=None):
        """
        Args:
            demand_sequence:
                A list or numpy array of customer demand values.
                One value per time period.

                ┌─────────────────────────────────────────────┐
                │  THIS IS HOW YOU FEED DATA INTO THE MODEL   │
                │                                             │
                │  If demand_sequence=None:                   │
                │    → demand is sampled randomly from        │
                │      Uniform[8, 12] each period             │
                │                                             │
                │  If demand_sequence=[10, 12, 8, 11, ...]:   │
                │    → environment uses YOUR values exactly   │
                │      period by period                       │
                └─────────────────────────────────────────────┘
        """
        self.demand_sequence = demand_sequence

        # Create the 4 nodes
        self.nodes = [
            SupplyChainNode(
                name          = self.NODE_NAMES[i],
                holding_cost  = self.HOLDING_COSTS[i],
                backlog_cost  = self.BACKLOG_COSTS[i],
                lead_time     = self.LEAD_TIME,
                init_inventory= self.INIT_INVENTORY,
                init_pipeline = self.INIT_PIPELINE,
            )
            for i in range(4)
        ]

        self.t = 0   # current time period

        # History — recorded every period, used for metrics and plots
        self.history = {
            "period"      : [],
            "demand"      : [],            # customer demand each period
            "orders"      : {n: [] for n in self.NODE_NAMES},
            "inventories" : {n: [] for n in self.NODE_NAMES},
            "backlogs"    : {n: [] for n in self.NODE_NAMES},
            "costs"       : {n: [] for n in self.NODE_NAMES},
            "shipments"   : {n: [] for n in self.NODE_NAMES},
        }

    # ── Main methods ──────────────────────────────────────────

    def reset(self):
        """Reset to initial conditions. Call before each episode."""
        for node in self.nodes:
            node.reset(self.INIT_INVENTORY, self.INIT_PIPELINE)
        self.t = 0
        self.history = {
            "period"      : [],
            "demand"      : [],
            "orders"      : {n: [] for n in self.NODE_NAMES},
            "inventories" : {n: [] for n in self.NODE_NAMES},
            "backlogs"    : {n: [] for n in self.NODE_NAMES},
            "costs"       : {n: [] for n in self.NODE_NAMES},
            "shipments"   : {n: [] for n in self.NODE_NAMES},
        }

    def get_customer_demand(self) -> float:
        """Get demand for the current period."""
        if self.demand_sequence is not None:
            # ← USE DATASET: pull value at current time index
            if self.t < len(self.demand_sequence):
                return float(self.demand_sequence[self.t])
            else:
                return float(self.demand_sequence[-1])   # repeat last value
        else:
            # ← RANDOM: sample from Uniform[8, 12]
            return float(np.random.randint(8, 13))

    def step(self, actions: dict):
        """
        Advance the simulation by one time period.

        Args:
            actions: dict {0: order_qty, 1: order_qty, 2: order_qty, 3: order_qty}
                     One integer order quantity per agent (0 to 29).
                     0 = Retailer, 1 = Wholesaler, 2 = Distributor, 3 = Manufacturer

        Returns:
            dict with period results (demand, costs, inventories, etc.)
        """

        # ── PHASE A: Customer demand arrives ──────────────────
        demand = self.get_customer_demand()

        # ── PHASE B: Shipments arrive at each node ────────────
        # Each node pulls the front of its shipment pipeline
        for node in self.nodes:
            node.receive_shipment()

        # ── PHASE C: Each node tries to fulfill its demand ────
        # What does each node need to supply?
        #   Node 0 (Retailer)    → supplies customer demand
        #   Node 1 (Wholesaler)  → supplies Retailer's order = actions[0]
        #   Node 2 (Distributor) → supplies Wholesaler's order = actions[1]
        #   Node 3 (Manufacturer)→ supplies Distributor's order = actions[2]
        #
        # IMPORTANT: In Beer Game, orders travel INSTANTLY upstream
        # but SHIPMENTS are delayed. So upstream nodes see the order
        # this period but can only ship after lead_time periods.

        fulfillment_demands = [demand] + [float(actions[i]) for i in range(3)]

        shipments = []
        for i, node in enumerate(self.nodes):
            shipped = node.fulfill_demand(fulfillment_demands[i])
            shipments.append(shipped)

        # ── PHASE D: Push shipments into downstream pipelines ─
        # Node i ships to node i-1 (downstream)
        # Example: Wholesaler (node 1) ships to Retailer (node 0)
        for i in range(1, 4):
            self.nodes[i - 1].receive_upstream_shipment(shipments[i])

        # Manufacturer replenishes itself with production
        # (its own order becomes production, arriving after lead_time)
        self.nodes[3].receive_upstream_shipment(float(actions[3]))

        # ── PHASE E: Record orders placed ─────────────────────
        for i in range(4):
            self.nodes[i].last_order = float(actions[i])

        # ── PHASE F: Compute costs ────────────────────────────
        costs = [node.compute_period_cost() for node in self.nodes]

        # ── PHASE G: Log everything ───────────────────────────
        self.history["period"].append(self.t)
        self.history["demand"].append(demand)
        for i, name in enumerate(self.NODE_NAMES):
            self.history["orders"][name].append(float(actions[i]))
            self.history["inventories"][name].append(self.nodes[i].inventory)
            self.history["backlogs"][name].append(self.nodes[i].backlog)
            self.history["costs"][name].append(costs[i])
            self.history["shipments"][name].append(shipments[i])

        self.t += 1

        return {
            "period"   : self.t,
            "demand"   : demand,
            "actions"  : actions,
            "shipments": shipments,
            "costs"    : costs,
            "inventories": [n.inventory for n in self.nodes],
            "backlogs" : [n.backlog    for n in self.nodes],
        }

    def get_node_state(self, node_idx: int) -> dict:
        """Get the current observable state for one agent."""
        node = self.nodes[node_idx]
        return {
            "inventory"        : node.inventory,
            "backlog"          : node.backlog,
            "pipeline"         : node.pipeline_inventory(),
            "inventory_position": node.inventory_position(),
        }

    def compute_metrics(self) -> dict:
        """
        Compute summary statistics for the full episode.
        Call this AFTER the episode is done.
        """
        demands = np.array(self.history["demand"])
        demand_var = float(np.var(demands)) if len(demands) > 1 else 1.0
        demand_mean = float(np.mean(demands))

        metrics = {"demand_mean": demand_mean, "demand_variance": demand_var}
        total_system_cost = 0.0

        for name in self.NODE_NAMES:
            orders = np.array(self.history["orders"][name])
            invs   = np.array(self.history["inventories"][name])
            bls    = np.array(self.history["backlogs"][name])
            costs  = np.array(self.history["costs"][name])

            order_var     = float(np.var(orders))
            variance_ratio = order_var / demand_var if demand_var > 0 else 0.0
            service_level  = float(np.mean(bls == 0.0))
            total_cost     = float(np.sum(costs))
            total_system_cost += total_cost

            metrics[name] = {
                "total_cost"        : total_cost,
                "mean_inventory"    : float(np.mean(invs)),
                "max_inventory"     : float(np.max(invs)),
                "mean_backlog"      : float(np.mean(bls)),
                "max_backlog"       : float(np.max(bls)),
                "order_variance"    : order_var,
                "inventory_variance": float(np.var(invs)),
                "variance_ratio"    : variance_ratio,   # KEY METRIC
                "service_level"     : service_level,
                "mean_order"        : float(np.mean(orders)),
            }

        metrics["total_system_cost"] = total_system_cost
        return metrics


# ════════════════════════════════════════════════════════════════
#  SECTION 3 — ORDER-UP-TO POLICY
# ════════════════════════════════════════════════════════════════

class OrderUpToPolicy:
    """
    Classic Base-Stock policy (Order-Up-To).

    Rule:  order = max(0,  S*  −  inventory_position)
    where  inventory_position = inventory − backlog + pipeline

    S* (target stock level) is set based on:
        S* = mean_demand × (lead_time + 1) + safety_stock
           = 10 × 3 + 5 = 35  (default)
    """

    def __init__(self, target_stock: float = 35.0, max_order: int = 29):
        self.target_stock = target_stock
        self.max_order    = max_order

    def decide(self, inventory: float, backlog: float, pipeline: float) -> int:
        """Compute order quantity."""
        ip    = inventory - backlog + pipeline
        order = max(0.0, self.target_stock - ip)
        return int(min(round(order), self.max_order))


# ════════════════════════════════════════════════════════════════
#  SECTION 4 — DEMAND DATASET TOOLS
#  Generate or load the CSV you feed into the environment
# ════════════════════════════════════════════════════════════════

def generate_demand_csv(
    filepath: str,
    n_periods: int = 1000,
    mode: str = "uniform",
    seed: int = 42,
) -> np.ndarray:
    """
    Generate a demand dataset and save as CSV.

    ┌──────────────────────────────────────────────────────────┐
    │  CSV FORMAT (this is all you need):                      │
    │                                                          │
    │  period,customer_demand                                  │
    │  0,10                                                    │
    │  1,8                                                     │
    │  2,12                                                     │
    │  3,9                                                     │
    │  ...                                                     │
    │                                                          │
    │  Column 1: period        — time step (0, 1, 2, ...)      │
    │  Column 2: customer_demand — units the customer orders   │
    │                                                          │
    │  Values should be:                                       │
    │    • Positive numbers                                    │
    │    • Reasonable range: 0 to 29 (max_order limit)         │
    │    • Typical range for Beer Game: 8 to 12               │
    └──────────────────────────────────────────────────────────┘

    Available modes:
        "uniform"   → Random integers from 8 to 12 (standard Beer Game)
        "constant"  → Always 10 (sanity check — should give zero backlog)
        "step"      → 10 for first half, 16 for second half (regime change)
        "seasonal"  → Sinusoidal wave between 6 and 14 (period=50 steps)
        "shock"     → Uniform[8,12] with a spike to 25 at step 300
        "ramp"      → Linearly grows from 8 to 18 over the episode
    """
    np.random.seed(seed)
    t = np.arange(n_periods)

    if mode == "uniform":
        demand = np.random.randint(8, 13, size=n_periods).astype(float)

    elif mode == "constant":
        demand = np.full(n_periods, 10.0)

    elif mode == "step":
        demand = np.where(t < n_periods // 2, 10.0, 16.0)
        demand = demand + np.random.normal(0, 0.3, n_periods)
        demand = np.clip(demand, 1, 29)

    elif mode == "seasonal":
        base   = 10.0
        amp    = 4.0
        period = 50
        demand = base + amp * np.sin(2 * np.pi * t / period)
        demand = demand + np.random.normal(0, 0.5, n_periods)
        demand = np.clip(demand, 1, 29)

    elif mode == "shock":
        demand = np.random.randint(8, 13, size=n_periods).astype(float)
        demand[300:315] = 25   # demand spike for 15 periods

    elif mode == "ramp":
        demand = np.linspace(8, 18, n_periods)
        demand = demand + np.random.normal(0, 0.5, n_periods)
        demand = np.clip(demand, 1, 29)

    else:
        raise ValueError(f"Unknown mode '{mode}'. "
                         f"Choose: uniform, constant, step, seasonal, shock, ramp")

    # Save CSV
    os.makedirs(".", exist_ok=True)
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["period", "customer_demand"])
        for i, d in enumerate(demand):
            writer.writerow([i, round(float(d), 4)])

    print(f"  ✓ Saved {n_periods} periods → {filepath}")
    print(f"    Mean={np.mean(demand):.2f}  Std={np.std(demand):.2f}  "
          f"Min={np.min(demand):.1f}  Max={np.max(demand):.1f}")
    return demand


def load_demand_csv(filepath: str, column: str = "customer_demand") -> np.ndarray:
    """
    Load demand from any CSV file.

    YOUR CSV FILE NEEDS:
        • At least one column named  'customer_demand'  (or change the column arg)
        • One row per time period
        • Numeric values (integers or decimals are both fine)

    Example CSV content:
        period,customer_demand
        0,10
        1,8
        2,12
        3,9

    If you have a different column name, pass it as:
        load_demand_csv("myfile.csv", column="demand")
        load_demand_csv("myfile.csv", column="units_ordered")
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"CSV not found: {filepath}")

    values = []
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)

        # Check the column exists
        first_row = None
        for row in reader:
            if first_row is None:
                first_row = row
                available = list(row.keys())
                if column not in available:
                    raise ValueError(
                        f"Column '{column}' not found in CSV.\n"
                        f"Available columns: {available}\n"
                        f"Fix: load_demand_csv('{filepath}', column='{available[0]}')"
                    )
            values.append(float(row[column]))

    arr = np.array(values)
    print(f"  ✓ Loaded {len(arr)} periods from '{filepath}' (column='{column}')")
    print(f"    Mean={np.mean(arr):.2f}  Std={np.std(arr):.2f}  "
          f"Min={np.min(arr):.1f}  Max={np.max(arr):.1f}")
    return arr


# ════════════════════════════════════════════════════════════════
#  SECTION 5 — RUNNER
#  Runs one full episode and prints results
# ════════════════════════════════════════════════════════════════

def run_episode(
    demand_sequence,
    label: str,
    target_stocks: list = None,
    verbose: bool = True,
) -> dict:
    """
    Run one full Beer Game episode with Order-Up-To policy.

    Args:
        demand_sequence: numpy array of demand values (one per period)
        label:           name for this test (printed in output)
        target_stocks:   [S* for Retailer, Wholesaler, Distributor, Manufacturer]
                         Default is 35 for all nodes.
        verbose:         whether to print step-by-step + final results

    Returns:
        dict with 'metrics' and 'history' keys
    """
    if target_stocks is None:
        target_stocks = [35, 35, 35, 35]

    policies = [OrderUpToPolicy(s) for s in target_stocks]
    env = BeerGameEnvironment(demand_sequence=demand_sequence)
    env.reset()

    n_steps = len(demand_sequence)

    if verbose:
        print(f"\n{'─' * 60}")
        print(f"  RUNNING: {label}")
        print(f"  Periods: {n_steps}  |  Target Stocks: {target_stocks}")
        print(f"{'─' * 60}")
        print(f"  {'t':>4}  {'Demand':>7}  {'R_ord':>6}  {'W_ord':>6}  "
              f"{'D_ord':>6}  {'M_ord':>6}  "
              f"{'R_inv':>6}  {'R_bl':>5}")
        print(f"  {'-' * 58}")

    for t in range(n_steps):
        # Each policy looks at its local node state and decides order
        actions = {
            i: policies[i].decide(
                inventory = env.nodes[i].inventory,
                backlog   = env.nodes[i].backlog,
                pipeline  = env.nodes[i].pipeline_inventory(),
            )
            for i in range(4)
        }

        result = env.step(actions)

        # Print first 8 steps, then every 100, then last 3
        if verbose:
            if t < 8 or t % 100 == 0 or t >= n_steps - 3:
                r = env.nodes[0]
                print(f"  {t+1:>4}  {result['demand']:>7.1f}  "
                      f"{actions[0]:>6}  {actions[1]:>6}  "
                      f"{actions[2]:>6}  {actions[3]:>6}  "
                      f"{r.inventory:>6.1f}  {r.backlog:>5.1f}")
            elif t == 8:
                print(f"  {'...' :>4}  (continuing for {n_steps - 11} more periods)")

    # Compute and display metrics
    metrics = env.compute_metrics()

    if verbose:
        print(f"\n  {'─' * 58}")
        print(f"  RESULTS FOR: {label}")
        print(f"  {'─' * 58}")
        print(f"  Customer demand  →  Mean: {metrics['demand_mean']:.2f}   "
              f"Variance: {metrics['demand_variance']:.4f}")
        print(f"  Total System Cost: {metrics['total_system_cost']:>10.1f}")
        print()
        print(f"  {'Node':<14} {'Cost':>9} {'AvgInv':>7} {'AvgBL':>7} "
              f"{'OrdVar':>8} {'VarRatio':>9} {'Service':>8}")
        print(f"  {'-' * 58}")

        for name in BeerGameEnvironment.NODE_NAMES:
            m = metrics[name]
            vr = m["variance_ratio"]
            flag = ""
            if   vr > 4.0: flag = " ▲▲ SEVERE BULLWHIP"
            elif vr > 2.0: flag = " ▲  BULLWHIP"
            elif vr > 1.0: flag = " △  mild amplification"
            print(f"  {name:<14} {m['total_cost']:>9.1f} "
                  f"{m['mean_inventory']:>7.2f} {m['mean_backlog']:>7.2f} "
                  f"{m['order_variance']:>8.4f} {vr:>9.4f}  "
                  f"{m['service_level']:>7.1%}{flag}")

        # Bullwhip chain visualisation
        print()
        print(f"  Variance Ratio chain (bullwhip = values increase left→right):")
        vrs = [metrics[n]["variance_ratio"] for n in BeerGameEnvironment.NODE_NAMES]
        for name, vr in zip(BeerGameEnvironment.NODE_NAMES, vrs):
            bar_len = min(int(vr * 6), 36)
            bar = "█" * bar_len
            print(f"    {name:<14}: VR={vr:6.3f}  {bar}")
        print()

    return {"metrics": metrics, "history": env.history}


# ════════════════════════════════════════════════════════════════
#  SECTION 6 — PLOTS
# ════════════════════════════════════════════════════════════════

def make_plots(history: dict, metrics: dict, title: str, save_path: str):
    """
    Generate a 4-panel plot and save as PNG.
    Only runs if matplotlib is installed.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names  = BeerGameEnvironment.NODE_NAMES
        colors = ["#1565C0", "#E65100", "#2E7D32", "#6A1B9A"]
        demands = np.array(history["demand"])
        T = len(demands)
        t = np.arange(T)

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

        # ── Panel 1: Orders vs Customer Demand ────────────────
        ax = axes[0, 0]
        ax.plot(t, demands, color="gray", lw=2, ls="--",
                label="Customer Demand", alpha=0.9, zorder=5)
        for name, color in zip(names, colors):
            ax.plot(t, history["orders"][name], color=color,
                    lw=1.2, label=name, alpha=0.75)
        ax.set_title("Orders per Echelon vs Customer Demand\n"
                     "(Bullwhip = upstream orders are more volatile)")
        ax.set_ylabel("Units ordered per period")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # ── Panel 2: Inventory Levels ─────────────────────────
        ax = axes[0, 1]
        for name, color in zip(names, colors):
            ax.plot(t, history["inventories"][name],
                    color=color, lw=1.3, label=name, alpha=0.8)
        ax.axhline(0, color="black", lw=1, ls="--", alpha=0.5)
        ax.set_title("Inventory Levels Over Time")
        ax.set_ylabel("Units in stock")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # ── Panel 3: Backlogs ─────────────────────────────────
        ax = axes[1, 0]
        for name, color in zip(names, colors):
            bl = history["backlogs"][name]
            ax.fill_between(t, 0, bl, color=color, alpha=0.35, label=name)
            ax.plot(t, bl, color=color, lw=1.0, alpha=0.7)
        ax.set_title("Backlogs (Unfilled Orders)\n"
                     "(Should be near zero for a well-run chain)")
        ax.set_ylabel("Unfilled units")
        ax.set_xlabel("Time Period")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # ── Panel 4: Variance Ratio Bar Chart ─────────────────
        ax = axes[1, 1]
        vrs = [metrics[n]["variance_ratio"] for n in names]
        bars = ax.bar(names, vrs, color=colors, alpha=0.8,
                      edgecolor="black", linewidth=0.8)
        ax.axhline(1.0, color="green", ls="--", lw=2,
                   label="VR = 1.0  (no amplification)")
        for bar, vr in zip(bars, vrs):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.05,
                    f"{vr:.3f}", ha="center", fontsize=10, fontweight="bold")
        ax.set_title("Variance Ratio per Echelon\n"
                     "VR = Var(Orders) / Var(Customer Demand)")
        ax.set_ylabel("Variance Ratio")
        ax.set_xlabel("Echelon (left = downstream, right = upstream)")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        os.makedirs(".", exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
        print(f"  ✓ Plot saved → {save_path}")

    except ImportError:
        print("  (matplotlib not installed — skipping plot. Run: pip install matplotlib)")


# ════════════════════════════════════════════════════════════════
#  SECTION 7 — MAIN
# ════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Beer Game environment test — validates physics + data pipeline"
    )
    parser.add_argument(
        "--mode", type=str, default="all",
        choices=["all", "uniform", "constant", "step", "seasonal", "shock", "mydata"],
        help="Which demand mode to test. 'mydata' loads from --csv_path."
    )
    parser.add_argument(
        "--csv_path", type=str, default="my_demand.csv",
        help="Path to YOUR CSV file (used when --mode mydata)"
    )
    parser.add_argument(
        "--csv_column", type=str, default="customer_demand",
        help="Column name in your CSV that contains demand values"
    )
    parser.add_argument(
        "--periods", type=int, default=1000,
        help="Number of simulation periods"
    )
    parser.add_argument(
        "--plot", action="store_true",
        help="Save PNG plots to results/ folder"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility"
    )
    args = parser.parse_args()

    np.random.seed(args.seed)

    print("\n" + "═" * 60)
    print("  BEER GAME ENVIRONMENT TEST SUITE")
    print("═" * 60)
    print(f"  Periods per test: {args.periods}")
    print(f"  Random seed:      {args.seed}")
    print(f"  Plots:            {'YES → current folder' if args.plot else 'NO (use --plot to enable)'}")

    all_results = {}
    modes_to_run = (
        ["uniform", "constant", "shock", "seasonal"]
        if args.mode == "all"
        else [args.mode]
    )

    for mode in modes_to_run:
        print(f"\n{'═' * 60}")
        print(f"  MODE: {mode.upper()}")
        print(f"{'═' * 60}")

        if mode == "mydata":
            # ── Load YOUR own CSV ──────────────────────────────
            print(f"\n  Loading your data from: {args.csv_path}")
            print(f"  Column: '{args.csv_column}'")
            demand = load_demand_csv(args.csv_path, column=args.csv_column)

        else:
            # ── Generate synthetic data ────────────────────────
            csv_path = f"demand_{mode}.csv"
            print(f"\n  Generating {mode} demand dataset...")
            demand = generate_demand_csv(
                filepath  = csv_path,
                n_periods = args.periods,
                mode      = mode,
                seed      = args.seed,
            )

        # ── Run the episode ────────────────────────────────────
        result = run_episode(
            demand_sequence = demand,
            label           = f"{mode.capitalize()} Demand — Order-Up-To Policy",
        )
        all_results[mode] = result

        # ── Optional plots ─────────────────────────────────────
        if args.plot:
            make_plots(
                history   = result["history"],
                metrics   = result["metrics"],
                title     = f"Beer Game — {mode.capitalize()} Demand (Order-Up-To Policy)",
                save_path = f"plot_{mode}.png",
            )

    # ── FINAL SUMMARY TABLE ────────────────────────────────────
    print("\n" + "═" * 60)
    print("  SUMMARY — All Tests")
    print("═" * 60)
    print(f"  {'Mode':<12} {'SysCost':>10}  Variance Ratios [R → W → D → M]")
    print(f"  {'-' * 55}")

    for mode, result in all_results.items():
        m    = result["metrics"]
        names= BeerGameEnvironment.NODE_NAMES
        vrs  = [m[n]["variance_ratio"] for n in names]
        cost = m["total_system_cost"]
        bullwhip = "✓ DETECTED" if vrs[-1] > vrs[0] else "✗ not detected"
        vr_str = "  →  ".join(f"{v:.2f}" for v in vrs)
        print(f"  {mode:<12} {cost:>10.0f}  [{vr_str}]  {bullwhip}")

    print()
    print("  What the Variance Ratios mean:")
    print("    VR > 1  → that echelon amplifies demand variability (bullwhip)")
    print("    VR = 1  → no amplification")
    print("    VR < 1  → agent is smoothing demand (ideal, what MARL should learn)")
    print()
    print("  Next step: train RPPO agents and compare their VRs to these numbers.")
    print()

    # ── INSTRUCTIONS FOR USING YOUR OWN DATA ──────────────────
    print("  HOW TO FEED YOUR OWN DATA:")
    print("  ─────────────────────────────────────────────────")
    print("  1. Prepare a CSV file with this format:")
    print("       period,customer_demand")
    print("       0,10")
    print("       1,8")
    print("       2,12")
    print("       ...")
    print()
    print("  2. Run:")
    print("       python test_environment.py --mode mydata --csv_path your_file.csv")
    print()
    print("  3. If your column has a different name:")
    print("       python test_environment.py --mode mydata \\")
    print("           --csv_path your_file.csv --csv_column demand")
    print("═" * 60)



def export_for_dashboard(demand_array, output_path="dashboard_input.js"):
    """
    Exports demand array as a JS variable so the HTML dashboard
    can auto-load it without any manual copy-paste.
    """
    vals = ", ".join(str(round(float(v), 2)) for v in demand_array)
    js = f"window.PRELOADED_DEMAND = [{vals}];\n"
    with open(output_path, "w") as f:
        f.write(js)
    print(f"  ✓ Dashboard data exported → {output_path}")


if __name__ == "__main__":
    main()
