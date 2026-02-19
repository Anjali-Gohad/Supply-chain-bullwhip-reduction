"""
dynamics.py — Physical flow logic for the Beer Game supply chain.

Supply chain order (index):
  0 = Retailer  (most downstream — faces customer demand)
  1 = Wholesaler
  2 = Distributor
  3 = Manufacturer (most upstream — produces goods)

Inventory flows:  Manufacturer → Distributor → Wholesaler → Retailer → Customer
Orders flow:      Retailer → Wholesaler → Distributor → Manufacturer
"""

from collections import deque
import numpy as np


class SupplyChainNode:
    """
    Represents one echelon in the Beer Game supply chain.
    Maintains inventory, backlog, and pipeline queues.
    """

    def __init__(self, node_id: int, holding_cost: float, backlog_cost: float,
                 lead_time: int, init_inventory: int, init_pipeline: int):
        self.node_id = node_id
        self.holding_cost = holding_cost
        self.backlog_cost = backlog_cost
        self.lead_time = lead_time

        # State variables
        self.inventory = float(init_inventory)
        self.backlog = 0.0

        # Shipment pipeline: units arriving in future periods
        # Index 0 = arriving next period, index lead_time-1 = arriving in `lead_time` periods
        self.shipment_pipeline = deque(
            [float(init_pipeline)] * lead_time, maxlen=lead_time
        )

        # Order pipeline: orders placed that haven't been fulfilled yet
        # Tracks what this node ordered from its supplier
        self.order_pipeline = deque(
            [float(init_pipeline)] * lead_time, maxlen=lead_time
        )

        # History for observation construction
        self.demand_history = deque([8.0, 8.0], maxlen=2)  # D(t-1), D(t-2)
        self.last_order = float(init_pipeline)

        # For metrics
        self.cumulative_cost = 0.0

    def receive_shipment(self):
        """Pull the next shipment out of the pipeline and add to inventory."""
        arriving = self.shipment_pipeline[0]
        self.inventory += arriving
        return arriving

    def fulfill_demand(self, demand: float) -> float:
        """
        Try to ship `demand` units to downstream neighbor.
        Returns actual shipment (may be less than demand if stock-out).
        Backlog is updated here.
        """
        total_demand = demand + self.backlog
        shipment = min(self.inventory, total_demand)
        self.inventory -= shipment
        self.backlog = total_demand - shipment
        return shipment

    def place_order(self, order_qty: float):
        """Record the order this node is placing to its upstream supplier."""
        self.last_order = order_qty

    def push_to_shipment_pipeline(self, qty: float):
        """
        Called by the UPSTREAM neighbor: it ships `qty` units which will
        arrive at this node after `lead_time` periods.
        """
        self.shipment_pipeline.append(qty)

    def compute_local_cost(self) -> float:
        """Holding + backlog cost for this period."""
        cost = (self.holding_cost * max(self.inventory, 0) +
                self.backlog_cost * self.backlog)
        self.cumulative_cost += cost
        return cost

    def get_pipeline_inventory(self) -> float:
        """Total units currently in transit (in shipment pipeline)."""
        return sum(self.shipment_pipeline)

    def get_observation(self) -> np.ndarray:
        """
        Build the local observation vector for this agent.
        Shape: (7,)
        [inventory, backlog, current_demand, pipeline_inventory,
         last_order, demand_t-1, demand_t-2]
        """
        obs = np.array([
            self.inventory,
            self.backlog,
            self.demand_history[-1],    # most recent demand (D_t)
            self.get_pipeline_inventory(),
            self.last_order,
            self.demand_history[-1],    # D(t-1)
            self.demand_history[0] if len(self.demand_history) >= 2
            else self.demand_history[-1],   # D(t-2)
        ], dtype=np.float32)
        return obs

    def reset(self, init_inventory: int, init_pipeline: int):
        """Reset node to initial state."""
        self.inventory = float(init_inventory)
        self.backlog = 0.0
        self.shipment_pipeline = deque(
            [float(init_pipeline)] * self.lead_time, maxlen=self.lead_time
        )
        self.order_pipeline = deque(
            [float(init_pipeline)] * self.lead_time, maxlen=self.lead_time
        )
        self.demand_history = deque([8.0, 8.0], maxlen=2)
        self.last_order = float(init_pipeline)
        self.cumulative_cost = 0.0
