"""
configs.py — Central configuration for Beer Game MARL environment.
All hyperparameters are here so experiments are fully reproducible.
"""

ENV_CONFIG = {
    # Supply chain structure
    "n_agents": 4,                  # Retailer, Wholesaler, Distributor, Manufacturer
    "agent_names": ["Retailer", "Wholesaler", "Distributor", "Manufacturer"],

    # Delays
    "order_lead_time": 2,           # Periods for order to travel upstream
    "shipment_lead_time": 2,        # Periods for shipment to travel downstream
    "info_delay": 0,                # Digital: instant order info

    # Demand
    "demand_dist": "uniform",
    "demand_low": 8,
    "demand_high": 12,

    # Episode
    "episode_length": 1000,         # Periods per episode

    # Action space
    "max_order": 29,                # O ∈ [0, 29]

    # Costs (per agent: Retailer=0, Wholesaler=1, Distributor=2, Manufacturer=3)
    "holding_costs":  [4, 2, 2, 2],  # ch_i
    "backlog_costs":  [10, 4, 4, 4], # cp_i

    # Bullwhip aversion penalty weight
    "alpha": 0.5,                   # Tune this — key hyperparameter for paper

    # Initial conditions
    "init_inventory": 12,           # Starting inventory at each node
    "init_pipeline": 4,             # Units already in pipeline at start

    # Observation dimensions
    # [inventory, backlog, demand, pipeline, last_order, demand_t-1, demand_t-2]
    "obs_dim": 7,
}

TRAIN_CONFIG = {
    "total_timesteps": 1_000_000,   # Per agent
    "n_episodes": 1000,
    "batch_size": 256,
    "gamma": 0.99,                  # Discount factor
    "lr": 3e-4,                     # Learning rate
    "clip_range": 0.2,              # PPO clip
    "ent_coef": 0.01,               # Entropy bonus (exploration)
    "lstm_hidden": 64,
    "dense_units": 64,
    "seed": 42,
}
