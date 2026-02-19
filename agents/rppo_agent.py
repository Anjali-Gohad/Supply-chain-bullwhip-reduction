"""
rppo_agent.py — Recurrent PPO Agent with LSTM memory.

Each of the 4 agents in the Beer Game has:
  - Its own independent network (no shared parameters)
  - Its own optimizer
  - Its own rollout buffer
  - LSTM memory to handle non-Markovian dynamics from lead times
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from typing import List, Tuple, Optional

from env.configs import TRAIN_CONFIG


class ActorCriticLSTM(nn.Module):
    """
    Actor-Critic network with LSTM memory.

    Architecture:
      Input(obs_dim) → Dense(64,ReLU) → Dense(64,ReLU) → LSTM(64) → Dense(32,ReLU)
                                                                     ↓            ↓
                                                              Policy Head    Value Head
    """

    def __init__(self, obs_dim: int, action_dim: int,
                 dense_units: int = 64, lstm_hidden: int = 64):
        super().__init__()
        self.lstm_hidden = lstm_hidden

        # Feature encoder (shared trunk)
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, dense_units),
            nn.ReLU(),
            nn.Linear(dense_units, dense_units),
            nn.ReLU(),
        )

        # LSTM memory layer
        self.lstm = nn.LSTM(
            input_size=dense_units,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )

        # Post-LSTM dense
        self.post_lstm = nn.Sequential(
            nn.Linear(lstm_hidden, 32),
            nn.ReLU(),
        )

        # Policy head: outputs logits over discrete actions
        self.policy_head = nn.Linear(32, action_dim)

        # Value head: outputs scalar state value V(s)
        self.value_head = nn.Linear(32, 1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if "weight" in name and "lstm" in name:
                nn.init.orthogonal_(param)
            elif "weight" in name:
                nn.init.orthogonal_(param, gain=np.sqrt(2))
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(
        self,
        obs: torch.Tensor,
        lstm_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple]:
        """
        Forward pass.

        Args:
            obs: shape (batch, seq_len, obs_dim) or (batch, obs_dim)
            lstm_state: (h, c) tuple, each (1, batch, lstm_hidden)

        Returns:
            logits: (batch, seq_len, action_dim)
            values: (batch, seq_len, 1)
            lstm_state: updated (h, c)
        """
        # Handle 2D input (single timestep during rollout)
        if obs.dim() == 2:
            obs = obs.unsqueeze(1)  # (batch, 1, obs_dim)

        batch_size, seq_len, _ = obs.shape

        # Encode all timesteps in parallel
        obs_flat = obs.reshape(batch_size * seq_len, -1)
        encoded = self.encoder(obs_flat)
        encoded = encoded.reshape(batch_size, seq_len, -1)

        # LSTM pass
        if lstm_state is None:
            lstm_state = self._init_lstm_state(batch_size, obs.device)

        lstm_out, new_lstm_state = self.lstm(encoded, lstm_state)

        # Post-LSTM
        features = self.post_lstm(lstm_out)

        # Heads
        logits = self.policy_head(features)
        values = self.value_head(features)

        return logits, values, new_lstm_state

    def _init_lstm_state(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(1, batch_size, self.lstm_hidden, device=device)
        c = torch.zeros(1, batch_size, self.lstm_hidden, device=device)
        return (h, c)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        lstm_state: Optional[Tuple] = None,
        action: Optional[torch.Tensor] = None,
    ):
        """Used during rollout collection and PPO update."""
        logits, values, new_state = self.forward(obs, lstm_state)
        dist = Categorical(logits=logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy, values, new_state


class RolloutBuffer:
    """
    Stores experience for one episode rollout.
    Used for PPO update (on-policy).
    """

    def __init__(self, episode_length: int, obs_dim: int, gamma: float = 0.99,
                 gae_lambda: float = 0.95):
        self.episode_length = episode_length
        self.obs_dim = obs_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.reset()

    def reset(self):
        self.observations = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.ptr = 0

    def add(self, obs, action, log_prob, reward, value, done):
        self.observations.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.ptr += 1

    def compute_returns_and_advantages(self, last_value: float = 0.0):
        """GAE-Lambda advantage estimation."""
        rewards = np.array(self.rewards)
        values = np.array(self.values + [last_value])
        dones = np.array(self.dones)

        advantages = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae

        returns = advantages + np.array(self.values)
        return returns, advantages

    def get_tensors(self, device):
        obs = torch.FloatTensor(np.array(self.observations)).to(device)
        actions = torch.LongTensor(np.array(self.actions)).to(device)
        log_probs = torch.FloatTensor(np.array(self.log_probs)).to(device)
        returns, advantages = self.compute_returns_and_advantages()
        returns = torch.FloatTensor(returns).to(device)
        advantages = torch.FloatTensor(advantages).to(device)
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return obs, actions, log_probs, returns, advantages


class RPPOAgent:
    """
    Recurrent PPO agent — one instance per echelon.

    Each agent independently:
    1. Collects rollouts using its LSTM policy
    2. Updates its own parameters via PPO
    3. Maintains its own LSTM hidden state across a trajectory
    """

    def __init__(self, agent_id: int, obs_dim: int, action_dim: int,
                 config: dict = None, device: str = "cpu"):
        self.agent_id = agent_id
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.cfg = config or TRAIN_CONFIG
        self.device = torch.device(device)

        # Network
        self.network = ActorCriticLSTM(
            obs_dim=obs_dim,
            action_dim=action_dim,
            dense_units=self.cfg["dense_units"],
            lstm_hidden=self.cfg["lstm_hidden"],
        ).to(self.device)

        # Optimizer
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=self.cfg["lr"],
            eps=1e-5,
        )

        # Rollout buffer
        self.buffer = RolloutBuffer(
            episode_length=1000,
            obs_dim=obs_dim,
            gamma=self.cfg["gamma"],
        )

        # LSTM state (maintained across rollout steps)
        self.lstm_state = None

        # Metrics
        self.episode_returns = []
        self.policy_losses = []
        self.value_losses = []

    def reset_lstm(self):
        """Call at start of each episode."""
        self.lstm_state = None

    @torch.no_grad()
    def select_action(self, obs: np.ndarray) -> Tuple[int, float, float]:
        """
        Select action given current observation.
        Returns (action, log_prob, value) — all as Python scalars.
        """
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)  # (1, obs_dim)

        action, log_prob, _, value, new_state = self.network.get_action_and_value(
            obs_t, self.lstm_state
        )

        self.lstm_state = new_state

        return (
            action.squeeze().item(),
            log_prob.squeeze().item(),
            value.squeeze().item(),
        )

    def store_transition(self, obs, action, log_prob, reward, value, done):
        """Store one step of experience in the buffer."""
        self.buffer.add(obs, action, log_prob, reward, value, done)

    def update(self, n_epochs: int = 4) -> dict:
        """
        PPO update using stored rollout.
        Called once per episode after rollout is complete.
        """
        obs, actions, old_log_probs, returns, advantages = \
            self.buffer.get_tensors(self.device)

        # Reshape for LSTM: (T, obs_dim) → (1, T, obs_dim) — treat episode as one seq
        obs_seq = obs.unsqueeze(0)  # (1, T, obs_dim)
        actions_seq = actions.unsqueeze(0)  # (1, T)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0

        for _ in range(n_epochs):
            # Re-init LSTM state for update pass (don't use stale rollout state)
            _, _, _, values, _ = self.network.get_action_and_value(
                obs_seq, lstm_state=None, action=actions_seq
            )
            # Re-compute log probs with current policy
            logits, new_values, _ = self.network(obs_seq, lstm_state=None)
            from torch.distributions import Categorical
            dist = Categorical(logits=logits.squeeze(0))
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            # PPO clipped objective
            ratio = torch.exp(new_log_probs - old_log_probs)
            clip_range = self.cfg["clip_range"]
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            values_pred = new_values.squeeze(0).squeeze(-1)
            value_loss = nn.functional.mse_loss(values_pred, returns)

            # Total loss
            loss = (policy_loss
                    - self.cfg["ent_coef"] * entropy
                    + 0.5 * value_loss)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
            self.optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.item()

        self.buffer.reset()
        self.reset_lstm()

        stats = {
            "policy_loss": total_policy_loss / n_epochs,
            "value_loss": total_value_loss / n_epochs,
            "entropy": total_entropy / n_epochs,
        }
        self.policy_losses.append(stats["policy_loss"])
        self.value_losses.append(stats["value_loss"])
        return stats

    def save(self, path: str):
        torch.save({
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.network.load_state_dict(ckpt["network"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
