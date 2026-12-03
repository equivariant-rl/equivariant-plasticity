"""
Discrete Soft Actor-Critic (SAC).

Uses:
- A categorical actor that outputs action logits.
- Two Q-networks to reduce overestimation.
- Two target Q-networks for stable bootstrapping.
- A replay buffer with optional symmetry-based data augmentation.
- Entropy-regularized policy learning.

The actor and critics are built through Algorithm.build_net(), so they
support both standard and exactly equivariant network architectures.

Transitions use the runner convention:
    obs, action, reward, terminated, truncated, next_obs

Bootstrap masking uses terminated only. A time-limit truncation does
not automatically indicate a terminal MDP state.
"""

from __future__ import annotations

from collections import deque
import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from .base import Algorithm


_KNOWN_KWARGS = {
    "buffer_size",
    "batch_size",
    "learning_starts",
    "gamma",
    "tau",
    "alpha",
    "actor_lr",
    "critic_lr",
    "learning_rate",
    "updates_per_step",
}


class ReplayBuffer:
    """Simple NumPy replay buffer for vectorized discrete-action environments."""

    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        self.capacity = int(capacity)
        self.rng = rng

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)

        self.size = 0
        self.position = 0

    def __len__(self):
        return self.size

    def clear(self):
        self.size = 0
        self.position = 0

    def add(self, transition):
        i = self.position

        self.obs[i] = np.asarray(transition["obs"], dtype=np.float32)
        self.next_obs[i] = np.asarray(
            transition["next_obs"], dtype=np.float32
        )
        self.actions[i] = int(np.asarray(transition["action"]).item())
        self.rewards[i] = float(np.asarray(transition["reward"]).item())
        self.terminated[i] = float(
            np.asarray(transition["terminated"]).item()
        )

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        indices = self.rng.integers(0, self.size, size=batch_size)

        return {
            "obs": torch.as_tensor(
                self.obs[indices], dtype=torch.float32, device=device
            ),
            "next_obs": torch.as_tensor(
                self.next_obs[indices], dtype=torch.float32, device=device
            ),
            "action": torch.as_tensor(
                self.actions[indices], dtype=torch.long, device=device
            ),
            "reward": torch.as_tensor(
                self.rewards[indices], dtype=torch.float32, device=device
            ),
            "terminated": torch.as_tensor(
                self.terminated[indices], dtype=torch.float32, device=device
            ),
        }


class SACDiscrete(Algorithm):
    """
    Discrete Soft Actor-Critic.

    Args:
        cfg: Experiment configuration.
        sym: Environment symmetry specification.
        seed: Random seed.
    """

    def __init__(self, cfg, sym, seed: int):
        super().__init__(cfg, sym, seed)

        kwargs = dict(cfg.algo_kwargs or {})
        unknown = set(kwargs) - _KNOWN_KWARGS
        if unknown:
            raise ValueError(
                f"Unknown SAC kwargs: {sorted(unknown)}. "
                f"Known kwargs: {sorted(_KNOWN_KWARGS)}"
            )

        self.buffer_size = int(kwargs.get("buffer_size", 100_000))
        self.batch_size = int(kwargs.get("batch_size", 256))
        self.learning_starts = int(kwargs.get("learning_starts", 1_000))
        self.gamma = float(kwargs.get("gamma", 0.99))
        self.tau = float(kwargs.get("tau", 0.005))
        self.alpha = float(kwargs.get("alpha", 0.2))
        self.actor_lr = float(
            kwargs.get("actor_lr", kwargs.get("learning_rate", 3e-4))
        )
        self.critic_lr = float(
            kwargs.get("critic_lr", kwargs.get("learning_rate", 3e-4))
        )
        self.updates_per_step = int(kwargs.get("updates_per_step", 1))

        if self.buffer_size <= 0:
            raise ValueError("buffer_size must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_starts < 0:
            raise ValueError("learning_starts cannot be negative")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must be in (0, 1]")
        if self.alpha < 0.0:
            raise ValueError("alpha cannot be negative")
        if self.updates_per_step < 1:
            raise ValueError("updates_per_step must be at least 1")

        self.rng = np.random.default_rng(seed)
        self.total_steps = 0
        self._build_learner()

    def _build_learner(self):
        """Build actor, critics, target critics, optimizers, and replay buffer."""

        # Actor outputs unnormalized categorical action logits.
        self.actor = self.build_net("action", role="actor")

        # Each critic outputs one Q-value per discrete action.
        self.q1 = self.build_net("action", role="critic")
        self.q2 = self.build_net("action", role="critic")

        # Target critics start as exact copies of the online critics.
        self.target_q1 = copy.deepcopy(self.q1)
        self.target_q2 = copy.deepcopy(self.q2)

        for parameter in self.target_q1.parameters():
            parameter.requires_grad_(False)
        for parameter in self.target_q2.parameters():
            parameter.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(
            self.actor.parameters(), lr=self.actor_lr
        )
        self.q1_opt = torch.optim.Adam(
            self.q1.parameters(), lr=self.critic_lr
        )
        self.q2_opt = torch.optim.Adam(
            self.q2.parameters(), lr=self.critic_lr
        )

        # Use the actor's device for all replay-buffer batches.
        self.device = next(self.actor.parameters()).device

        self.buffer = ReplayBuffer(
            self.buffer_size, self.sym.obs_dim, self.rng
        )

    @torch.no_grad()
    def choose_action(self, obs, deterministic: bool = False):
        """
        Select an action for each environment in a vectorized batch.

        Returns a NumPy array of integer actions, shape [num_envs].
        """
        obs_t = torch.as_tensor(
            np.asarray(obs), dtype=torch.float32, device=self.device
        )

        # Support a single observation as well as a batched observation.
        single = obs_t.ndim == 1
        if single:
            obs_t = obs_t.unsqueeze(0)

        logits = self.actor(obs_t)
        distribution = Categorical(logits=logits)

        if deterministic:
            actions = logits.argmax(dim=-1)
        else:
            actions = distribution.sample()

        result = actions.cpu().numpy().astype(np.int64)
        return result[0] if single else result

    def observe(self, tr):
        """
        Add transitions from the runner to replay.

        The runner supplies batched transitions because it uses vectorized
        environments. When augmentation is enabled, the reflected transition
        is added as an additional replay sample.
        """
        obs = np.asarray(tr["obs"])
        actions = np.asarray(tr["action"])
        rewards = np.asarray(tr["reward"])
        terminated = np.asarray(tr["terminated"])
        truncated = np.asarray(tr["truncated"])
        next_obs = np.asarray(tr["next_obs"])

        # Convert scalar observations/actions into batch-shaped arrays.
        if obs.ndim == 1:
            obs = obs[None, :]
            next_obs = next_obs[None, :]
            actions = actions.reshape(1)
            rewards = rewards.reshape(1)
            terminated = terminated.reshape(1)
            truncated = truncated.reshape(1)

        for i in range(obs.shape[0]):
            transition = {
                "obs": obs[i],
                "action": actions[i],
                "reward": rewards[i],
                "terminated": terminated[i],
                "truncated": truncated[i],
                "next_obs": next_obs[i],
            }

            self.buffer.add(transition)

            if self.cfg.augment:
                reflected = self.reflect(transition)
                self.buffer.add(reflected)

        self.total_steps += obs.shape[0]

    def _update_critic(self, batch):
        """Update both critics using the entropy-regularized SAC target."""

        with torch.no_grad():
            next_logits = self.actor(batch["next_obs"])
            next_log_probs = F.log_softmax(next_logits, dim=-1)
            next_probs = next_log_probs.exp()

            target_q1 = self.target_q1(batch["next_obs"])
            target_q2 = self.target_q2(batch["next_obs"])
            target_min_q = torch.minimum(target_q1, target_q2)

            # Discrete SAC state value:
            # V(s') = sum_a pi(a|s') [min(Q1,Q2) - alpha * log pi(a|s')]
            next_value = (
                next_probs
                * (target_min_q - self.alpha * next_log_probs)
            ).sum(dim=-1)

            # Bootstrap through time-limit truncations; stop only on true
            # MDP termination.
            target = batch["reward"] + self.gamma * (
                1.0 - batch["terminated"]
            ) * next_value

        q1_values = self.q1(batch["obs"])
        q2_values = self.q2(batch["obs"])

        actions = batch["action"].long().unsqueeze(-1)
        q1_selected = q1_values.gather(1, actions).squeeze(-1)
        q2_selected = q2_values.gather(1, actions).squeeze(-1)

        q1_loss = F.mse_loss(q1_selected, target)
        q2_loss = F.mse_loss(q2_selected, target)

        self.q1_opt.zero_grad(set_to_none=True)
        q1_loss.backward()
        self.q1_opt.step()

        self.q2_opt.zero_grad(set_to_none=True)
        q2_loss.backward()
        self.q2_opt.step()

        return q1_loss.detach(), q2_loss.detach()

    def _update_actor(self, batch):
        """Update the actor to maximize Q-value minus entropy cost."""

        logits = self.actor(batch["obs"])
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        entropy = -(probs * log_probs).sum(dim=-1).mean()

        # Freeze critic parameters during the actor update. Gradients still
        # flow through the selected Q-values to the policy probabilities.
        for parameter in self.q1.parameters():
            parameter.requires_grad_(False)
        for parameter in self.q2.parameters():
            parameter.requires_grad_(False)

        q_values = torch.minimum(
            self.q1(batch["obs"]), self.q2(batch["obs"])
        )

        actor_loss = (
            probs * (self.alpha * log_probs - q_values)
        ).sum(dim=-1).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        for parameter in self.q1.parameters():
            parameter.requires_grad_(True)
        for parameter in self.q2.parameters():
            parameter.requires_grad_(True)

        return actor_loss.detach(), entropy.detach()

    @torch.no_grad()
    def _soft_update_targets(self):
        """Polyak-average online critic parameters into target critics."""

        for target, online in (
            (self.target_q1, self.q1),
            (self.target_q2, self.q2),
        ):
            for target_parameter, parameter in zip(
                target.parameters(), online.parameters()
            ):
                target_parameter.lerp_(parameter, self.tau)

    def update(self):
        """
        Perform SAC gradient updates when enough replay data is available.

        The runner calls this after every environment step. Returns an empty
        metrics dictionary until learning_starts and batch_size are reached.
        """
        if self.total_steps < self.learning_starts:
            return {}

        if len(self.buffer) < self.batch_size:
            return {}

        actor_losses = []
        q1_losses = []
        q2_losses = []
        entropies = []

        for _ in range(self.updates_per_step):
            batch = self.buffer.sample(self.batch_size, self.device)

            q1_loss, q2_loss = self._update_critic(batch)
            actor_loss, entropy = self._update_actor(batch)
            self._soft_update_targets()

            q1_losses.append(q1_loss)
            q2_losses.append(q2_loss)
            actor_losses.append(actor_loss)
            entropies.append(entropy)

        return {
            "sac/entropy": torch.stack(entropies).mean().item(),
            "sac/actor_loss": torch.stack(actor_losses).mean().item(),
            "sac/q1_loss": torch.stack(q1_losses).mean().item(),
            "sac/q2_loss": torch.stack(q2_losses).mean().item(),
            "sac/alpha": self.alpha,
            "sac/replay_size": len(self.buffer),
        }

    def networks(self):
        """
        Return trainable networks for checkpointing and diagnostics.

        Target critics are intentionally excluded: they are slowly updated
        copies of the online critics, not independently trained networks.
        """
        return {
            "actor": self.actor,
            "q1": self.q1,
            "q2": self.q2,
        }

    def optimizers(self):
        return [self.actor_opt, self.q1_opt, self.q2_opt]

    def reinit_learner(self, seed: int):
        """
        Reinitialize the learner at a task boundary.

        Networks and optimizers are reset, and replay is cleared so that
        transitions from the previous task are not reused. The configured
        hyperparameters remain unchanged.
        """
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.total_steps = 0
        self._build_learner()
