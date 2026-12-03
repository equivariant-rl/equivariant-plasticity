"""
PPO: Proximal Policy Optimization (clipped surrogate, discrete actions).

Schulman, Wolski, Dhariwal, Radford, Klimov. "Proximal Policy Optimization
Algorithms" (arXiv:1707.06347), with generalized advantage estimation from
Schulman, Moritz, Levine, Jordan, Abbeel (arXiv:1506.02438).

What PPO IS:
------------
On-policy policy gradient. Every update uses only the rollout just collected
with the current policy; the rollout is then discarded (no replay buffer). The
clipped surrogate objective lets the same rollout be reused for several epochs
without the policy moving too far from the one that collected it.

Networks (both built through Algorithm.build_net, so each is standard or exactly
equivariant according to the config):
    actor   pi_theta(a | s): logits [B, n_actions]. Equivariant: logits of the
            mirrored state are the action-permuted logits.
    critic  V_phi(s): one value [B, 1], trained on returns / value_scale (a fixed
            constant) so its output stays O(1). Equivariant: invariant under mirroring.

Steps (paper Algorithm 1, with I = cfg.num_envs parallel actors)
----------------------------------------------------------------
1. For each iteration:
2.     Run pi_theta for T = rollout_len steps in each of the I environments.
3.     Compute advantage estimates A_t with GAE(gamma, lambda) and return
       targets R_t = A_t + V(s_t).
4.     For `epochs` passes, shuffle the I*T samples into `minibatches` and take
       a gradient step on
           L = -L_clip + vf_coef * L_V - ent_coef * H[pi]
       with
           r_t(theta) = pi_theta(a_t | s_t) / pi_old(a_t | s_t)
           L_clip     = E[min(r_t A_t, clip(r_t, 1 - eps, 1 + eps) A_t)]
           L_V        = E[(V_phi(s_t) - R_t)^2]
5.     Discard the rollout.

Conventions shared with the other algorithms:
- Bootstrap with (1 - terminated), never (1 - truncated). A truncated step (time
  limit or task-boundary cut) bootstraps from V(true next obs); it does not carry
  GAE across the boundary because the next step belongs to a different episode.
- Reflection augmentation (cfg.augment) appends the mirrored copy of every sample
  with the SAME advantage and return, since rewards and dones are mirror-symmetric.
  Old log-probs for the mirrored copy are computed from the current policy before
  any gradient step, so every ratio starts at exactly 1.
- Hyperparameters are constant across tasks (no learning-rate annealing), because
  annealing would itself change plasticity over the sequence.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .base import Algorithm

# Validate hyperparameter keys upfront so typos raise an error rather than falling back to defaults
_KNOWN_KWARGS = {
    "gamma",            # Discount factor gamma in [0, 1)
    "gae_lambda",       # GAE lambda in [0, 1]
    "lr",               # Adam learning rate (held constant across tasks)
    "rollout_len",      # Rollout length T: env steps per parallel env before an update
    "epochs",           # Passes over the rollout per update
    "minibatches",      # Minibatches per epoch
    "clip_eps",         # Surrogate clipping range epsilon
    "ent_coef",         # Entropy bonus coefficient
    "vf_coef",          # Value-loss coefficient
    "max_grad_norm",    # Gradient L2-norm clip threshold
    "norm_adv",         # Normalize advantages within each minibatch
    "value_scale",      # Fixed constant the critic's targets are divided by (critic outputs V / value_scale)
}


def gae(r, v, v_next, terminated, truncated, gamma, lam):
    """
    Generalized advantage estimation over a rollout, computed backward in time:
        delta_t = r_t + gamma (1 - terminated_t) V(s_{t+1}) - V(s_t)
        A_t     = delta_t + gamma lam (1 - done_t) A_{t+1},     done = terminated | truncated
    V(s_{t+1}) is the value of the true next observation, so a truncated step
    bootstraps correctly while GAE is cut at the episode boundary. The last step
    uses A_T = 0.

    Args:
        r (torch.Tensor): Rewards, shape [T, I].
        v (torch.Tensor): V(s_t), shape [T, I].
        v_next (torch.Tensor): V(s_{t+1}) for the true next observation, shape [T, I].
        terminated (torch.Tensor): Bool, True where the episode truly ended, shape [T, I].
        truncated (torch.Tensor): Bool, True where the episode was cut short, shape [T, I].
        gamma (float): Discount factor.
        lam (float): GAE lambda, in [0, 1].

    Returns:
        torch.Tensor: Advantages A_t, shape [T, I].
    """
    T = r.shape[0]
    not_term = (~terminated).float()
    not_done = (~(terminated | truncated)).float()
    delta = r + gamma * not_term * v_next - v
    adv = torch.zeros_like(r)
    last = torch.zeros_like(r[0])                      # A_{t+1}, zero beyond the rollout

    for t in reversed(range(T)):
        last = delta[t] + gamma * lam * not_done[t] * last
        adv[t] = last

    return adv


class PPO(Algorithm):
    """
    PPO with optionally symmetrized actor and critic.
    """
    def __init__(self, cfg, symmetry, seed):
        """
        Reads hyperparameters from cfg.algo_kwargs, builds the actor, critic, and a
        single Adam optimizer over both, and seeds the sampling generator.

        Args:
            cfg (Config): Experiment configuration.
            symmetry (Symmetry): reflection symmetry of the environment.
            seed (int): seed for network initialization and action sampling.

        Returns:
            None
        """
        super().__init__(cfg, symmetry, seed)
        kw = cfg.algo_kwargs or {}
        unknown = set(kw) - _KNOWN_KWARGS
        if unknown:
            raise ValueError(f"unknown PPO hyperparameters: {sorted(unknown)}")

        # Defaults are standard CartPole-scale PPO values, starting points to tune on task 0.
        self.rollout_len = int(kw.get("rollout_len", 128))      # T: 128 x 8 envs = 1024 samples per update
        self.lr = float(kw.get("lr", 3e-4))
        self.gamma = float(kw.get("gamma", 0.99))
        self.gae_lambda = float(kw.get("gae_lambda", 0.95))
        self.epochs = int(kw.get("epochs", 4))
        self.minibatches = int(kw.get("minibatches", 4))
        self.clip_eps = float(kw.get("clip_eps", 0.2))
        self.ent_coef = float(kw.get("ent_coef", 0.01))
        self.vf_coef = float(kw.get("vf_coef", 0.5))
        self.max_grad_norm = float(kw.get("max_grad_norm", 0.5))
        self.norm_adv = bool(kw.get("norm_adv", True))
        # The critic predicts V / value_scale so its output stays O(1) (returns reach ~100 with
        # gamma 0.99). A fixed constant, not a running statistic, so it is stateless and identical
        # across tasks and conditions.
        self.value_scale = float(kw.get("value_scale", 100.0))

        if self.rollout_len < 1 or self.epochs < 1 or self.minibatches < 1:
            raise ValueError("rollout_len, epochs, and minibatches must be at least 1")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be between 0 and 1")
        if self.clip_eps <= 0:
            raise ValueError("clip_eps must be > 0")
        if self.value_scale <= 0:
            raise ValueError("value_scale must be > 0")

        # Generator for action sampling and minibatch shuffling, isolated from global state
        self.gen = torch.Generator().manual_seed(seed)

        self._build_learner(seed)

        # Rollout storage (no replay buffer): one dict of [N, ...] arrays per env step
        self.buffer = []

    def _build_learner(self, seed: int) -> None:
        """
        Builds the actor, critic, and the optimizer over both from a seed.

        Args:
            seed (int): seed for the network weights.

        Returns:
            None
        """
        torch.manual_seed(seed)
        self.actor = self.build_net("action", role="actor")     # logits [B, n_actions]
        self.critic = self.build_net("value", role="critic")    # V(s) [B, 1]
        self.opt = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=self.lr, eps=1e-5)

    @torch.no_grad()
    def choose_action(self, obs, deterministic: bool = False):
        """
        Samples a ~ pi_theta(. | s) for every environment, or takes the most
        likely action when deterministic.

        Args:
            obs (np.ndarray): observations, shape [N, obs_dim], float32.
            deterministic (bool): if True, take argmax of the logits.

        Returns:
            np.ndarray: Integer actions, shape [N].
        """
        logits = self.actor(torch.as_tensor(obs, dtype=torch.float32))

        if deterministic:
            return logits.argmax(dim=1).numpy()

        probs = F.softmax(logits, dim=1)
        return torch.multinomial(probs, 1, generator=self.gen).squeeze(1).numpy()

    def observe(self, tr: dict) -> None:
        """
        Stores one environment step for all N envs.

        Args:
            tr (dict): obs, action, reward, terminated, truncated, next_obs (each [N, ...]).

        Returns:
            None
        """
        # Copy so later in-place changes by the runner cannot corrupt the rollout
        self.buffer.append({k: np.array(v, copy=True) for k, v in tr.items()})

    def update(self) -> dict:
        """
        Once rollout_len steps are stored, computes GAE advantages and return targets,
        runs `epochs` passes of clipped-surrogate minibatch updates, and discards
        the rollout.

        Args:
            None

        Returns:
            dict: policy_loss, value_loss, entropy, approx_kl, clip_frac,
                explained_variance, return_var, and value_rmse (in unscaled return units)
                after an update; {} otherwise.
        """
        if len(self.buffer) < self.rollout_len:
            return {}

        data = {k: torch.as_tensor(np.stack([b[k] for b in self.buffer])) for k in self.buffer[0]}
        self.buffer = []                                # on-policy: the rollout is used once
        T, I = data["reward"].shape

        s = data["obs"].reshape(T * I, -1).float()
        s_next = data["next_obs"].reshape(T * I, -1).float()
        a = data["action"].reshape(T * I).long()

        with torch.no_grad():
            v = (self.critic(s) * self.value_scale).reshape(T, I)
            v_next = (self.critic(s_next) * self.value_scale).reshape(T, I)
            adv = gae(data["reward"].float(), v, v_next, data["terminated"], data["truncated"],
                      self.gamma, self.gae_lambda)
            ret = (adv + v).reshape(T * I)
            adv = adv.reshape(T * I)
            # Explained variance is unstable when returns barely vary (a solved task), so the
            # return variance and the plain value RMSE are logged beside it
            ret_var = ret.var().item()
            value_rmse = ((ret - v.reshape(-1)) ** 2).mean().sqrt().item()
            explained_var = 1.0 - ((ret - v.reshape(-1)).var() / (ret.var() + 1e-8)).item()

        if self.cfg.augment:
            # The mirrored sample has the same advantage and return (rewards and dones are symmetric)
            s = torch.cat([s, self.sym.reflect_obs(s)])
            a = torch.cat([a, self.sym.reflect_action(a)])
            adv = torch.cat([adv, adv])
            ret = torch.cat([ret, ret])

        with torch.no_grad():
            # Old log-probs from the current policy, before any gradient step
            old_logp = F.log_softmax(self.actor(s), dim=1).gather(1, a.unsqueeze(1)).squeeze(1)

        n = len(a)
        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}

        for _ in range(self.epochs):
            for B in torch.randperm(n, generator=self.gen).chunk(self.minibatches):
                logp_all = F.log_softmax(self.actor(s[B]), dim=1)
                logp = logp_all.gather(1, a[B].unsqueeze(1)).squeeze(1)
                entropy = -(logp_all.exp() * logp_all).sum(dim=1).mean()

                A = adv[B]
                if self.norm_adv and len(B) > 1:
                    A = (A - A.mean()) / (A.std() + 1e-8)

                log_ratio = logp - old_logp[B]
                ratio = log_ratio.exp()
                policy_loss = -torch.min(ratio * A,
                                         ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * A).mean()
                # Fit the critic in scaled units: it outputs V / value_scale
                value_loss = 0.5 * ((self.critic(s[B]).squeeze(1) - ret[B] / self.value_scale) ** 2).mean()

                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                # Clip each network on its own: the critic's gradient is much larger (returns
                # reach ~100), and a joint clip would shrink the actor's step along with it.
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    stats["policy_loss"].append(policy_loss.item())
                    stats["value_loss"].append(value_loss.item())
                    stats["entropy"].append(entropy.item())
                    stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                    stats["clip_frac"].append(((ratio - 1).abs() > self.clip_eps).float().mean().item())

        out = {k: float(np.mean(x)) for k, x in stats.items()}
        out["explained_variance"] = float(explained_var)
        out["return_var"] = ret_var
        out["value_rmse"] = value_rmse
        return out

    def networks(self) -> dict:
        """
        Exposes both networks for plasticity diagnostics, checkpoints, and ReDo.
        The trainability probe uses "actor" (see PROBE_NETWORK).

        Args:
            None

        Returns:
            dict: {"actor": policy network, "critic": value network}.
        """
        return {"actor": self.actor, "critic": self.critic}

    def optimizers(self) -> list:
        """
        Exposes the optimizer so ReDo can reset its state for reinitialized weights.

        Args:
            None

        Returns:
            list: [the Adam optimizer over actor and critic].
        """
        return [self.opt]

    def reinit_learner(self, seed: int) -> None:
        """
        Gives PPO new actor and critic networks and a new optimizer. Keeps the
        sampling generator, and clears the rollout so the new networks never
        train on the previous task's transitions.

        Args:
            seed (int): seed for the new network weights.

        Returns:
            None
        """
        self._build_learner(seed)
        self.buffer = []
