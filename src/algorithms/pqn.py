"""
PQN: Parallelized Q-Network.

Gallici, Fellows, Ellis, Pou, Masmitja, Foerster, Martin. "Simplifying Deep 
Temporal Difference Learning", ICLR 2025 (arXiv:2407.04811). 

What PQN IS: 
------------
PQN is online Q-learning made practical for deep networks without the two usual 
features of DQN, (1) a large replay buffer, and (2) a target network. Instead of
those, it relies on two things: 
    1. A normalized Q-network (LayerNorm). The paper's analysis (Sec. 3) argues
       that LayerNorm, with optional L2 regularization on the final layer, 
       stabilizes TD learning even with off-policy data and no target network.
    2. Many environments stepped in parallel (Sec. 4). One synchronous batch from 
       all of them approximates the current policy's state distribution, so stored
       history is not needed. 
PQN "re-establishes off-policy Q-learning as a viable alternative" to PPO. It is 
still off-policy: the data comes from an epsilon-greedy policy, and the Bellman 
target uses the greedy one.

Steps (paper Algorithm 1, "PQN with lambda-returns")
----------------------------------------------------
Notation: 
I parallel environments (cfg.num_envs);
T = rollout length per environment (rollout_len); x^i_t = (s^i_t, a^i_t) is the state-action
pair of environment i at time t;
Q_φ is the Q-network with parameters φ;
alpha_t is the step size (lr);
b is the minibatch size.

1. φ <- initialize regularized Q-network parameters (a LayerNorm network). [line 1]
2. s_0 ~ P_0, t <- 0.                                                      [line 2]
3. For each episode, for each i ∈ {0, 1, ..., I-1} (in parallel):           [lines 3-4]
        a^i_t ~ π_Explore(s^i_t)                (ε-greedy)                 [line 5]
        r^i_t ~ P_R(s^i_t, a^i_t), s^i_{t+1} ~ P_S(s^i_t, a^i_t)           [line 6]
        t <- t + 1                                                         [line 7]
4. If t mod T = 0:                                                         [line 9]
        calculate R^[λ,i]_{t-1} down to R^{λ,i}_{t-T}                      [line 10]
        using the section 4 recursion (re-indexed to Algorithm 1's time index):
            R^{λ,i}_t = r^i_t + γ[λ R^{λ,i}_{t+1} + (1 - λ) max_{a'} Q_φ(s^i_{t+1}, a')]
            R^{λ,i}_t = r^i_t                       if s^i_t is terminal
        started from R^{λ,i}_t = max_{a'} Q_φ(s^i_t, a') after the last step.
5.    for number of epochs:                                                [line 11]
            for number of minibatches:                                     [line 12]
                    draw a minibatch B of size b <= I*T from {t-T, ..., t-1} and {0, ..., I-1}  [line 13]
                    φ <- φ + (α_t / 2b) ▽_φ ∑_{i,t∈B} (R^{λ,i}_t - Q_φ(x^i_t))^2    [line 14]
        NOTE: line 14 is printed with a plus sign; the intent is to REDUCE the squared error,
        so the code takes a gradient-descent step on (1 / 2b) ∑ (R - Q)^2.
        
        NOTE: the code shuffles the batch and splits it into minibatches instead of drawing them
        at random (like PPO); every transition is used once per epoch.

        After the update the rollout is discarded: there is no replay buffer.

Special case: λ = 0 with T = 1 is a vectorized version of the original Q-learning (Sec. 4).
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn.functional as F

from .base import Algorithm

# Validate hyperparameter keys upfront so typos raise an error rather than falling back to defaults
_KNOWN_KWARGS = {
    "gamma",            # Discount factor gamma in [0, 1)
    "lam",              # Lambda weighting parameter for n-step / lambda-return targets
    "lr",               # Optimizer learning rate (held constant across tasks; step size alpha_t)
    "rollout_len",      # Rollout length T: environment steps collected per parallel env before an update
    "epochs",           # Number of passes over the collected I*T rollout per update (Alg.1, line[11])
    "minibatches",      # Number of minibatches per epoch (Alg. 1, line [12])
    "eps_start",        # Initial exploration rate epsilon at the start of training 
    "eps_end",          # Final exploration rate epsilon after decay completes
    "eps_decay_steps",  # Number of global environment steps over which epsilon decays linearly
    "max_grad_norm",    # Maximum gradient norm for clipping (project robustness addition; not in Alg. 1)
}

def lambda_returns(r, q_max, terminated, truncated, gamma, lam):
    """
    Computes the λ-return targets R^λ_t backward over a rollout (paper Sec. 4, Alg. 1 line [10]):
        R^{λ,i}_t = r^i_t + γ[λ R^{λ,i}_{t+1} + (1 - λ) max_{a'} Q_φ(s^i_{t+1}, a')]
        R^{λ,i}_t = r^i_t                       if s^i_t is terminal
    A truncated step (time limit or task-boundary cut) bootstraps from max_{a'} Q_φ(s_{t+1}, a')
    without mixing in R^{λ}_{t+1}, because the next step belongs to a different episode; this is our
    extension, since the paper's pseudocode only covers terminal states. The last step uses 
    R^{λ,i}_{T - 1} = r + γ max_{a'} Q_φ(s_T, a'), which is what the recursion gives when it starts from 
    R^λ_T = max_{a'} Q_φ(s_T, a').

    Args: 
        r (torch.Tensor): Rewards r^i_t, shape [T, I].
        q_max (torch.Tensor): max_{a'} Q_φ(s^i_{t+1}, a') for every step, shape [T, I].
        terminated (torch.Tensor): Bool, True where s_t is terminal, shape [T, I].
        truncated (torch.Tensor): Bool, True where the episode was cut short, shape [T, I].
        gamma (float): Discount factor γ.
        lam (float): λ, in [0, 1].

    Returns: 
        torch.Tensor: Targets R^{λ,i}_t, shape [T, I].
    """
    T = r.shape[0]                                  # Rollout length T along the time dimension
    not_term = (~terminated).float()                # Zero out future return on true terminal states ("R_t^lambda = r_t if s_t is a terminal state")
    done = terminated | truncated                   # Cut R_{t+1}^lambda mixing on both terminal and truncated boundaries
    R_lam = torch.zeros_like(r)                     # Output tensor of shape [T, I] to hold R^{lambda, i}_t

    # Walk backward so R^{lambda, i}_{t+1} is already computed when R^{lambda, i}_t is evaluated
    for t in reversed(range(T)):
        if t == T - 1: 
            # Last step of rollout: bootstrap directly from max_{a'} Q_phi(s_T, a')
            cont = q_max[t]
        else: 
            # Mix lambda * R^{lambda, i}_{t+1} + (1 - lambda) * max_{a'} Q_phi(s_{t+1}, a'), or bootstrap
            # only at episode end
            cont = torch.where(done[t], q_max[t], lam * R_lam[t + 1] + (1 - lam) * q_max[t])

        R_lam[t] = r[t] + gamma * not_term[t] * cont            # Bellman lambda-return target for step t (Alg. 1, line [10])

    # Return the backward-computed lambda-return targets across all T steps and I envs
    return R_lam


class PQN(Algorithm):
    """
    PQN with an optionally symmetrized Q-network.
    """
    def __init__(self, cfg, symmetry, seed):
        """
        Reads hyperparameters from cfg.algo_kwargs, builds the Q-network and a RAdam
        optimizer, and seeds the exploration RNG.

        Args: 
            cfg (Config): Experiment configuration.
            symmetry (Symmetry): reflection symmetry of the environment.
            seed (int): seed for network initialization and exploration.

        Returns: 
            None 
        """
        super().__init__(cfg, symmetry, seed) 
        kw = cfg.algo_kwargs
        unknown = set(kw) - _KNOWN_KWARGS
        if unknown: 
            raise ValueError(f"unknown PQN hyperparameters: {sorted(unknown)}")

        # Defaults are starting points to tune on task 0; they are not taken 
        # from the paper's appendix.
        self.rollout_len = kw.get("rollout_len", 32)                # T: env steps per rollout, per environment
        self.lr = kw.get("lr", 1e-3)                                # alpha_t (held constant) 
        self.gamma = kw.get("gamma", 0.99)                          # gamma
        self.lam = kw.get("lam", 0.65)                              # lambda
        # I = cfg.num_envs; phi = self.q.parameters(); Q_phi = self.q (Alg.1, line [1])
        self.epochs = kw.get("epochs", 2)                           # outer loop count over the rollout batch (Alg. 1, line [11])
        self.minibatches = kw.get("minibatches", 4)                 # inner loop count splitting I*T into minibatches (Alg. 1, line [12])
        self.eps_start = kw.get("eps_start", 1.0)                   # initial epsilon for epsilon-greedy exploration (Alg. 1, line [5])
        self.eps_end = kw.get("eps_end", 0.05)                      # asymptotic floor for epsilon
        self.eps_decay_steps = kw.get("eps_decay_steps", 20_000)    # steps over which epsilon decays linearly
        self.max_grad_norm = kw.get("max_grad_norm", 10.0)          # clip threshold for gradient L2 norm

        # Warn if LayerNorm is disabled since PQN's stability relies on network normalization 
        if not cfg.layer_norm: 
            warnings.warn("PQN is normally run with layer_norm=true; this run has it off.")

        # Build Q_phi and its optimizer (shared with reinit_learner so the two cannot
        # drift apart)
        self._build_learner(seed) 

        # RNG for epsilon-greedy exploration draws (Alg. 1, line [5])
        self.rng = np.random.default_rng(seed) 

        # Cumulative environment steps across all I parallel envs (Alg. 1, line [2], [7])
        self.env_steps = 0

        # Temporary rollout storage of up to I*T transitions (no replay buffer; Alg. 1, lines [6]-[13])
        self.buffer = []

    def epsilon(self) -> float: 
        """
        Current exploration rate: linear decay from eps_start to eps_end over the first eps_decay_steps
        environment steps, then constant.

        Args: 
            None

        Returns: 
            float: probability of taking a uniformly random action.
        """
        # Fraction of decay schedule completed, capped at 1.0
        frac = min(1.0, self.env_steps / self.eps_decay_steps)

        # Return linearly decayed exploration probability epsilon
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    @torch.no_grad()
    def choose_action(self, obs, deterministic: bool = False):
        """
        Epsilon-greedy action for every environment (Alg. 1, line [5]: the exploration policy)
        pi_Explore is epsilon-greedy in the paper.

        Args: 
            obs (np.ndarray): observations, shape [N, obs_dim], float32.
            deterministic (bool): if True, always take the greedy action.

        Returns: 
            np.ndarray: Integer actions, shape [N].
        """
        # Evaluate Q_phi(s^i_t, .) for all parallel environment (Alg 1. line [4]) 
        q = self.q(torch.as_tensor(obs, dtype=torch.float32)) 

        # Greedy action argmax_a Q_phi(s^i_t, a) per environment 
        greedy = q.argmax(dim=1).numpy()

        if deterministic: 
            # Return greedy actions directly without exploration 
            return greedy

        # Draw independent exploration masks per environment using current epsilon (Alg. 1, lines [4]-[5])
        explore = self.rng.random(len(greedy)) < self.epsilon()

        # Uniform random action for exploratory steps (Alg. 1, line [5])
        random_a = self.rng.integers(self.sym.n_actions, size = len(greedy))

        # Return a^i_t ~ pi_Explore(s^i_t) for each parallel environment (Alg. 1, line [5])
        return np.where(explore, random_a, greedy)

    def observe(self, tr: dict) -> None: 
        """
        Stores one environment step for all N envs and advances the step counter
        (Alg. 1, lines [6]-[8]: collect (s, a, r, s') from every parallel environment).

        Args: 
            tr (dict): obs, action, reward, terminated, truncated, next_obs (each [N, ...]).

        Returns: 
            None
        """
        # Advance global step counter by number of parallel envs I (Alg. 1, lines [4], [7])
        self.env_steps += len(tr["obs"])

        # Copy arrays so later in-place changes by the runner cannot corrupt the buffer (Alg. 1, lines [6]-[8])
        self.buffer.append({k: np.array(v, copy = True) for k, v in tr.items()})

    def update(self) -> dict: 
        """
        Alg 1. lines [9]-[16]. Once T steps have been collected from all I environments (t mod T = 0), 
        computes R^{λ, i}_{t - 1} ... R^{λ, i}_{t - T} (line [10]), then for a number of epochs and 
        minibatches takes gradient steps on (1 / 2b) ∑_{i,t∈B} (R^{λ,i}_t - Q_φ(x^i_t))^2 (lines [11]-[14]),
        and empties the buffer (there is no replay).

        Args: 
            None

        Returns: 
            dict: loss, q_mean, target_mean, and epsilon after a training phase; {} otherwise.
        """
        if len(self.buffer) < self.rollout_len:        # Alg 1. line [9]: wait until T steps are collected ("if t mod T = 0") 
            # Return empty metrics dict when fewer than T rollout steps have been collected
            return {}

        # Stack per-step dicts into [T, I, ...] tensors and clear the rollout buffer (Alg. 1, lines [6]-[10])
        data = {k: torch.as_tensor(np.stack([b_[k] for b_ in self.buffer])) for k in self.buffer[0]}

        # Discard rollout immediately after consumption; no replay buffer
        self.buffer = []

        # T = rollout length, I = number of parallel environments (Alg. 1, lines [4], [9])
        T, I = data["reward"].shape

        with torch.no_grad():
            # Compute max_{a'} Q_phi(s^i_{t+1}, a') from the live Q_phi network (no target network) 
            q_max = self.q(data["next_obs"].reshape(T * I, -1).float()).max(dim=1).values.reshape(T, I)

            # Alg. 1 line [10]: compute R^{lambda, i}_{t-1} down to R^{lambda, i}_{t-T} backward in time
            R_lam = lambda_returns(data["reward"].float(), q_max, data["terminated"], data["truncated"], self.gamma, self.lam)

        # Flatten [T, I] transitions into a batch of I * T state-action pairs x^i_t = (s^i_t, a^i_t) (Alg. 1, line [13])
        s = data["obs"].reshape(T * I, -1).float()
        a = data["action"].reshape(T * I).long()
        R = R_lam.reshape(T * I) 

        if self.cfg.augment: 
            # Reflection augmentation: the mirrored pair (R s, P a) has the same return, so it reuses the same target
            s = torch.cat([s, self.sym.reflect_obs(s)])
            a = torch.cat([a, self.sym.reflect_action(a)])
            R = torch.cat([R, R])

        # Track the loss and mean Q-value of every minibatch so both metrics cover the same data
        losses, q_means = [], []
        # Total samples in epoch (I * T unaugmented, or 2*I*T with symmetry augmentation) 
        n = len(R) 
        # Alg. 1 line [11]: repeat passes over the rollout batch ("for number of epochs")
        for _ in range(self.epochs):           
            # Alg 1. lines [12]-[13]: shuffle indices and partition into minibatches B of size b
            for B in torch.randperm(n).chunk(self.minibatches):
                # b = size of this minibatch (b <= I*T; the last chunk an be smaller)
                b = len(B)

                # Evaluate Q_phi(x^i_t) = Q_phi(s^i_t, a^i_t) for each sample in minibatch B (Alg. 1, line [14])
                Q_x = self.q(s[B]).gather(1, a[B].unsqueeze(1)).squeeze(1)

                # Alg 1. line [14] objective: (1 / 2b) sum_{i, t in B} (R^{lambda, i}_t - Q_phi(x^i_t))^2, minimized
                loss = ((R[B] - Q_x) ** 2).sum() / (2 * b)

                # Reset gradients before backward pass
                self.opt.zero_grad()

                # Compute gradient nabla_phi of the objective above (Alg. 1, line [14])
                loss.backward()

                # Gradient clipping is our addition for robustness, not part of the pseudocode (ref. Alg. 1, line [14])
                torch.nn.utils.clip_grad_norm_(self.q.parameters(), self.max_grad_norm)

                # Apply optimizer step with learning rate lr (alpha_t held constant; Alg. 1, line [14])
                self.opt.step()
                q_means.append(Q_x.mean().item())
                losses.append(loss.item())

        # Return summary training statistics after completing all epochs and minibatches (Alg. 1, lines [11]-[16])
        return {
            "loss": float(np.mean(losses)),
            "q_mean": float(np.mean(q_means)),
            "target_mean": float(R.mean().item()),
            "epsilon": self.epsilon(),
        }

    def networks(self) -> dict: 
        """
        Exposes the Q-network for plasticity diagnostics and ReDo.

        Args: 
            None

        Returns: 
            dict: {"q": the Q-network}.
        """
        # Return Q_phi network dictionary for diagnostics and ReDo
        return {"q": self.q}


    def optimizers(self) -> list: 
        """
        Exposes the optimizer so ReDo can reset its state for reinitialized weights.

        Args: 
            None

        Returns: 
            list: [the RAdam optimizer].
        """
        # Return active optimizer list so ReDo can reset optimizer state
        return [self.opt]

    def _build_learner(self, seed: int) -> None: 
        """
        Builds the Q-network and its optimizers from a seed. 

        Args: 
            seed (int): seed for the network weights. 

        Returns: 
            None
        """
        # Seed before building Q_phi so network weights phi are deterministic for 
        # a given seed (Alg. 1, line [1])
        torch.manual_seed(seed) 
        self.q = self.build_net("action", role="critic")        # Q_phi network outputting action values [B, n_actions] (Alg. 1, line [1])

        # Paper Appendix C: rectified Adam is used across experiments
        self.opt = torch.optim.RAdam(self.q.parameters(), lr = self.lr) 

    def reinit_learner(self, seed: int) -> None: 
        """
        Gives PQN a new Q-network and optimizer. 

        Keeps env_steps, so epsilon does not jump back to eps_start, 
        and keeps the exploration RNG. Clears the rollout buffer so the
        new network never trains on the previous task's transitions. 

        Args: 
            seed (int): seed for the new network weights. 

        Returns: 
            None
        """
        self._build_learner(seed) 
        self.buffer = []