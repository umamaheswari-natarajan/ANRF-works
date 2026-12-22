import json
import os
import random
import time
import warnings
from collections import deque
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium.envs.registration import register, registry
from torch.utils.tensorboard import SummaryWriter

try:
    import gymnasium_robotics  # Registers PointMaze and Fetch environments
except ImportError:
    pass
from gymnasium.envs.toy_text.frozen_lake import generate_random_map
from collections import deque
class FrozenLakePotentialShapingWrapper(gym.Wrapper):
    """Start-anchored BFS progress shaping with Phi = 0 on goals and holes (episodic policy invariance, Grzes 2017)."""

    def __init__(self, env, gamma=0.99, shaping_scale=0.5):
        super().__init__(env)
        self.gamma = gamma
        self.shaping_scale = shaping_scale

        desc = np.asarray(self.env.unwrapped.desc, dtype="U1")
        self.nrow, self.ncol = desc.shape
        self.potentials = self._compute_bfs_potentials(desc)
        self.last_obs = 0

    def _compute_bfs_potentials(self, desc):
        dists = np.full((self.nrow, self.ncol), np.inf, dtype=np.float32)
        queue = deque()

        for r, c in np.argwhere(desc == "G"):
            dists[r, c] = 0.0
            queue.append((int(r), int(c)))

        while queue:
            r, c = queue.popleft()
            next_dist = dists[r, c] + 1.0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.nrow and 0 <= nc < self.ncol:
                    if desc[nr, nc] != "H" and next_dist < dists[nr, nc]:
                        dists[nr, nc] = next_dist
                        queue.append((nr, nc))

        start_coords = np.argwhere(desc == "S")
        sr, sc = tuple(start_coords[0]) if len(start_coords) > 0 else (0, 0)
        start_dist = float(dists[sr, sc]) if np.isfinite(dists[sr, sc]) else 1.0
        start_dist = max(start_dist, 1.0)

        potentials = np.zeros(self.nrow * self.ncol, dtype=np.float32)
        for r in range(self.nrow):
            for c in range(self.ncol):
                if np.isfinite(dists[r, c]):
                    idx = r * self.ncol + c
                    progress = max(0.0, (start_dist - dists[r, c]) / start_dist)
                    potentials[idx] = self.shaping_scale * progress
                else:
                    # Holes inherit average neighbor potential so stepping onto a hole
                    # does not create a massive artificial -Phi(s) cliff penalty
                    nbr_vals = []
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.nrow and 0 <= nc < self.ncol and np.isfinite(dists[nr, nc]):
                            prog = max(0.0, (start_dist - dists[nr, nc]) / start_dist)
                            nbr_vals.append(self.shaping_scale * prog)
                    potentials[r * self.ncol + c] = float(np.mean(nbr_vals)) if nbr_vals else 0.0

        # Phi must vanish on absorbing states, otherwise gamma^T * Phi(s_T) changes the optimal policy.
        potentials[(desc == "G").ravel() | (desc == "H").ravel()] = 0.0
        return potentials

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_obs = int(obs)
        return obs, info

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        phi_curr = float(self.potentials[self.last_obs])
        phi_next = float(self.potentials[int(next_obs)])

        shaping = self.gamma * phi_next - phi_curr
        shaped_reward = float(reward) + shaping

        info["raw_reward"] = float(reward)
        info["shaping_reward"] = shaping
        self.last_obs = int(next_obs)
        return next_obs, shaped_reward, terminated, truncated, info

def make_shaped_frozenlake(desc, is_slippery=True, gamma=0.99, shaping_scale=1.0, render_mode=None):
    base_env = gym.make("FrozenLake-v1", desc=desc, is_slippery=is_slippery, render_mode=render_mode)
    return FrozenLakePotentialShapingWrapper(base_env, gamma=gamma, shaping_scale=shaping_scale)


# p=0.92 keeps 2-tile-wide corridors navigable under 2/3 perpendicular slip
FROZENLAKE_16X16_SLIPPERY_MAP = generate_random_map(size=16, p=0.92, seed=42)

register(
    id="FrozenLake16x16Shaped-v0",
    entry_point=make_shaped_frozenlake,
    max_episode_steps=600,
    kwargs={
        "desc": FROZENLAKE_16X16_SLIPPERY_MAP,
        "is_slippery": True,
        "gamma": 0.99,
        "shaping_scale": 1.0,
    },
)
# ==============================================================================
# 1. MINATAR GYMNASIUM WRAPPER & REGISTRATION
# ==============================================================================

class MinAtarGymnasiumWrapper(gym.Env):
    """Wraps native MinAtar environments to conform to the Gymnasium v1.0+ API."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, game_name: str, sticky_action_prob: float = 0.1, difficulty_ramping: bool = True, render_mode=None):
        super().__init__()
        from minatar import Environment

        self.game_name = game_name
        self.render_mode = render_mode
        self.game = Environment(
            env_name=game_name,
            sticky_action_prob=sticky_action_prob,
            difficulty_ramping=difficulty_ramping,
        )
        state_shape = tuple(self.game.state_shape())
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=state_shape, dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(self.game.num_actions())

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.game.seed(int(seed))
        self.game.reset()
        obs = self.game.state().astype(np.float32)
        return obs, {}

    def step(self, action):
        reward, terminated = self.game.act(int(action))
        obs = self.game.state().astype(np.float32)
        return obs, float(reward), bool(terminated), False, {}


def register_minatar_envs():
    """Registers all 5 MinAtar games under CustomMinAtar<Game>-v0 with native episode lengths."""
    games = ["freeway", "space_invaders", "asterix", "breakout", "seaquest"]
    for game in games:
        env_id = f"CustomMinAtar{game.capitalize()}-v0"
        if env_id not in registry:
            register(
                id=env_id,
                entry_point=MinAtarGymnasiumWrapper,
                kwargs={"game_name": game},
            )


register_minatar_envs()


# ==============================================================================
# 2. MULTI-MODAL OBSERVATION & ACTION WRAPPERS
# ==============================================================================

class DiscretizeActionWrapper(gym.ActionWrapper):
    """Maps 5 discrete cardinal actions onto a 2D continuous Box action space."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        assert isinstance(env.action_space, gym.spaces.Box), "Expected continuous Box action space."
        self.low = np.asarray(env.action_space.low, dtype=np.float32)
        self.high = np.asarray(env.action_space.high, dtype=np.float32)
        self.cardinal_actions = np.array(
            [
                [1.0, 0.0],   # 0: Right
                [-1.0, 0.0],  # 1: Left
                [0.0, 1.0],   # 2: Up
                [0.0, -1.0],  # 3: Down
                [0.0, 0.0],   # 4: Stop
            ],
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Discrete(len(self.cardinal_actions))

    def action(self, act: int) -> np.ndarray:
        raw = self.cardinal_actions[int(act)]
        out = np.zeros_like(self.high, dtype=np.float32)
        dim = min(len(out), len(raw))
        out[:dim] = raw[:dim]
        return np.clip(out, self.low, self.high)


def get_dict_keys(obs_space: gym.spaces.Dict):
    """Canonical key ordering for goal-conditioned Dict observation spaces."""
    preferred = ["observation", "achieved_goal", "desired_goal"]
    keys = [k for k in preferred if k in obs_space.spaces]
    keys.extend(sorted(k for k in obs_space.spaces if k not in keys))
    return keys


def flatten_dict_batch(obs_dict: dict, keys: list) -> np.ndarray:
    """Flattens a batched Dict observation from SyncVectorEnv into [N, D_total]."""
    parts = [np.asarray(obs_dict[k], dtype=np.float32).reshape(len(obs_dict[k]), -1) for k in keys]
    return np.concatenate(parts, axis=-1)


def flatten_dict_single(obs_dict: dict, keys: list) -> np.ndarray:
    """Flattens a single-environment Dict observation into [D_total]."""
    parts = [np.asarray(obs_dict[k], dtype=np.float32).reshape(-1) for k in keys]
    return np.concatenate(parts, axis=-1)


def extract_final_observations(next_infos: dict, next_obs_flat: np.ndarray, is_dict: bool, dict_keys: list) -> np.ndarray:
    """Extracts true pre-reset terminal observations across Gymnasium SyncVectorEnv versions."""
    terminal_obs = next_obs_flat.copy()
    if "final_observation" not in next_infos:
        return terminal_obs

    final_obs_arr = next_infos["final_observation"]
    final_mask = next_infos.get("_final_observation", None)

    for i in range(len(terminal_obs)):
        has_final = final_mask[i] if final_mask is not None else (final_obs_arr[i] is not None)
        if has_final and final_obs_arr[i] is not None:
            if is_dict:
                terminal_obs[i] = flatten_dict_single(final_obs_arr[i], dict_keys)
            else:
                terminal_obs[i] = np.asarray(final_obs_arr[i])
    return terminal_obs


# ==============================================================================
# 3. REPLAY BUFFERS (UNIFORM & PRIORITIZED EXPERIENCE REPLAY)
# ==============================================================================

class SumTree:
    """Binary segment tree for O(log N) Prioritized Experience Replay sampling."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.tree = np.zeros(2 * self.capacity - 1, dtype=np.float64)

    def update(self, data_idx: int, priority: float):
        tree_idx = data_idx + self.capacity - 1
        delta = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        while tree_idx > 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += delta

    def get(self, value: float):
        parent = 0
        while True:
            left = 2 * parent + 1
            right = left + 1
            if left >= len(self.tree):
                leaf = parent
                break
            if value <= self.tree[left]:
                parent = left
            else:
                value -= self.tree[left]
                parent = right
        data_idx = leaf - self.capacity + 1
        return data_idx, self.tree[leaf]

    @property
    def total(self) -> float:
        return float(self.tree[0])


class TensorReplayBuffer:
    """Pre-allocated replay buffer supporting both Uniform and SumTree PER sampling."""

    def __init__(
        self,
        capacity: int,
        obs_storage_shape: tuple,
        is_discrete: bool,
        device: torch.device,
        use_per: bool = False,
        per_alpha: float = 0.5,
    ):
        self.capacity = int(capacity)
        self.device = device
        self.is_discrete = is_discrete
        self.use_per = use_per
        self.per_alpha = per_alpha

        obs_dtype = np.int64 if is_discrete else np.float32
        self.states = np.zeros((self.capacity, *obs_storage_shape), dtype=obs_dtype)
        self.next_states = np.zeros((self.capacity, *obs_storage_shape), dtype=obs_dtype)
        self.actions = np.zeros((self.capacity, 1), dtype=np.int64)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)
        self.gamma_pows = np.zeros((self.capacity, 1), dtype=np.float32)

        self.ptr = 0
        self.size = 0

        if self.use_per:
            self.sum_tree = SumTree(self.capacity)
            self.max_priority = 1.0

    def add(self, state, action, reward, next_state, done, gamma_pow):
        idx = self.ptr
        self.states[idx] = state
        self.actions[idx, 0] = action
        self.rewards[idx, 0] = reward
        self.next_states[idx] = next_state
        self.dones[idx, 0] = float(done)
        self.gamma_pows[idx, 0] = gamma_pow

        if self.use_per:
            self.sum_tree.update(idx, self.max_priority ** self.per_alpha)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float = 0.4):
        if not self.use_per:
            idxs = np.random.randint(0, self.size, size=batch_size)
            weights = torch.ones((batch_size, 1), dtype=torch.float32, device=self.device)
        else:
            idxs = np.zeros(batch_size, dtype=np.int64)
            priorities = np.zeros(batch_size, dtype=np.float64)
            total_p = max(self.sum_tree.total, 1e-8)
            segment = total_p / batch_size

            for i in range(batch_size):
                low = segment * i
                high = segment * (i + 1)
                val = np.random.uniform(low, high)
                data_idx, p = self.sum_tree.get(val)
                data_idx = min(max(data_idx, 0), self.size - 1)
                idxs[i] = data_idx
                priorities[i] = max(p, 1e-8)

            probs = priorities / total_p
            is_weights = (self.size * probs) ** (-beta)
            is_weights /= max(is_weights.max(), 1e-8)
            weights = torch.as_tensor(is_weights, dtype=torch.float32, device=self.device).unsqueeze(1)

        s_dtype = torch.long if self.is_discrete else torch.float32
        states_t = torch.as_tensor(self.states[idxs], dtype=s_dtype, device=self.device)
        next_states_t = torch.as_tensor(self.next_states[idxs], dtype=s_dtype, device=self.device)
        actions_t = torch.as_tensor(self.actions[idxs], dtype=torch.long, device=self.device)
        rewards_t = torch.as_tensor(self.rewards[idxs], dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(self.dones[idxs], dtype=torch.float32, device=self.device)
        gamma_pows_t = torch.as_tensor(self.gamma_pows[idxs], dtype=torch.float32, device=self.device)

        return states_t, actions_t, rewards_t, next_states_t, dones_t, gamma_pows_t, idxs, weights

    def update_priorities(self, idxs: np.ndarray, td_errors: np.ndarray):
        if not self.use_per:
            return
        clipped = np.abs(td_errors).reshape(-1) + 1e-6
        for idx, err in zip(idxs, clipped):
            self.sum_tree.update(int(idx), float(err) ** self.per_alpha)
            if err > self.max_priority:
                self.max_priority = float(err)

    def __len__(self) -> int:
        return self.size


# ==============================================================================
# 4. MODALITY-ADAPTIVE Q-NETWORK (CNN / MLP + DUELING + HADAMARD PERTURBATION)
# ==============================================================================

class QNetwork(nn.Module):
    """Modality-adaptive Q-Network supporting CNN/MLP extractors, Dueling heads, and Hadamard feature noise."""

    def __init__(
        self,
        input_shape: tuple,
        num_actions: int,
        hidden_size: int = 256,
        use_dueling: bool = False,
        use_layernorm: bool = False,
    ):
        super().__init__()
        self.input_shape = input_shape
        self.num_actions = num_actions
        self.hidden_size = hidden_size
        self.use_dueling = use_dueling
        self.use_layernorm = use_layernorm
        self.is_cnn = len(input_shape) == 3

        if self.is_cnn:
            h, w, c = input_shape
            self.conv = nn.Conv2d(c, 16, kernel_size=3, stride=1)
            conv_out_dim = 16 * (h - 2) * (w - 2)
            self.fc1 = nn.Linear(conv_out_dim, hidden_size)
        else:
            in_dim = int(input_shape[0])
            self.fc1 = nn.Linear(in_dim, hidden_size)
            self.fc2 = nn.Linear(hidden_size, hidden_size)

        if self.use_layernorm:
            self.ln = nn.LayerNorm(hidden_size)

        if self.use_dueling:
            self.value_stream = nn.Linear(hidden_size, 1)
            self.advantage_stream = nn.Linear(hidden_size, num_actions)
        else:
            self.final_layer = nn.Linear(hidden_size, num_actions)

    def forward(self, x: torch.Tensor, explore_sigma: float = 0.0):
        if self.is_cnn:
            x = x.permute(0, 3, 1, 2).contiguous()
            x = F.relu(self.conv(x))
            x = x.reshape(x.size(0), -1)
            features = F.relu(self.fc1(x))
        else:
            features = F.relu(self.fc2(F.relu(self.fc1(x))))

        if self.use_layernorm:
            features = self.ln(features)

        phi = features

        if explore_sigma > 0.0:
            noise = torch.randn_like(features) * explore_sigma
            perturbed_features = features * (1.0 + noise)
        else:
            perturbed_features = features

        if self.use_dueling:
            values = self.value_stream(perturbed_features)
            advantages = self.advantage_stream(perturbed_features)
            q_values = values + (advantages - advantages.mean(dim=1, keepdim=True))
        else:
            q_values = self.final_layer(perturbed_features)

        return q_values, phi


# ==============================================================================
# 5. SIGMA ANNEALING & HADAMARD LOSS COMPUTATION
# ==============================================================================

def compute_annealed_sigma(moving_avg_return: float, cfg: dict, step_fraction: float = 0.0) -> float:
    """Return-driven exponential sigma annealing with gated step-progress fallback."""
    if "EXPLORATION_SIGMA_START" not in cfg:
        return float(cfg.get("EXPLORATION_SIGMA", 0.0))

    if "BASELINE_RETURN" not in cfg:
        raise ValueError("BASELINE_RETURN must be set when EXPLORATION_SIGMA_START is used")
    r_base = cfg["BASELINE_RETURN"]
    r_target = cfg["SOLVED_AVG_RETURN"]
    sigma_start = cfg["EXPLORATION_SIGMA_START"]
    sigma_end = cfg.get("EXPLORATION_SIGMA_END", 0.01)

    ret_progress = float(np.clip((moving_avg_return - r_base) / (r_target - r_base + 1e-8), 0.0, 1.0))

    if cfg.get("SIGMA_STEP_FALLBACK", False):
        progress = max(ret_progress, 0.5 * step_fraction)
    else:
        progress = ret_progress

    decay_rate = 5.0
    return float(sigma_end + (sigma_start - sigma_end) * np.exp(-decay_rate * progress))


def compute_batch_loss(
    policy_net: QNetwork,
    target_net: QNetwork,
    batch: tuple,
    input_shape: tuple,
    is_discrete: bool,
    train_sigma: float,
    use_hadamard: bool,
    bias_weight: float = 1.0,
    online_reg_weight: float = 1.0,
):
    """Computes Double DQN MSE loss plus decoupled online and terminal-masked target Hadamard terms."""
    states, actions, rewards, next_states, dones, gamma_pows, idxs, weights = batch

    if is_discrete:
        states = F.one_hot(states.squeeze(1), num_classes=input_shape[0]).to(torch.float32)
        next_states = F.one_hot(next_states.squeeze(1), num_classes=input_shape[0]).to(torch.float32)

    q_values_all, phi_s = policy_net(states, explore_sigma=0.0)
    q_values = q_values_all.gather(1, actions)

    with torch.no_grad():
        next_policy_q, _ = policy_net(next_states, explore_sigma=0.0)
        best_next_actions = next_policy_q.argmax(dim=1, keepdim=True)

        next_target_q_all, phi_next_s = target_net(next_states, explore_sigma=0.0)
        next_q = next_target_q_all.gather(1, best_next_actions)
        target = rewards + gamma_pows * next_q * (1.0 - dones)

    delta = target - q_values
    abs_delta = torch.abs(delta)
    td_errors = abs_delta.detach()

    clean_loss = delta ** 2

    if not use_hadamard or train_sigma <= 0.0:
        weighted_loss = (clean_loss * weights).mean()
        diag = {
            "td_mse": clean_loss.mean().item(),
            "online_reg": 0.0,
            "bias_term": 0.0,
            "q_mean": q_values.mean().item(),
            "kappa_m1_med": 0.0,
            "kappa_m1_p99": 0.0,
        }
        return weighted_loss, q_values, target, td_errors, diag

    # 1. Scale-invariant ONLINE feature-spreading penalty (decoupled via online_reg_weight)
    if online_reg_weight > 0.0:
        if policy_net.use_dueling:
            w_v_on = policy_net.value_stream.weight
            w_a_on = policy_net.advantage_stream.weight
            w_eff_on = w_v_on + w_a_on - w_a_on.mean(dim=0, keepdim=True)
            w_act_on = w_eff_on[actions.squeeze(1)]
        else:
            w_act_on = policy_net.final_layer.weight[actions.squeeze(1)]

        online_raw_var = torch.sum((phi_s * w_act_on) ** 2, dim=1, keepdim=True)
        online_norm_var = online_raw_var / (q_values.detach().pow(2) + 1.0)
        online_reg = online_reg_weight * (train_sigma ** 2) * online_norm_var
    else:
        online_reg = torch.zeros_like(clean_loss)

    # 2. Scale-invariant TARGET uncertainty weighting at greedy action a* (masked on terminal states)
    with torch.no_grad():
        if target_net.use_dueling:
            w_v = target_net.value_stream.weight
            w_a = target_net.advantage_stream.weight
            w_eff = w_v + w_a - w_a.mean(dim=0, keepdim=True)
            w_best = w_eff[best_next_actions.squeeze(1)]
        else:
            w_best = target_net.final_layer.weight[best_next_actions.squeeze(1)]

        raw_var_sum = torch.sum((phi_next_s * w_best) ** 2, dim=1, keepdim=True)
        norm_var_sum = (raw_var_sum / (next_q.pow(2) + 1.0)) * (1.0 - dones)

    smooth_delta = F.smooth_l1_loss(q_values, target, reduction="none", beta=1.0)
    bias_term = bias_weight * (
        2.0 * gamma_pows * train_sigma * smooth_delta * torch.sqrt(norm_var_sum + 1e-8)
    )

    with torch.no_grad():  # kappa_t - 1 = lambda_target * gamma_m * sigma * clip(d,-1,1)/d * sqrt(S_target)
        clip_ratio = torch.clamp(1.0 / abs_delta.clamp_min(1e-8), max=1.0)
        kappa_m1 = bias_weight * gamma_pows * train_sigma * clip_ratio * torch.sqrt(norm_var_sum + 1e-8)
        live = (dones < 0.5).squeeze(1)
        kappa_live = kappa_m1.squeeze(1)[live] if bool(live.any()) else kappa_m1.squeeze(1)

    total_loss = clean_loss + online_reg + bias_term
    weighted_loss = (total_loss * weights).mean()

    diag = {
        "td_mse": clean_loss.mean().item(),
        "online_reg": online_reg.mean().item(),
        "bias_term": bias_term.mean().item(),
        "q_mean": q_values.mean().item(),
        "kappa_m1_med": kappa_live.median().item(),
        "kappa_m1_p99": torch.quantile(kappa_live, 0.99).item(),
    }
    return weighted_loss, q_values, target, td_errors, diag


# ==============================================================================
# 5b. GREEDY EVALUATION (no epsilon, no feature noise)
# ==============================================================================

def make_eval_env(env_name: str, env_kwargs: dict):
    env = gym.make(env_name, **env_kwargs)
    if isinstance(env.action_space, gym.spaces.Box):
        env = DiscretizeActionWrapper(env)
    return env


@torch.no_grad()
def evaluate_policy(policy_net, env, n_episodes, seed, is_discrete, is_dict, dict_keys, input_shape, device, max_steps=10_000):
    """Greedy rollouts with epsilon = 0 and sigma = 0; returns TRUE environment returns (info['raw_reward'] if present)."""
    returns = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed) if ep == 0 else env.reset()
        ep_ret, done, steps = 0.0, False, 0
        while not done and steps < max_steps:
            if is_discrete:
                x = F.one_hot(torch.as_tensor([int(obs)], dtype=torch.long, device=device), num_classes=input_shape[0]).float()
            else:
                arr = flatten_dict_single(obs, dict_keys) if is_dict else np.asarray(obs, dtype=np.float32)
                x = torch.as_tensor(arr, dtype=torch.float32, device=device).unsqueeze(0)
            action = int(policy_net(x, explore_sigma=0.0)[0].argmax(dim=1).item())
            obs, r, term, trunc, info = env.step(action)
            ep_ret += float(info.get("raw_reward", r))
            done = bool(term or trunc)
            steps += 1
        returns.append(ep_ret)
    return float(np.mean(returns)), float(np.std(returns))


# ==============================================================================
# 6. PLOTTING & MULTI-SEED AGGREGATION
# ==============================================================================

def save_training_plot(seed_histories: dict, cfg: dict, output_dir: Path):
    """Generates multi-seed mean +/- std learning curves aligned by frames or episodes."""
    if not seed_histories:
        return

    plot_by_frames = cfg.get("PLOT_BY_FRAMES", True)
    plt.figure(figsize=(10, 6))

    curves = []
    x_grid = None

    if plot_by_frames:
        max_frames = max(
            (hist["frames"][-1] for hist in seed_histories.values() if len(hist["frames"]) > 0),
            default=0,
        )
        if max_frames <= 0:
            plt.close()
            return
        x_grid = np.linspace(0, max_frames, num=300)
        for seed, hist in sorted(seed_histories.items()):
            if len(hist["frames"]) < 2:
                continue
            y_interp = np.interp(x_grid, hist["frames"], hist["avg100"], left=np.nan, right=np.nan)
            curves.append(y_interp)
            plt.plot(hist["frames"], hist["avg100"], alpha=0.25, linewidth=1.0, label=f"Seed {seed}")
        xlabel = "Environment Frames"
    else:
        min_eps = min(
            (len(hist["avg100"]) for hist in seed_histories.values() if len(hist["avg100"]) > 0),
            default=0,
        )
        if min_eps < 2:
            plt.close()
            return
        x_grid = np.arange(1, min_eps + 1)
        for seed, hist in sorted(seed_histories.items()):
            y_vals = np.asarray(hist["avg100"][:min_eps], dtype=np.float32)
            curves.append(y_vals)
            plt.plot(x_grid, y_vals, alpha=0.25, linewidth=1.0, label=f"Seed {seed}")
        xlabel = "Episodes"

    if curves:
        stacked = np.vstack(curves)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_curve = np.nanmean(stacked, axis=0)
            std_curve = np.nanstd(stacked, axis=0)
        plt.plot(x_grid, mean_curve, color="#1f77b4", linewidth=2.2, label="Mean Avg100")
        plt.fill_between(x_grid, mean_curve - std_curve, mean_curve + std_curve, color="#1f77b4", alpha=0.18)

    if "SOLVED_AVG_RETURN" in cfg:
        plt.axhline(cfg["SOLVED_AVG_RETURN"], color="green", linestyle="--", linewidth=1.2, label="Solved Target")

    plt.title(f"{cfg['TAG']} ({cfg['ENV_NAME']})")
    plt.xlabel(xlabel)
    plt.ylabel("100-Episode Moving Average Return")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / f"{cfg['TAG']}_learning_curve.png", dpi=150)
    plt.close()


# ==============================================================================
# 7. MAIN TRAINING PIPELINE
# ==============================================================================

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_training_pipeline(cfg: dict):
    """Executes multi-seed training and evaluation for a given Vanilla or Hadamard config."""
    assert int(gym.__version__.split(".")[0]) >= 1, "NEXT_STEP autoreset handling below requires Gymnasium >= 1.0"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = cfg["TAG"]
    env_name = cfg["ENV_NAME"]
    env_kwargs = cfg.get("ENV_KWARGS", {})
    num_envs = cfg.get("NUM_ENVS", 4)
    seeds = cfg.get("SEEDS", (1, 2, 3))
    solved_threshold = cfg.get("SOLVED_AVG_RETURN", None)

    output_dir = Path(cfg.get("OUTPUT_DIR", "./outputs")) / tag
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 72}")
    print(f"Starting Run: {tag} | Env: {env_name} | Target: {solved_threshold} | Device: {device}")
    print(f"{'=' * 72}")

    seed_histories = {}
    summary_rows = {}

    for seed in seeds:
        seed_everything(seed)
        writer = SummaryWriter(log_dir=str(output_dir / f"tb_seed_{seed}"))

        envs = gym.make_vec(
            env_name,
            num_envs=num_envs,
            vectorization_mode="sync",
            vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.NEXT_STEP},
            wrappers=[
                lambda e: DiscretizeActionWrapper(e)
                if isinstance(e.action_space, gym.spaces.Box)
                else e
            ],
            **env_kwargs,
        )

        single_obs_space = envs.single_observation_space
        num_actions = int(envs.single_action_space.n)

        is_discrete = isinstance(single_obs_space, gym.spaces.Discrete)
        is_dict = isinstance(single_obs_space, gym.spaces.Dict)
        dict_keys = get_dict_keys(single_obs_space) if is_dict else []

        if is_discrete:
            input_shape = (int(single_obs_space.n),)
            obs_storage_shape = (1,)
        elif is_dict:
            total_dim = sum(int(np.prod(single_obs_space.spaces[k].shape)) for k in dict_keys)
            input_shape = (total_dim,)
            obs_storage_shape = (total_dim,)
        else:
            input_shape = tuple(single_obs_space.shape)
            obs_storage_shape = input_shape

        use_hadamard = cfg.get("USE_HADAMARD", False)
        use_dueling = cfg.get("USE_DUELING", False)
        use_layernorm = cfg.get("USE_LAYERNORM", False)
        hidden_size = cfg.get("HIDDEN_SIZE", 256)

        policy_net = QNetwork(
            input_shape=input_shape,
            num_actions=num_actions,
            hidden_size=hidden_size,
            use_dueling=use_dueling,
            use_layernorm=use_layernorm,
        ).to(device)

        target_net = QNetwork(
            input_shape=input_shape,
            num_actions=num_actions,
            hidden_size=hidden_size,
            use_dueling=use_dueling,
            use_layernorm=use_layernorm,
        ).to(device)
        target_net.load_state_dict(policy_net.state_dict())
        target_net.eval()

        opt_name = cfg.get("OPTIMIZER", "adam").lower()
        lr = cfg.get("LR", 2.5e-4)
        if opt_name == "rmsprop":
            optimizer = torch.optim.RMSprop(
                policy_net.parameters(),
                lr=lr,
                alpha=cfg.get("RMSPROP_ALPHA", 0.95),
                eps=cfg.get("RMSPROP_EPS", 0.01),
                centered=cfg.get("RMSPROP_CENTERED", True),
            )
        else:
            optimizer = torch.optim.Adam(
                policy_net.parameters(),
                lr=lr,
                eps=cfg.get("ADAM_EPS", 1.5e-4),
            )

        use_per = cfg.get("USE_PER", False)
        per_alpha = cfg.get("PER_ALPHA", 0.5)
        per_beta_start = cfg.get("PER_BETA_START", 0.4)

        replay_buffer = TensorReplayBuffer(
            capacity=cfg.get("BUFFER_SIZE", 100_000),
            obs_storage_shape=obs_storage_shape,
            is_discrete=is_discrete,
            device=device,
            use_per=use_per,
            per_alpha=per_alpha,
        )

        gamma = cfg.get("GAMMA", 0.99)
        n_step = cfg.get("N_STEP", 1)
        reward_scale = cfg.get("REWARD_SCALE", 1.0)
        batch_size = cfg.get("BATCH_SIZE", 64)
        min_buffer_size = cfg.get("MIN_BUFFER_SIZE", 2_000)
        gradient_steps = cfg.get("GRADIENT_STEPS", 2)
        tau = cfg.get("TAU", 0.005)
        target_update_freq = cfg.get("TARGET_UPDATE_FREQ", 2_000)

        eps_start = cfg.get("EPS_START", 1.0)
        eps_end = cfg.get("EPS_END", 0.01)
        eps_decay_steps = max(1, cfg.get("EPS_DECAY_STEPS", 100_000))

        max_train_sigma = cfg.get("TRAIN_SIGMA", 0.0) if use_hadamard else 0.0
        train_sigma_warmup = max(1, cfg.get("TRAIN_SIGMA_WARMUP", eps_decay_steps))
        bias_weight = cfg.get("BIAS_WEIGHT", 1.0) if use_hadamard else 0.0
        online_reg_weight = cfg.get("ONLINE_REG_WEIGHT", 1.0) if use_hadamard else 0.0

        max_episodes = cfg.get("EPISODES", 1_000)
        max_timesteps = cfg.get("MAX_TIMESTEPS", None)
        plot_interval = cfg.get("PLOT_UPDATE_INTERVAL", 50)

        raw_obs, _ = envs.reset(seed=seed)
        if is_discrete:
            obs = np.asarray(raw_obs, dtype=np.int64).reshape(num_envs, 1)
        elif is_dict:
            obs = flatten_dict_batch(raw_obs, dict_keys)
        else:
            obs = np.asarray(raw_obs, dtype=np.float32)

        n_step_queues = [deque() for _ in range(num_envs)]
        prev_done = np.zeros(num_envs, dtype=bool)  # NEXT_STEP autoreset: the step after a done only resets
        ep_raw_returns = np.zeros(num_envs, dtype=np.float64)
        recent_returns = deque(maxlen=100)
        moving_avg_return = float(cfg.get("BASELINE_RETURN", 0.0))

        history = {"frames": [], "episodes": [], "returns": [], "avg100": [], "eval_frames": [], "eval_mean": [], "eval_std": []}
        global_step = 0
        completed_episodes = 0
        last_target_sync_step = 0
        best_avg100 = -float("inf")

        # Threshold-crossing and success tracking
        first_solved_episode = -1
        first_solved_frame = -1
        avg100_pass_count = 0  # Episodes where full 100-ep moving average >= SOLVED_AVG_RETURN
        ep_pass_count = 0      # Individual episodes where episode return >= SOLVED_AVG_RETURN

        eval_interval = cfg.get("EVAL_INTERVAL", 0)
        eval_episodes = cfg.get("EVAL_EPISODES", 20)
        eval_env = make_eval_env(env_name, env_kwargs) if eval_interval > 0 else None
        last_eval_step = 0

        def run_eval(step):
            m, sd = evaluate_policy(policy_net, eval_env, eval_episodes, 10_000 + seed, is_discrete, is_dict,
                                    dict_keys, input_shape, device)
            history["eval_frames"].append(step); history["eval_mean"].append(m); history["eval_std"].append(sd)
            writer.add_scalar("eval/greedy_return", m, step)
            print(f"[{tag} | Seed {seed}] EVAL @ {step}: greedy return {m:.3f} +/- {sd:.3f} ({eval_episodes} eps)")

        start_time = time.time()

        while completed_episodes < max_episodes:
            if max_timesteps is not None and global_step >= max_timesteps:
                break

            eps_progress = min(1.0, global_step / eps_decay_steps)
            epsilon = eps_start + (eps_end - eps_start) * eps_progress

            if use_hadamard:
                explore_sigma = compute_annealed_sigma(moving_avg_return, cfg, step_fraction=eps_progress)
                train_sigma = max_train_sigma * min(1.0, global_step / train_sigma_warmup)
            else:
                explore_sigma = 0.0
                train_sigma = 0.0

            if np.random.rand() < epsilon:
                actions = np.random.randint(0, num_actions, size=num_envs)
            else:
                with torch.no_grad():
                    if is_discrete:
                        obs_t = F.one_hot(
                            torch.as_tensor(obs.squeeze(1), dtype=torch.long, device=device),
                            num_classes=input_shape[0],
                        ).to(torch.float32)
                    else:
                        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)

                    q_vals, _ = policy_net(obs_t, explore_sigma=explore_sigma)
                    actions = q_vals.argmax(dim=1).cpu().numpy()

            next_raw_obs, rewards, terminateds, truncateds, next_infos = envs.step(actions)
            global_step += num_envs

            if is_discrete:
                next_obs = np.asarray(next_raw_obs, dtype=np.int64).reshape(num_envs, 1)
            elif is_dict:
                next_obs = flatten_dict_batch(next_raw_obs, dict_keys)
            else:
                next_obs = np.asarray(next_raw_obs, dtype=np.float32)

            # Gymnasium >= 1.0 (NEXT_STEP): a terminal step already returns the true terminal observation.
            terminal_obs = extract_final_observations(next_infos, next_obs, is_dict, dict_keys)
            raw_rewards = next_infos.get("raw_reward", rewards)  # un-shaped reward for logging, if the env provides it

            for i in range(num_envs):
                if prev_done[i]:  # this step only reset the env; the action and reward 0 are not real experience
                    prev_done[i] = False
                    continue
                r_scaled = float(rewards[i]) * reward_scale  # train on the (possibly shaped) reward
                ep_raw_returns[i] += float(raw_rewards[i])   # log the true environment reward

                term = bool(terminateds[i])
                trunc = bool(truncateds[i])
                ep_done = term or trunc
                prev_done[i] = ep_done

                n_step_queues[i].append((obs[i].copy(), int(actions[i]), r_scaled))

                if len(n_step_queues[i]) == n_step:
                    R_n = 0.0
                    for k, (_, _, r_k) in enumerate(n_step_queues[i]):
                        R_n += (gamma ** k) * r_k
                    s_0, a_0, _ = n_step_queues[i].popleft()
                    s_next = terminal_obs[i] if ep_done else next_obs[i]
                    replay_buffer.add(s_0, a_0, R_n, s_next, term, gamma ** n_step)

                if ep_done:
                    while len(n_step_queues[i]) > 0:
                        rem_len = len(n_step_queues[i])
                        R_rem = 0.0
                        for k, (_, _, r_k) in enumerate(n_step_queues[i]):
                            R_rem += (gamma ** k) * r_k
                        s_0, a_0, _ = n_step_queues[i].popleft()
                        replay_buffer.add(s_0, a_0, R_rem, terminal_obs[i], term, gamma ** rem_len)

                    completed_episodes += 1
                    ep_ret = float(ep_raw_returns[i])
                    recent_returns.append(ep_ret)
                    moving_avg_return = float(np.mean(recent_returns))

                    # Track threshold successes & first Avg100 crossing
                    if solved_threshold is not None:
                        if ep_ret >= solved_threshold:
                            ep_pass_count += 1

                        if len(recent_returns) >= 100 and moving_avg_return >= solved_threshold:
                            avg100_pass_count += 1
                            if first_solved_episode == -1:
                                first_solved_episode = completed_episodes
                                first_solved_frame = global_step
                                torch.save(
                                    policy_net.state_dict(),
                                    output_dir / f"solved_model_seed_{seed}.pt",
                                )
                                writer.add_scalar("milestone/first_solved_episode", first_solved_episode, global_step)
                                writer.add_scalar("milestone/first_solved_frame", first_solved_frame, global_step)
                                print(
                                    f"*** [{tag} | Seed {seed}] PASSED THRESHOLD ({solved_threshold}) "
                                    f"at Ep {first_solved_episode} | Frame {first_solved_frame} | "
                                    f"Avg100: {moving_avg_return:.2f} ***"
                                )

                    history["frames"].append(global_step)
                    history["episodes"].append(completed_episodes)
                    history["returns"].append(ep_ret)
                    history["avg100"].append(moving_avg_return)

                    writer.add_scalar("rollout/episode_return", ep_ret, global_step)
                    writer.add_scalar("rollout/avg100_return", moving_avg_return, global_step)
                    writer.add_scalar("rollout/avg100_pass_count", avg100_pass_count, global_step)
                    writer.add_scalar("rollout/ep_pass_count", ep_pass_count, global_step)
                    writer.add_scalar("rollout/epsilon", epsilon, global_step)
                    writer.add_scalar("rollout/explore_sigma", explore_sigma, global_step)

                    if len(recent_returns) >= 20 and moving_avg_return > best_avg100:
                        best_avg100 = moving_avg_return
                        torch.save(policy_net.state_dict(), output_dir / f"best_model_seed_{seed}.pt")

                    if completed_episodes % plot_interval == 0:
                        elapsed = time.time() - start_time
                        print(
                            f"[{tag} | Seed {seed}] Ep {completed_episodes:5d} | "
                            f"Frames {global_step:8d} | EpRet: {ep_ret:6.1f} | Avg100: {moving_avg_return:8.2f} | "
                            f"Succ: {avg100_pass_count:4d} (Ep>=Thr: {ep_pass_count:4d}) | "
                            f"Eps: {epsilon:.3f} | SigExp: {explore_sigma:.4f} | {elapsed:.1f}s"
                        )

                    ep_raw_returns[i] = 0.0

            obs = next_obs

            if len(replay_buffer) >= min_buffer_size:
                beta_progress = min(1.0, global_step / max(1, max_timesteps or (eps_decay_steps * 2)))
                per_beta = per_beta_start + (1.0 - per_beta_start) * beta_progress

                last_diag = None
                for _ in range(gradient_steps):
                    batch = replay_buffer.sample(batch_size, beta=per_beta)
                    loss, _, _, td_errors, diag = compute_batch_loss(
                        policy_net=policy_net,
                        target_net=target_net,
                        batch=batch,
                        input_shape=input_shape,
                        is_discrete=is_discrete,
                        train_sigma=train_sigma,
                        use_hadamard=use_hadamard,
                        bias_weight=bias_weight,
                        online_reg_weight=online_reg_weight,
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=10.0)
                    optimizer.step()

                    if use_per:
                        replay_buffer.update_priorities(batch[6], td_errors.cpu().numpy())

                    if tau is not None:
                        with torch.no_grad():
                            for p_net, t_net in zip(policy_net.parameters(), target_net.parameters()):
                                t_net.data.mul_(1.0 - tau).add_(p_net.data, alpha=tau)

                    last_diag = diag

            if eval_interval > 0 and global_step - last_eval_step >= eval_interval:
                run_eval(global_step)
                last_eval_step = global_step

                if tau is None and (global_step - last_target_sync_step) >= target_update_freq:
                    target_net.load_state_dict(policy_net.state_dict())
                    last_target_sync_step = global_step

                if last_diag is not None and (global_step % (num_envs * 50) == 0):
                    writer.add_scalar("loss/td_mse", last_diag["td_mse"], global_step)
                    writer.add_scalar("loss/online_reg", last_diag["online_reg"], global_step)
                    writer.add_scalar("loss/bias_term", last_diag["bias_term"], global_step)
                    writer.add_scalar("values/q_mean", last_diag["q_mean"], global_step)
                    writer.add_scalar("train/train_sigma", train_sigma, global_step)
                    writer.add_scalar("train/c_target", bias_weight * train_sigma, global_step)
                    writer.add_scalar("train/c_online", online_reg_weight * train_sigma ** 2, global_step)
                    writer.add_scalar("diag/kappa_minus_1_median", last_diag["kappa_m1_med"], global_step)
                    writer.add_scalar("diag/kappa_minus_1_p99", last_diag["kappa_m1_p99"], global_step)

        if eval_env is not None:
            if last_eval_step != global_step:
                run_eval(global_step)
            eval_env.close()
        envs.close()
        writer.close()

        seed_histories[seed] = history
        summary_rows[str(seed)] = {
            "solved_threshold": solved_threshold,
            "solved": first_solved_episode != -1,
            "first_solved_episode": first_solved_episode,
            "first_solved_frame": first_solved_frame,
            "avg100_pass_count": avg100_pass_count,
            "ep_pass_count": ep_pass_count,
            "best_avg100": float(best_avg100) if best_avg100 > -float("inf") else None,
            "final_avg100": float(moving_avg_return),
            "total_episodes": completed_episodes,
            "total_frames": global_step,
            "final_eval_mean": history["eval_mean"][-1] if history["eval_mean"] else None,
            "final_eval_std": history["eval_std"][-1] if history["eval_std"] else None,
        }

        np.savez(
            output_dir / f"metrics_seed_{seed}.npz",
            frames=np.asarray(history["frames"], dtype=np.int64),
            episodes=np.asarray(history["episodes"], dtype=np.int64),
            returns=np.asarray(history["returns"], dtype=np.float32),
            avg100=np.asarray(history["avg100"], dtype=np.float32),
            solved_threshold=np.asarray(solved_threshold if solved_threshold is not None else np.nan, dtype=np.float32),
            first_solved_episode=np.asarray(first_solved_episode, dtype=np.int64),
            first_solved_frame=np.asarray(first_solved_frame, dtype=np.int64),
            avg100_pass_count=np.asarray(avg100_pass_count, dtype=np.int64),
            ep_pass_count=np.asarray(ep_pass_count, dtype=np.int64),
            eval_frames=np.asarray(history["eval_frames"], dtype=np.int64),
            eval_mean=np.asarray(history["eval_mean"], dtype=np.float32),
            eval_std=np.asarray(history["eval_std"], dtype=np.float32),
        )
        save_training_plot(seed_histories, cfg, output_dir)

        print(
            f"[{tag} | Seed {seed} Summary] Solved: {first_solved_episode != -1} | "
            f"FirstEp: {first_solved_episode} | FirstFrame: {first_solved_frame} | "
            f"Avg100Passes: {avg100_pass_count} | EpPasses: {ep_pass_count} | BestAvg100: {best_avg100:.2f}"
        )

    solved_seeds = [r for r in summary_rows.values() if r["solved"]]
    aggregate_summary = {
        "tag": tag,
        "env_name": env_name,
        "solved_threshold": solved_threshold,
        "num_seeds": len(seeds),
        "num_seeds_solved": len(solved_seeds),
        "mean_first_solved_episode": float(np.mean([r["first_solved_episode"] for r in solved_seeds])) if solved_seeds else None,
        "mean_first_solved_frame": float(np.mean([r["first_solved_frame"] for r in solved_seeds])) if solved_seeds else None,
        "mean_first_solved_frame_censored": float(np.mean([r["first_solved_frame"] if r["solved"] else r["total_frames"] for r in summary_rows.values()])),
        "mean_final_eval": float(np.mean([r["final_eval_mean"] for r in summary_rows.values()])) if all(r["final_eval_mean"] is not None for r in summary_rows.values()) else None,
        "mean_avg100_pass_count": float(np.mean([r["avg100_pass_count"] for r in summary_rows.values()])),
        "mean_ep_pass_count": float(np.mean([r["ep_pass_count"] for r in summary_rows.values()])),
        "per_seed": summary_rows,
    }
    with open(output_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(aggregate_summary, f, indent=2)

    print(
        f"Completed Run: {tag} | Seeds Solved: {len(solved_seeds)}/{len(seeds)} | "
        f"Summary saved to: {output_dir / 'run_summary.json'}"
    )
    return seed_histories