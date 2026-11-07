import csv
import random
from collections import deque
from datetime import datetime
from pathlib import Path

import gymnasium as gym
try:
    import gymnasium_robotics
except ImportError:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

class DiscretizeActionWrapper(gym.ActionWrapper):
    """Wraps continuous 2D/1D Box action spaces into a discrete set of cardinal movements for DQN."""
    def __init__(self, env):
        super().__init__(env)
        # 5 Discrete actions: Right, Left, Up, Down, Stop
        self.discrete_actions = np.array([
            [ 1.0,  0.0],  # 0: Right
            [-1.0,  0.0],  # 1: Left
            [ 0.0,  1.0],  # 2: Up
            [ 0.0, -1.0],  # 3: Down
            [ 0.0,  0.0],  # 4: Stop
        ], dtype=np.float32)
        self.action_space = gym.spaces.Discrete(len(self.discrete_actions))

    def action(self, act):
        return self.discrete_actions[act]

def flatten_obs(obs):
    """Flattens Dict observations (like PointMaze) or standard arrays into a 1D or 2D numpy array."""
    if isinstance(obs, dict):
        vals = list(obs.values())
        if len(vals[0].shape) == 1:
            return np.concatenate([np.array(v).flatten() for v in vals])
        else:
            return np.concatenate([np.array(v).reshape(v.shape[0], -1) for v in vals], axis=-1)
    return np.array(obs)

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size, use_layernorm=False):
        super().__init__()
        layers = [
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        ]
        
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_size))
            
        self.feature_net = nn.Sequential(*layers)
        self.final_layer = nn.Linear(hidden_size, action_dim)

    def forward(self, x, explore_sigma=0.0):
        features = self.feature_net(x)
        if explore_sigma > 0.0:
            noise = torch.randn_like(features) * explore_sigma
            features = features * (1.0 + noise)
        q_values = self.final_layer(features)
        return q_values, features

class TensorReplayBuffer:
    def __init__(self, capacity, state_dim, is_discrete, device=torch.device("cpu"), use_per=False):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        self.is_discrete = is_discrete
        self.use_per = use_per

        state_shape = (capacity, 1) if is_discrete else (capacity, state_dim)
        state_dtype = torch.int64 if is_discrete else torch.float32

        self.states = torch.empty(state_shape, dtype=state_dtype, device=device)
        self.next_states = torch.empty(state_shape, dtype=state_dtype, device=device)
        self.actions = torch.empty((capacity, 1), dtype=torch.int64, device=device)
        self.rewards = torch.empty((capacity, 1), dtype=torch.float32, device=device)
        self.dones = torch.empty((capacity, 1), dtype=torch.float32, device=device)

        # Prioritized Experience Replay Array
        if self.use_per:
            self.priorities = torch.zeros((capacity, 1), dtype=torch.float32, device=device)
            self.max_priority = 1.0

    def push(self, state, action, reward, next_state, done):
        if self.is_discrete:
            self.states[self.ptr, 0] = state
            self.next_states[self.ptr, 0] = next_state
        else:
            self.states[self.ptr] = torch.as_tensor(state, dtype=torch.float32, device=self.device)
            self.next_states[self.ptr] = torch.as_tensor(next_state, dtype=torch.float32, device=self.device)
            
        self.actions[self.ptr, 0] = action
        self.rewards[self.ptr, 0] = reward
        self.dones[self.ptr, 0] = done

        if self.use_per:
            self.priorities[self.ptr, 0] = self.max_priority

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, alpha=0.6, beta=0.4):
        if self.use_per:
            prios = self.priorities[:self.size].squeeze(1)
            probs = prios ** alpha
            probs /= probs.sum()
            
            idxs = torch.multinomial(probs, batch_size, replacement=True)
            
            # Importance Sampling weights
            weights = (self.size * probs[idxs]) ** (-beta)
            weights /= weights.max()
            weights = weights.unsqueeze(1)
        else:
            idxs = torch.randint(0, self.size, size=(batch_size,), device=self.device)
            weights = torch.ones((batch_size, 1), dtype=torch.float32, device=self.device)
            
        return (
            self.states[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_states[idxs],
            self.dones[idxs],
            idxs,
            weights
        )
        
    def update_priorities(self, idxs, td_errors):
        """Updates priorities based on newly calculated absolute TD Errors."""
        if self.use_per:
            self.priorities[idxs, 0] = td_errors.squeeze() + 1e-6
            self.max_priority = max(self.max_priority, td_errors.max().item())

    def __len__(self):
        return self.size

def process_states(states, state_dim, is_discrete, device):
    """Dynamically converts state inputs into tensors (One-Hot for Discrete, Float for Continuous/Dict)."""
    if is_discrete:
        state_tensor = torch.as_tensor(states, dtype=torch.int64, device=device)
        return F.one_hot(state_tensor, num_classes=state_dim).to(torch.float32)
    return torch.as_tensor(states, dtype=torch.float32, device=device)

def compute_annealed_sigma(moving_avg_return, cfg):
    """Calculates return-driven EXPONENTIAL auto-annealing for exploration sigma."""
    if "EXPLORATION_SIGMA_START" not in cfg:
        return cfg.get("EXPLORATION_SIGMA", 0.0)

    r_base = cfg.get("BASELINE_RETURN", -500.0)
    r_target = cfg["SOLVED_AVG_RETURN"]
    sigma_start = cfg["EXPLORATION_SIGMA_START"]
    sigma_end = cfg.get("EXPLORATION_SIGMA_END", 0.01)

    # Progress ranges from 0.0 (baseline) to 1.0 (solved)
    progress = np.clip((moving_avg_return - r_base) / (r_target - r_base + 1e-8), 0.0, 1.0)
    
    # Exponential Decay Profile (decay factor 5.0 creates a smooth L-curve)
    decay_rate = 5.0
    return float(sigma_end + (sigma_start - sigma_end) * np.exp(-decay_rate * progress))

def compute_batch_loss(policy_net, target_net, batch, state_dim, is_discrete, gamma, train_sigma, use_hadamard):
    states, actions, rewards, next_states, dones, idxs, weights = batch

    if is_discrete:
        states = F.one_hot(states.squeeze(1), num_classes=state_dim).to(torch.float32)
        next_states = F.one_hot(next_states.squeeze(1), num_classes=state_dim).to(torch.float32)

    q_values_all, phi_s = policy_net(states)
    q_values = q_values_all.gather(1, actions)
    
    with torch.no_grad():
        next_q_all, phi_next_s = target_net(next_states)
        next_q = next_q_all.max(dim=1, keepdim=True)[0]
        target = rewards + gamma * next_q * (1.0 - dones)

    delta = target - q_values
    td_errors = torch.abs(delta).detach()  # Extracted for PER priority update
    clean_loss = delta ** 2 

    if not use_hadamard or train_sigma <= 0.0:
        weighted_loss = (clean_loss * weights).mean()
        return weighted_loss, q_values, target, td_errors

    with torch.no_grad():
        w_b = target_net.final_layer.weight
        target_var_matrix = (phi_next_s.unsqueeze(1) * w_b.unsqueeze(0)) ** 2
        target_var_sum = torch.sum(target_var_matrix, dim=(1, 2)).unsqueeze(1)

    w_a = policy_net.final_layer.weight[actions.squeeze(1)]
    online_variance = (train_sigma ** 2) * torch.sum((phi_s * w_a) ** 2, dim=1).unsqueeze(1)
    target_variance = (train_sigma ** 2) * (gamma ** 2) * target_var_sum
    bias_term = 2 * gamma * train_sigma * torch.abs(delta) * torch.sqrt(target_var_sum + 1e-8)

    # Compute bounds and apply IS weights from PER
    total_loss = clean_loss + online_variance + target_variance + bias_term
    weighted_loss = (total_loss * weights).mean()
    
    return weighted_loss, q_values, target, td_errors

def save_aggregate_plots(histories, output_dir, tag):
    episodes = len(histories[0]["returns"])
    x_axis = np.arange(1, episodes + 1)
    
    returns_matrix = np.array([h["returns"] for h in histories])
    losses_matrix = np.array([h["losses"] for h in histories])
    
    ret_mean, ret_std = np.nanmean(returns_matrix, axis=0), np.nanstd(returns_matrix, axis=0)
    loss_mean, loss_std = np.nanmean(losses_matrix, axis=0), np.nanstd(losses_matrix, axis=0)
    
    plt.figure(figsize=(10, 6))
    plt.plot(x_axis, ret_mean, label="Mean Return", color="#1F77B4", linewidth=2)
    plt.fill_between(x_axis, ret_mean - ret_std, ret_mean + ret_std, alpha=0.2, color="#1F77B4")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title(f"{tag} Returns Over Episodes")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    plt.savefig(output_dir / f"{tag}_returns.png", dpi=150)
    plt.close()
    
    plt.figure(figsize=(10, 6))
    plt.plot(x_axis, loss_mean, label="Mean TD Loss", color="#D62728", linewidth=2)
    plt.fill_between(x_axis, loss_mean - loss_std, loss_mean + loss_std, alpha=0.2, color="#D62728")
    plt.yscale("log")
    plt.xlabel("Episode")
    plt.ylabel("Loss (Log Scale)")
    plt.title(f"{tag} TD Loss Over Episodes")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.savefig(output_dir / f"{tag}_losses.png", dpi=150)
    plt.close()

def save_summary_csv(results, output_dir, tag):
    csv_path = output_dir / f"{tag}_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "episodes", "avg_return_last_100", "final_return"])
        writer.writeheader()
        writer.writerows(results)

def run_training_pipeline(cfg):
    output_dir = Path(cfg["OUTPUT_DIR"])
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    print(f"Using device: {device}")

    histories, results = [], []
    use_hadamard = cfg.get("USE_HADAMARD", True)
    train_sigma = cfg.get("TRAIN_SIGMA", 0.0)
    num_envs = cfg.get("NUM_ENVS", 4)
    target_episodes = cfg["EPISODES"]
    
    # PER configuration extraction
    use_per = cfg.get("USE_PER", False)
    per_alpha = cfg.get("PER_ALPHA", 0.6)
    per_beta_start = cfg.get("PER_BETA_START", 0.4)

    for seed in cfg["SEEDS"]:
        print(f"\nStarting {cfg['TAG']} | Seed: {seed} | PER: {use_per}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        dummy_env = gym.make(cfg["ENV_NAME"], **cfg.get("ENV_KWARGS", {}))
        is_continuous_action = isinstance(dummy_env.action_space, gym.spaces.Box)
        dummy_env.close()

        wrappers = [DiscretizeActionWrapper] if is_continuous_action else None

        env = gym.make_vec(
            cfg["ENV_NAME"], 
            num_envs=num_envs, 
            vectorization_mode="sync", 
            wrappers=wrappers,
            **cfg.get("ENV_KWARGS", {})
        )
        
        obs_space = env.single_observation_space
        is_discrete = isinstance(obs_space, gym.spaces.Discrete)
        is_dict = isinstance(obs_space, gym.spaces.Dict)

        if is_discrete:
            state_dim = obs_space.n
        elif is_dict:
            state_dim = sum(int(np.prod(space.shape)) for space in obs_space.spaces.values())
        else:
            state_dim = obs_space.shape[0]

        action_dim = env.single_action_space.n

        run_output_dir = output_dir / f"seed_{seed}"
        run_output_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(run_output_dir / "runs" / f"{cfg['TAG']}_seed_{seed}"))

        policy_net = QNetwork(state_dim, action_dim, cfg["HIDDEN_SIZE"], use_layernorm=use_hadamard).to(device)
        target_net = QNetwork(state_dim, action_dim, cfg["HIDDEN_SIZE"], use_layernorm=use_hadamard).to(device)
        target_net.load_state_dict(policy_net.state_dict())

        optimizer = torch.optim.Adam(policy_net.parameters(), lr=cfg["LR"])
        buffer = TensorReplayBuffer(cfg["BUFFER_SIZE"], state_dim, is_discrete, device, use_per=use_per)

        raw_states, _ = env.reset(seed=seed)
        states = flatten_obs(raw_states)
        
        episode_returns = []
        episode_losses = []
        current_returns = np.zeros(num_envs)
        current_loss_sum = np.zeros(num_envs)
        current_loss_count = np.zeros(num_envs)
        
        moving_avg = deque(maxlen=100)
        global_step = 0
        episodes_completed = 0

        while episodes_completed < target_episodes:
            fraction = min(1.0, global_step / cfg["EPS_DECAY_STEPS"])
            epsilon = cfg["EPS_START"] + fraction * (cfg["EPS_END"] - cfg["EPS_START"])
            
            # Anneal PER Beta from Beta_start to 1.0
            per_beta = min(1.0, per_beta_start + fraction * (1.0 - per_beta_start))
            
            current_avg_return = np.mean(moving_avg) if len(moving_avg) > 0 else cfg.get("BASELINE_RETURN", -500.0)
            current_explore_sigma = compute_annealed_sigma(current_avg_return, cfg)

            actions = np.zeros(num_envs, dtype=np.int64)
            rand_mask = np.random.rand(num_envs) < epsilon
            
            if not np.all(rand_mask):
                with torch.no_grad():
                    valid_states = states[~rand_mask]
                    state_t = process_states(valid_states, state_dim, is_discrete, device)
                    q_vals, _ = policy_net(state_t, explore_sigma=current_explore_sigma)
                    actions[~rand_mask] = q_vals.argmax(dim=1).cpu().numpy()
            
            if np.any(rand_mask):
                actions[rand_mask] = env.action_space.sample()[rand_mask]

            next_states, rewards, terminated, truncated, next_infos = env.step(actions)
            
            true_next_states = next_states.copy() if not is_dict else {k: v.copy() for k, v in next_states.items()}
            
            if "_final_observation" in next_infos:
                for i, has_final in enumerate(next_infos["_final_observation"]):
                    if has_final:
                        final_obs = next_infos["final_observation"][i]
                        if is_dict:
                            for k in true_next_states.keys():
                                true_next_states[k][i] = final_obs[k]
                        else:
                            true_next_states[i] = final_obs

            flat_next_states = flatten_obs(next_states)
            flat_true_next_states = flatten_obs(true_next_states)

            scaled_rewards = rewards * cfg.get("REWARD_SCALE", 1.0)
            
            for i in range(num_envs):
                buffer.push(states[i], actions[i], scaled_rewards[i], flat_true_next_states[i], float(terminated[i]))
                current_returns[i] += rewards[i]

            states = flat_next_states
            global_step += num_envs

            if len(buffer) >= cfg["MIN_BUFFER_SIZE"]:
                # Fetch batch including PER weights and indices
                batch = buffer.sample(cfg["BATCH_SIZE"], alpha=per_alpha, beta=per_beta)
                
                loss_tensor, _, _, td_errors = compute_batch_loss(
                    policy_net, target_net, batch, state_dim, is_discrete, 
                    cfg["GAMMA"], train_sigma, use_hadamard
                )
                
                optimizer.zero_grad()
                loss_tensor.backward()
                optimizer.step()
                
                # Update PER priorities using absolute TD error
                if use_per:
                    idxs = batch[5]
                    buffer.update_priorities(idxs, td_errors)
                
                loss_val = loss_tensor.item()
                current_loss_sum += loss_val
                current_loss_count += 1

                if global_step % cfg["TARGET_UPDATE_FREQ"] < num_envs:
                    target_net.load_state_dict(policy_net.state_dict())

            for i in range(num_envs):
                if terminated[i] or truncated[i]:
                    if episodes_completed >= target_episodes:
                        break
                        
                    ret = current_returns[i]
                    avg_loss = current_loss_sum[i] / max(1, current_loss_count[i]) if current_loss_count[i] > 0 else float('nan')
                    
                    episode_returns.append(ret)
                    episode_losses.append(avg_loss)
                    moving_avg.append(ret)
                    episodes_completed += 1
                    avg100 = float(np.mean(moving_avg))

                    writer.add_scalar("Return/episode", ret, episodes_completed)
                    if not np.isnan(avg_loss):
                        writer.add_scalar("Loss/episode", avg_loss, episodes_completed)
                    writer.add_scalar("Nudge/explore_sigma", current_explore_sigma, episodes_completed)

                    if episodes_completed % cfg["PLOT_UPDATE_INTERVAL"] == 0 or avg100 >= cfg["SOLVED_AVG_RETURN"]:
                        print(f"Episode {episodes_completed:4d} | Return {ret:7.1f} | Avg100 {avg100:7.2f} | Eps {epsilon:.3f} | Sigma {current_explore_sigma:.3f}")

                    current_returns[i] = 0.0
                    current_loss_sum[i] = 0.0
                    current_loss_count[i] = 0

        env.close()
        writer.close()
        torch.save(policy_net.state_dict(), run_output_dir / f"{cfg['TAG']}_model.pt")
        
        histories.append({"seed": seed, "returns": episode_returns, "losses": episode_losses})
        
        final_avg_100 = float(np.mean(moving_avg)) if len(moving_avg) > 0 else 0.0
        results.append({
            "seed": seed, 
            "episodes": target_episodes, 
            "avg_return_last_100": final_avg_100,
            "final_return": episode_returns[-1]
        })

    save_aggregate_plots(histories, output_dir, cfg["TAG"])
    save_summary_csv(results, output_dir, cfg["TAG"])
    print(f"\nTraining complete for {cfg['ENV_NAME']}. Artifacts saved to {output_dir}")