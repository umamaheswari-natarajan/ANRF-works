import gymnasium as gym
try:
    import gymnasium_robotics
except ImportError:
    pass

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


class DiscretizeActionWrapper(gym.ActionWrapper):
    """Wraps continuous 2D/1D Box action spaces into a discrete set of cardinal movements for DQN."""
    def __init__(self, env):
        super().__init__(env)
        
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
    """Flattens Dict observations (like PointMaze) or standard arrays into a 1D numpy array."""
    if isinstance(obs, dict):
        vals = list(obs.values())
        return np.concatenate([np.array(v).flatten() for v in vals])
    return np.array(obs).flatten()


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

    def forward(self, x):
        features = self.feature_net(x)
        q_values = self.final_layer(features)
        return q_values, features

    def get_features(self, x):
        return self.feature_net(x)


def run_svd_analysis(cfg):
    """Core analysis engine driven by a configuration dictionary."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    plot_path = Path(cfg["OUTPUT_PLOT_PATH"])
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    # Initialize environment with optional kwargs
    env = gym.make(cfg["ENV_NAME"], **cfg.get("ENV_KWARGS", {}))
    
    # Wrap continuous action space if necessary
    if isinstance(env.action_space, gym.spaces.Box):
        env = DiscretizeActionWrapper(env)

    # Dynamic observation space detection (Discrete, Continuous Box, or Dict)
    obs_space = env.observation_space
    is_discrete = isinstance(obs_space, gym.spaces.Discrete)
    is_dict = isinstance(obs_space, gym.spaces.Dict)

    if is_discrete:
        state_dim = obs_space.n
    elif is_dict:
        state_dim = sum(int(np.prod(space.shape)) for space in obs_space.spaces.values())
    else:
        state_dim = obs_space.shape[0]

    action_dim = env.action_space.n
    hidden_size = cfg["HIDDEN_SIZE"]

    # Load Vanilla Model (Always strictly no LayerNorm)
    vanilla_net = QNetwork(state_dim, action_dim, hidden_size, use_layernorm=False).to(device)
    vanilla_net.load_state_dict(torch.load(cfg["VANILLA_MODEL_PATH"], map_location=device))
    vanilla_net.eval()

    # Load Hadamard Model (Dynamically handles standard LayerNorm vs Decoupled architectures)
    hadamard_uses_ln = cfg.get("HADAMARD_USE_LAYERNORM", True)
    hadamard_net = QNetwork(state_dim, action_dim, hidden_size, use_layernorm=hadamard_uses_ln).to(device)
    hadamard_net.load_state_dict(torch.load(cfg["HADAMARD_MODEL_PATH"], map_location=device))
    hadamard_net.eval()

    # Collect States via Random Rollout
    num_states = cfg.get("NUM_STATES_TO_COLLECT", 200)
    print(f"Rolling out {cfg['ENV_NAME']} to collect {num_states} states...")
    states = []
    raw_state, _ = env.reset(seed=42)
    state = flatten_obs(raw_state)
    
    while len(states) < num_states:
        states.append(state)
        action = env.action_space.sample()
        raw_next_state, _, terminated, truncated, _ = env.step(action)
        next_state = flatten_obs(raw_next_state)
        
        if terminated or truncated:
            raw_state, _ = env.reset()
            state = flatten_obs(raw_state)
        else:
            state = next_state

    # Format states (One-Hot for Discrete, raw Float Tensor for Continuous / Dict)
    if is_discrete:
        states_tensor = torch.as_tensor(states, dtype=torch.int64, device=device)
        states_encoded = F.one_hot(states_tensor, num_classes=state_dim).to(torch.float32)
    else:
        states_encoded = torch.as_tensor(np.array(states), dtype=torch.float32, device=device)

    # Extract Features & Compute SVD
    with torch.no_grad():
        phi_vanilla = vanilla_net.get_features(states_encoded)
        phi_hadamard = hadamard_net.get_features(states_encoded)

    norm_vanilla = phi_vanilla / (torch.norm(phi_vanilla) + 1e-8)
    norm_hadamard = phi_hadamard / (torch.norm(phi_hadamard) + 1e-8)

    sv_vanilla = torch.linalg.svdvals(norm_vanilla).cpu().numpy()
    sv_hadamard = torch.linalg.svdvals(norm_hadamard).cpu().numpy()

    # --- EFFECTIVE RANK CALCULATION ---
    threshold = 1e-3
    eff_rank_vanilla = np.sum(sv_vanilla > threshold)
    eff_rank_hadamard = np.sum(sv_hadamard > threshold)

    print("\n" + "="*40)
    print(f"EFFECTIVE RANK ANALYSIS (Threshold: {threshold})")
    print("="*40)
    print(f"Vanilla DQN Effective Rank:  {eff_rank_vanilla:3d} / {hidden_size}")
    print(f"Hadamard DQN Effective Rank: {eff_rank_hadamard:3d} / {hidden_size}")
    print("="*40 + "\n")

    # Plotting
    print("Generating singular value decay plot...")
    plt.figure(figsize=(10, 6), dpi=150)
    
    x_indices = range(1, hidden_size + 1)
    
    plt.plot(x_indices, sv_vanilla, label="Vanilla DQN", color='#E63946', linewidth=2.5)
    plt.plot(x_indices, sv_hadamard, label="Hadamard DQN", color='#457B9D', linewidth=2.5)
    
    plt.axhline(y=threshold, color='black', linestyle='--', alpha=0.5, 
                label=f"Effective Rank Threshold ({threshold})")

    plt.yscale('log')
    plt.xlim(1, hidden_size)
    
    plt.grid(True, which="major", ls="-", alpha=0.3)
    plt.grid(True, which="minor", ls=":", alpha=0.2)
    plt.xlabel("Singular Value Index")
    plt.ylabel("Normalized Singular Value Magnitude (Log Scale)")
    
    title_label = cfg.get("TITLE", cfg["ENV_NAME"])
    plt.title(f"Representation Collapse: Singular Value Decay ({title_label})", pad=15)
    plt.legend(loc='upper right', framealpha=0.9)
    plt.tight_layout()

    plt.savefig(plot_path)
    plt.close()
    
    print(f"Plot saved successfully to {plot_path}")
    env.close()