from pathlib import Path
from trainer import run_training_pipeline

if __name__ == "__main__":    
    frozenlake_8x8_hadamard_config = {
            "TAG": "Hadamard_FrozenLake_8x8",
            "USE_HADAMARD": True,
            "OUTPUT_DIR": str(Path(__file__).resolve().parent / "outputs"),
            
            "ENV_NAME": "FrozenLake-v1",
            "ENV_KWARGS": {"map_name": "8x8", "is_slippery": True},
            "NUM_ENVS": 4,
            "REWARD_SCALE": 1.0,  # Sparse positive reward; no scaling needed
            "SOLVED_AVG_RETURN": 0.75, # 8x8 slippery optimal return is around 0.8
            
            "EPISODES": 20_000,
            "MAX_STEPS": 200,     # 8x8 map requires more steps per episode
            "SEEDS": (1, 2, 3),
            
            "GAMMA": 0.99,
            "LR": 5e-4,           # Slightly lower LR for stability over longer horizons
            "HIDDEN_SIZE": 128,   # Increased from 64 to handle 64-dim one-hot vectors
            "BATCH_SIZE": 64,
            
            "BUFFER_SIZE": 50_000,
            "MIN_BUFFER_SIZE": 1_000,
            "TARGET_UPDATE_FREQ": 1000, # Slower target updates for stability
            
            "EPS_START": 1.0,
            "EPS_END": 0.05,
            "EPS_DECAY_STEPS": 200_000, # Drastically increased to force deep exploration
            
            "EXPLORATION_SIGMA": 0.1,
            "PLOT_UPDATE_INTERVAL": 500
        }
    frozenlake_8x8_vanilla_config={
        "TAG": "Vanilla_FrozenLake_8x8",
            "USE_HADAMARD": False,
            "OUTPUT_DIR": str(Path(__file__).resolve().parent / "outputs"),
            
            "ENV_NAME": "FrozenLake-v1",
            "ENV_KWARGS": {"map_name": "8x8", "is_slippery": True},
            "NUM_ENVS": 4,
            "REWARD_SCALE": 1.0,  # Sparse positive reward; no scaling needed
            "SOLVED_AVG_RETURN": 0.75, # 8x8 slippery optimal return is around 0.8
            
            "EPISODES": 20_000,
            "MAX_STEPS": 200,     # 8x8 map requires more steps per episode
            "SEEDS": (1, 2, 3),
            
            "GAMMA": 0.99,
            "LR": 5e-4,           # Slightly lower LR for stability over longer horizons
            "HIDDEN_SIZE": 128,   # Increased from 64 to handle 64-dim one-hot vectors
            "BATCH_SIZE": 64,
            
            "BUFFER_SIZE": 50_000,
            "MIN_BUFFER_SIZE": 1_000,
            "TARGET_UPDATE_FREQ": 1000, # Slower target updates for stability
            
            "EPS_START": 1.0,
            "EPS_END": 0.05,
            "EPS_DECAY_STEPS": 200_000, # Drastically increased to force deep exploration
            
            "EXPLORATION_SIGMA": 0.1,
            "PLOT_UPDATE_INTERVAL": 500
        }
    hadamard_acrobot_config = {
        "TAG": "Hadamard_Acrobot",
        "USE_HADAMARD": False,             # Disables LayerNorm to preserve continuous momentum magnitudes
        "OUTPUT_DIR": str(Path(__file__).resolve().parent / "outputs"),
        
        "ENV_NAME": "Acrobot-v1",
        "NUM_ENVS": 4,
        
        # Auto-Annealing Parameters (Return-Driven Noise Scale)
        "BASELINE_RETURN": -500.0,         # Untrained policy baseline (random swing-up)
        "SOLVED_AVG_RETURN": -100.0,       # Target solved threshold
        "EXPLORATION_SIGMA_START": 0.25,   # High feature perturbation during early exploration
        "EXPLORATION_SIGMA_END": 0.01,     # Minimal perturbation when policy converges
        
        # Decoupled Off-Policy Optimization
        "TRAIN_SIGMA": 0.0,                # 0.0 ensures clean MSE optimization without weight-decay smoothing
        "REWARD_SCALE": 1.0,               # Full reward scale (downscaling no longer required)
        
        "EPISODES": 1_500,
        "MAX_STEPS": 500,
        "SEEDS": (1, 2, 3),
        
        "GAMMA": 0.99,
        "LR": 1e-3,
        "HIDDEN_SIZE": 128,
        "BATCH_SIZE": 64,
        
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "TARGET_UPDATE_FREQ": 500,
        
        # Reduced Epsilon-Greedy Schedule (Hadamard Noise Handles Main Exploration)
        "EPS_START": 0.10,
        "EPS_END": 0.01,
        "EPS_DECAY_STEPS": 10_000,
        
        "PLOT_UPDATE_INTERVAL": 50
    }

    vanilla_acrobot_config = {
        "TAG": "Vanilla_Acrobot",
        "USE_HADAMARD": False,
        "OUTPUT_DIR": str(Path(__file__).resolve().parent / "outputs"),
        
        "ENV_NAME": "Acrobot-v1",
        "NUM_ENVS": 4,
        "ENV_KWARGS": {},
        "SOLVED_AVG_RETURN": -100.0,
        
        # Zero Noise Injection
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "REWARD_SCALE": 1.0,
        
        "EPISODES": 1_500,
        "MAX_STEPS": 500,
        "SEEDS": (1, 2, 3),
        
        "GAMMA": 0.99,
        "LR": 1e-3,
        "HIDDEN_SIZE": 128,
        "BATCH_SIZE": 64,
        
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "TARGET_UPDATE_FREQ": 500,
        
        # Standard Epsilon-Greedy Schedule
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 60_000,
        
        "PLOT_UPDATE_INTERVAL": 50
    }
    hadamard_pointmaze_config = {
        "TAG": "Hadamard_PointMaze",
        "USE_HADAMARD": True,               # Retains LayerNorm to prevent feature collapse in spatial representations
        "OUTPUT_DIR": str(Path(__file__).resolve().parent / "outputs"),
        
        "ENV_NAME": "PointMaze_UMaze-v3",
        "ENV_KWARGS": {
            "continuing_task": False,
            "reset_target": True
        },
        "NUM_ENVS": 4,
        
        # Auto-Annealing Noise Parameters (Performance-Driven Scale)
        "BASELINE_RETURN": -300.0,          # Worst-case return (timing out without reaching goal)
        "SOLVED_AVG_RETURN": -20.0,         # Target solved return (~15-25 steps to goal)
        "EXPLORATION_SIGMA_START": 0.20,    # High feature perturbation to explore maze corridors
        "EXPLORATION_SIGMA_END": 0.01,      # Minimal perturbation upon reaching target
        
        # Decoupled Off-Policy Optimization
        "TRAIN_SIGMA": 0.0,                 # Pure clean loss backprop during replay buffer optimization
        "REWARD_SCALE": 0.05,               # Keeps step penalty targets within a manageable range
        
        "EPISODES": 5_000,
        "MAX_STEPS": 300,
        "SEEDS": (1, 2, 3),
        
        "GAMMA": 0.99,
        "LR": 5e-4,
        "HIDDEN_SIZE": 128,
        "BATCH_SIZE": 64,
        
        "BUFFER_SIZE": 100_000,             # Retains sparse goal-reaching transitions for longer
        "MIN_BUFFER_SIZE": 2_000,
        "TARGET_UPDATE_FREQ": 1_000,
        
        # Reduced Epsilon-Greedy Schedule (Feature noise handles main exploration)
        "EPS_START": 0.20,
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 20_000,
        
        "PLOT_UPDATE_INTERVAL": 100
    }

    vanilla_pointmaze_config = {
        "TAG": "Vanilla_PointMaze",
        "USE_HADAMARD": False,              # Disables LayerNorm and variance penalties
        "OUTPUT_DIR": str(Path(__file__).resolve().parent / "outputs"),
        
        "ENV_NAME": "PointMaze_UMaze-v3",
        "ENV_KWARGS": {
            "continuing_task": False,
            "reset_target": True
        },
        "NUM_ENVS": 4,
        
        "SOLVED_AVG_RETURN": -20.0,
        
        # Zero Noise Injection
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "REWARD_SCALE": 0.05,
        
        "EPISODES": 5_000,
        "MAX_STEPS": 300,
        "SEEDS": (1, 2, 3),
        
        "GAMMA": 0.99,
        "LR": 5e-4,
        "HIDDEN_SIZE": 128,
        "BATCH_SIZE": 64,
        
        "BUFFER_SIZE": 100_000,
        "MIN_BUFFER_SIZE": 2_000,
        "TARGET_UPDATE_FREQ": 1_000,
        
        # Standard Epsilon-Greedy Schedule
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 150_000,
        
        "PLOT_UPDATE_INTERVAL": 100
    }
    # run_training_pipeline(frozenlake_8x8_vanilla_config)
    # run_training_pipeline(frozenlake_8x8_hadamard_config)
    # run_training_pipeline(vanilla_acrobot_config)
    # run_training_pipeline(hadamard_acrobot_config)
    run_training_pipeline(vanilla_pointmaze_config)
    run_training_pipeline(hadamard_pointmaze_config)