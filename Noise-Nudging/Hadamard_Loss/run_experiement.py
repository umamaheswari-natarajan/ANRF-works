from pathlib import Path
from trainer import run_training_pipeline

if __name__ == "__main__":
    
    # =========================================================================
    # FROZENLAKE 8x8 CONFIGS
    # =========================================================================
    frozenlake_8x8_hadamard_config = {
        "TAG": "Hadamard_FrozenLake_8x8",
        "USE_HADAMARD": True,
        "OUTPUT_DIR": str(Path(__file__).resolve().parent / "outputs"),
        
        "ENV_NAME": "FrozenLake-v1",
        "ENV_KWARGS": {"map_name": "8x8", "is_slippery": True},
        "NUM_ENVS": 4,
        "REWARD_SCALE": 1.0,  
        "SOLVED_AVG_RETURN": 0.75, 
        
        # Enable Prioritized Experience Replay
        "USE_PER": True,
        "PER_ALPHA": 0.6,
        "PER_BETA_START": 0.4,
        
        "EPISODES": 20_000,
        "MAX_STEPS": 200,     
        "SEEDS": (1, 2, 3),
        
        "GAMMA": 0.99,
        "LR": 3e-3,             # INCREASED LR: Exploiting Hadamard feature plasticity
        "HIDDEN_SIZE": 128,  
        "BATCH_SIZE": 64,
        
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "TARGET_UPDATE_FREQ": 1000, 
        
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 200_000, 
        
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
        "REWARD_SCALE": 1.0,  
        "SOLVED_AVG_RETURN": 0.75,
        
        "EPISODES": 20_000,
        "MAX_STEPS": 200,     
        "SEEDS": (1, 2, 3),
        
        "GAMMA": 0.99,
        "LR": 5e-4,           # Standard LR for Vanilla to prevent interference
        "HIDDEN_SIZE": 128,  
        "BATCH_SIZE": 64,
        
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "TARGET_UPDATE_FREQ": 1000, 
        
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 200_000, 
        
        "EXPLORATION_SIGMA_START": 0.0,
        "PLOT_UPDATE_INTERVAL": 500
    }

    # =========================================================================
    # ACROBOT-V1 CONFIGS
    # =========================================================================
    hadamard_acrobot_config = {
        "TAG": "Hadamard_Acrobot",
        "USE_HADAMARD": False,             
        "OUTPUT_DIR": str(Path(__file__).resolve().parent / "outputs"),
        
        "ENV_NAME": "Acrobot-v1",
        "NUM_ENVS": 4,
        
        # Auto-Annealing Parameters
        "BASELINE_RETURN": -500.0,         
        "SOLVED_AVG_RETURN": -100.0,       
        "EXPLORATION_SIGMA_START": 0.25,   
        "EXPLORATION_SIGMA_END": 0.01,     
        
        # Enable Prioritized Experience Replay
        "USE_PER": True,
        "PER_ALPHA": 0.6,
        "PER_BETA_START": 0.4,
        
        "TRAIN_SIGMA": 0.0,                
        "REWARD_SCALE": 1.0,               
        
        "EPISODES": 1_500,
        "MAX_STEPS": 500,
        "SEEDS": (1, 2, 3),
        
        "GAMMA": 0.99,
        "LR": 5e-3,             # INCREASED LR: Exploiting off-policy stabilization
        "HIDDEN_SIZE": 128,
        "BATCH_SIZE": 64,
        
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "TARGET_UPDATE_FREQ": 500,
        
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
        
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "REWARD_SCALE": 1.0,
        
        "EPISODES": 1_500,
        "MAX_STEPS": 500,
        "SEEDS": (1, 2, 3),
        
        "GAMMA": 0.99,
        "LR": 1e-3,             # Standard LR
        "HIDDEN_SIZE": 128,
        "BATCH_SIZE": 64,
        
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "TARGET_UPDATE_FREQ": 500,
        
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 60_000,
        
        "PLOT_UPDATE_INTERVAL": 50
    }

    # =========================================================================
    # POINTMAZE U-MAZE CONFIGS
    # =========================================================================
    hadamard_pointmaze_config = {
        "TAG": "Hadamard_PointMaze",
        "USE_HADAMARD": True,               
        "OUTPUT_DIR": str(Path(__file__).resolve().parent / "outputs"),
        
        "ENV_NAME": "PointMaze_UMaze-v3",
        "ENV_KWARGS": {
            "continuing_task": False,
            "reset_target": True
        },
        "NUM_ENVS": 4,
        
        # Auto-Annealing Noise Parameters
        "BASELINE_RETURN": -300.0,          
        "SOLVED_AVG_RETURN": -20.0,         
        "EXPLORATION_SIGMA_START": 0.20,    
        "EXPLORATION_SIGMA_END": 0.01,      
        
        # Enable Prioritized Experience Replay (Crucial for Maze goal discovery)
        "USE_PER": True,
        "PER_ALPHA": 0.6,
        "PER_BETA_START": 0.4,
        
        "TRAIN_SIGMA": 0.0,                 
        "REWARD_SCALE": 0.05,               
        
        "EPISODES": 5_000,
        "MAX_STEPS": 300,
        "SEEDS": (1, 2, 3),
        
        "GAMMA": 0.99,
        "LR": 2e-3,             # INCREASED LR: Safe to aggressively exploit target coordinate 
        "HIDDEN_SIZE": 128,
        "BATCH_SIZE": 64,
        
        "BUFFER_SIZE": 100_000,             
        "MIN_BUFFER_SIZE": 2_000,
        "TARGET_UPDATE_FREQ": 1_000,
        
        "EPS_START": 0.20,
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 20_000,
        
        "PLOT_UPDATE_INTERVAL": 100
    }

    vanilla_pointmaze_config = {
        "TAG": "Vanilla_PointMaze",
        "USE_HADAMARD": False,              
        "OUTPUT_DIR": str(Path(__file__).resolve().parent / "outputs"),
        
        "ENV_NAME": "PointMaze_UMaze-v3",
        "ENV_KWARGS": {
            "continuing_task": False,
            "reset_target": True
        },
        "NUM_ENVS": 4,
        
        "SOLVED_AVG_RETURN": -20.0,
        
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "REWARD_SCALE": 0.05,
        
        "EPISODES": 5_000,
        "MAX_STEPS": 300,
        "SEEDS": (1, 2, 3),
        
        "GAMMA": 0.99,
        "LR": 5e-4,             # Standard LR
        "HIDDEN_SIZE": 128,
        "BATCH_SIZE": 64,
        
        "BUFFER_SIZE": 100_000,
        "MIN_BUFFER_SIZE": 2_000,
        "TARGET_UPDATE_FREQ": 1_000,
        
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 150_000,
        
        "PLOT_UPDATE_INTERVAL": 100
    }
hadamard_mountaincar_config = {
        "TAG": "Hadamard_MountainCar",
        "USE_HADAMARD": True,              # Re-enable LayerNorm for bounded state features
        "OUTPUT_DIR": str(Path(__file__).resolve().parent / "outputs"),
        
        "ENV_NAME": "MountainCar-v0",
        "NUM_ENVS": 4,
        
        # Auto-Annealing Noise
        "BASELINE_RETURN": -200.0,
        "SOLVED_AVG_RETURN": -110.0,
        "EXPLORATION_SIGMA_START": 0.15,
        "EXPLORATION_SIGMA_END": 0.01,
        
        # Enable PER with moderate alpha
        "USE_PER": True,
        "PER_ALPHA": 0.5,
        "PER_BETA_START": 0.4,
        
        "TRAIN_SIGMA": 0.001,              # Small non-zero sigma to penalize feature variance
        "REWARD_SCALE": 1.0,               # Keep standard unscaled rewards for clear TD target gradients
        
        "EPISODES": 2_500,
        "MAX_STEPS": 200,
        "SEEDS": (1, 2, 3),
        
        "GAMMA": 0.99,
        "LR": 1e-3,                        # Stable learning rate prevents early Q-value collapse
        "HIDDEN_SIZE": 128,
        "BATCH_SIZE": 64,
        
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "TARGET_UPDATE_FREQ": 500,
        
        # Crucial Fix: Full random exploration early to guarantee initial goal discovery
        "EPS_START": 1.0,
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 40_000,
        
        "PLOT_UPDATE_INTERVAL": 100
    }


# 2. Vanilla Configuration (Baseline)
vanilla_mountaincar_config = {
    "TAG": "Vanilla_MountainCar",
    "USE_HADAMARD": False,
    "OUTPUT_DIR": str(Path(__file__).resolve().parent / "outputs"),
    
    "ENV_NAME": "MountainCar-v0",
    "NUM_ENVS": 4,
    "ENV_KWARGS": {},
    
    "SOLVED_AVG_RETURN": -110.0,
    
    # Zero Noise Injection & Uniform Buffer
    "EXPLORATION_SIGMA_START": 0.0,
    "EXPLORATION_SIGMA_END": 0.0,
    "TRAIN_SIGMA": 0.0,
    "USE_PER": False,
    "REWARD_SCALE": 0.01,
    
    "EPISODES": 2_500,
    "MAX_STEPS": 200,
    "SEEDS": (1, 2, 3),
    
    "GAMMA": 0.99,
    "LR": 1e-3,                         # Standard LR baseline
    "HIDDEN_SIZE": 128,
    "BATCH_SIZE": 64,
    
    "BUFFER_SIZE": 50_000,
    "MIN_BUFFER_SIZE": 1_000,
    "TARGET_UPDATE_FREQ": 500,
    
    # Standard Epsilon-Greedy Schedule
    "EPS_START": 1.0,
    "EPS_END": 0.05,
    "EPS_DECAY_STEPS": 50_000,
    
    "PLOT_UPDATE_INTERVAL": 50
}   
# run_training_pipeline(frozenlake_8x8_vanilla_config)
# run_training_pipeline(frozenlake_8x8_hadamard_config)
run_training_pipeline(vanilla_acrobot_config)
run_training_pipeline(hadamard_acrobot_config)
# run_training_pipeline(vanilla_pointmaze_config)
# run_training_pipeline(hadamard_pointmaze_config)
# run_training_pipeline(vanilla_mountaincar_config)
# run_training_pipeline(hadamard_mountaincar_config)
