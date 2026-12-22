import os
from pathlib import Path
from trainer import run_training_pipeline

if __name__ == "__main__":
    try:
        current_dir = Path(__file__).resolve().parent
    except NameError:
        current_dir = Path.cwd()

    if os.path.exists("/kaggle/working"):
        BASE_OUTPUT_DIR = Path("/kaggle/working/outputs")
    else:
        BASE_OUTPUT_DIR = current_dir / "outputs"

    BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_STR = str(BASE_OUTPUT_DIR)



    SHARED_NON_MINATAR_PARAMS = {
        "NUM_ENVS": 4,
        "SEEDS": (1, 2, 3),
        "GAMMA": 0.99,
        "OPTIMIZER": "adam",
        "ADAM_EPS": 1.5e-4,
        "BATCH_SIZE": 64,
        "REWARD_SCALE": 1.0,
        "MAX_TIMESTEPS": None,         # Terminate by EPISODES rather than frame budget
        "PLOT_BY_FRAMES": False,       # Align multi-seed curves by episode index
        "PLOT_UPDATE_INTERVAL": 50,
    }

    SHARED_MINATAR_PARAMS = {
        "NUM_ENVS": 4,
        "USE_LAYERNORM": False,        # Keep False for sparse 10x10 binary MinAtar grids
        "USE_PER": False,
        "PER_ALPHA": 0.5,
        "PER_BETA_START": 0.4,
        "REWARD_SCALE": 1.0,
        "EPISODES": 250_000,
        "SEEDS": (1, 2, 3),
        "GAMMA": 0.99,
        "LR": 2.5e-4,
        "ADAM_EPS": 1.5e-4,
        "RMSPROP_ALPHA": 0.95,
        "RMSPROP_EPS": 0.01,
        "RMSPROP_CENTERED": True,
        "HIDDEN_SIZE": 256,
        "BATCH_SIZE": 64,
        "GRADIENT_STEPS": 2,           # 2 * 64 / 4 = 32 gradient samples/frame (official MinAtar rate)
        "PLOT_BY_FRAMES": True,
        "PLOT_UPDATE_INTERVAL": 50,
    }


    # 1. MINATAR: FREEWAY (Native 2500-frame episodes | 2.5M Frames | Anti-Collapse)
    vanilla_freeway_config = {
        **SHARED_MINATAR_PARAMS,
        "TAG": "Vanilla_MinAtar_Freeway",
        "ENV_NAME": "CustomMinAtarFreeway-v0",
        "OPTIMIZER": "adam",
        "USE_HADAMARD": False,
        "USE_DUELING": False,
        "N_STEP": 1,                       # Avoids car-hit reset (y -> 9) corruption in multi-step returns
        "GRADIENT_STEPS": 2,               # 2 * 64 / 4 = 32 gradient samples/frame (matches official MinAtar)
        "MAX_TIMESTEPS": 2_500_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 30.0,
        "TAU": 0.005,
        "BUFFER_SIZE": 200_000,            # Retains diverse traffic speed/direction configurations
        "MIN_BUFFER_SIZE": 5_000,
        "EPS_START": 1.0,
        "EPS_END": 0.10,                   # Official MinAtar 10% floor keeps Down/No-op dodges in buffer
        "EPS_DECAY_STEPS": 100_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    hadamard_freeway_config = {
        **SHARED_MINATAR_PARAMS,
        "TAG": "Hadamard_MinAtar_Freeway",
        "ENV_NAME": "CustomMinAtarFreeway-v0",
        "OPTIMIZER": "adam",
        "USE_HADAMARD": True,
        "USE_DUELING": False,
        "N_STEP": 1,
        "GRADIENT_STEPS": 2,               # 32 gradient samples/frame prevents action-gap collapse
        "MAX_TIMESTEPS": 2_500_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 30.0,
        "TAU": 0.005,
        "BUFFER_SIZE": 200_000,
        "MIN_BUFFER_SIZE": 5_000,
        "EPS_START": 1.0,
        "EPS_END": 0.10,
        "EPS_DECAY_STEPS": 100_000,
        "EXPLORATION_SIGMA_START": 0.04,
        "EXPLORATION_SIGMA_END": 0.015,
        "TRAIN_SIGMA": 0.02,
        "TRAIN_SIGMA_WARMUP": 100_000,
        "BIAS_WEIGHT": 0.5,
        "ONLINE_REG_WEIGHT": 0.0,          # Prevents readout weight shrinkage when Q(s, a) in [0.65, 1.0]
        "OUTPUT_DIR": OUTPUT_STR,
    }

    # 2. MINATAR: SPACE INVADERS (2M Frames | 1.0 UTD | 150k Eps Decay)
    vanilla_space_invaders_config = {
        **SHARED_MINATAR_PARAMS,
        "TAG": "Vanilla_MinAtar_SpaceInvaders",
        "ENV_NAME": "CustomMinAtarSpace_invaders-v0",
        "OPTIMIZER": "adam",
        "USE_HADAMARD": False,
        "USE_DUELING": False,
        "N_STEP": 3,
        "MAX_TIMESTEPS": 2_000_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 60.0,
        "TAU": 0.005,
        "BUFFER_SIZE": 100_000,
        "MIN_BUFFER_SIZE": 2_000,
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 150_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    hadamard_space_invaders_config = {
        **SHARED_MINATAR_PARAMS,
        "TAG": "Hadamard_MinAtar_SpaceInvaders",
        "ENV_NAME": "CustomMinAtarSpace_invaders-v0",
        "OPTIMIZER": "adam",
        "USE_HADAMARD": True,
        "USE_DUELING": False,
        "N_STEP": 3,
        "MAX_TIMESTEPS": 2_000_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 60.0,
        "TAU": 0.005,
        "BUFFER_SIZE": 100_000,
        "MIN_BUFFER_SIZE": 2_000,
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 150_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.04,
        "TRAIN_SIGMA_WARMUP": 150_000,
        "BIAS_WEIGHT": 1.0,
        "ONLINE_REG_WEIGHT": 1.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    # 3. MINATAR: ASTERIX (4M Frames | 32 Samples/Frame | EPS_END = 0.05 | 1-Step)
    vanilla_asterix_config = {
        **SHARED_MINATAR_PARAMS,
        "TAG": "Vanilla_MinAtar_Asterix",
        "ENV_NAME": "CustomMinAtarAsterix-v0",
        "OPTIMIZER": "adam",
        "USE_HADAMARD": False,
        "USE_DUELING": True,
        "N_STEP": 1,
        "MAX_TIMESTEPS": 4_000_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 30.0,
        "TAU": 0.005,
        "BUFFER_SIZE": 200_000,
        "MIN_BUFFER_SIZE": 5_000,
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 200_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    hadamard_asterix_config = {
        **SHARED_MINATAR_PARAMS,
        "TAG": "Hadamard_MinAtar_Asterix",
        "ENV_NAME": "CustomMinAtarAsterix-v0",
        "OPTIMIZER": "adam",
        "USE_HADAMARD": True,
        "USE_DUELING": True,
        "N_STEP": 1,
        "MAX_TIMESTEPS": 4_000_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 30.0,
        "TAU": 0.005,
        "BUFFER_SIZE": 200_000,
        "MIN_BUFFER_SIZE": 5_000,
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 200_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.03,
        "TRAIN_SIGMA_WARMUP": 200_000,
        "BIAS_WEIGHT": 1.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    # 4. MINATAR: BREAKOUT (4M Frames | 32 Samples/Frame | EPS_END = 0.05)
    vanilla_breakout_config = {
        **SHARED_MINATAR_PARAMS,
        "TAG": "Vanilla_MinAtar_Breakout",
        "ENV_NAME": "CustomMinAtarBreakout-v0",
        "OPTIMIZER": "rmsprop",
        "USE_HADAMARD": False,
        "USE_DUELING": True,
        "N_STEP": 3,
        "MAX_TIMESTEPS": 4_000_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 40.0,
        "TAU": None,
        "TARGET_UPDATE_FREQ": 2_000,   # 2,000 frames = 1,000 gradient updates at GRADIENT_STEPS=2
        "BUFFER_SIZE": 200_000,
        "MIN_BUFFER_SIZE": 5_000,
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 200_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    hadamard_breakout_config = {
        **SHARED_MINATAR_PARAMS,
        "TAG": "Hadamard_MinAtar_Breakout",
        "ENV_NAME": "CustomMinAtarBreakout-v0",
        "OPTIMIZER": "rmsprop",
        "USE_HADAMARD": True,
        "USE_DUELING": True,
        "N_STEP": 3,
        "MAX_TIMESTEPS": 4_000_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 40.0,
        "TAU": None,
        "TARGET_UPDATE_FREQ": 2_000,
        "BUFFER_SIZE": 200_000,
        "MIN_BUFFER_SIZE": 5_000,
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 200_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.04,
        "TRAIN_SIGMA_WARMUP": 200_000,
        "BIAS_WEIGHT": 1.0,
        "ONLINE_REG_WEIGHT": 1.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    # 5. MINATAR: SEAQUEST (5M Frames | 32 Samples/Frame | EPS_END = 0.05 | 1-Step)
    vanilla_seaquest_config = {
        **SHARED_MINATAR_PARAMS,
        "TAG": "Vanilla_MinAtar_Seaquest",
        "ENV_NAME": "CustomMinAtarSeaquest-v0",
        "OPTIMIZER": "rmsprop",
        "USE_HADAMARD": False,
        "USE_DUELING": True,
        "N_STEP": 1,
        "MAX_TIMESTEPS": 5_000_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 30.0,
        "TAU": None,
        "TARGET_UPDATE_FREQ": 2_000,   # 2,000 frames = 1,000 gradient updates at GRADIENT_STEPS=2
        "BUFFER_SIZE": 200_000,
        "MIN_BUFFER_SIZE": 5_000,
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 250_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    hadamard_seaquest_config = {
        **SHARED_MINATAR_PARAMS,
        "TAG": "Hadamard_MinAtar_Seaquest",
        "ENV_NAME": "CustomMinAtarSeaquest-v0",
        "OPTIMIZER": "rmsprop",
        "USE_HADAMARD": True,
        "USE_DUELING": True,
        "N_STEP": 1,
        "MAX_TIMESTEPS": 5_000_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 30.0,
        "TAU": None,
        "TARGET_UPDATE_FREQ": 2_000,
        "BUFFER_SIZE": 200_000,
        "MIN_BUFFER_SIZE": 5_000,
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 250_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.03,
        "TRAIN_SIGMA_WARMUP": 250_000,
        "BIAS_WEIGHT": 1.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }
    vanilla_cartpole_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Vanilla_CartPole_v1",
        "ENV_NAME": "CartPole-v1",
        "USE_HADAMARD": False,
        "USE_LAYERNORM": False,
        "USE_DUELING": True,
        "N_STEP": 1,
        "USE_PER": False,
        "EPISODES": 600,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 475.0,
        "HIDDEN_SIZE": 128,
        "LR": 1.0e-3,
        "GRADIENT_STEPS": 2,
        "TAU": 0.005,
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "EPS_START": 1.0,
        "EPS_END": 0.01,
        "EPS_DECAY_STEPS": 15_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    hadamard_cartpole_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Hadamard_CartPole_v1",
        "ENV_NAME": "CartPole-v1",
        "USE_HADAMARD": True,
        "USE_LAYERNORM": True,
        "USE_DUELING": True,
        "N_STEP": 1,
        "USE_PER": False,
        "EPISODES": 600,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 475.0,
        "HIDDEN_SIZE": 128,
        "LR": 1.0e-3,
        "GRADIENT_STEPS": 2,
        "TAU": 0.005,
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "EPS_START": 0.20,
        "EPS_END": 0.01,
        "EPS_DECAY_STEPS": 15_000,
        "EXPLORATION_SIGMA_START": 0.15,
        "EXPLORATION_SIGMA_END": 0.01,
        "TRAIN_SIGMA": 0.03,
        "TRAIN_SIGMA_WARMUP": 15_000,
        "BIAS_WEIGHT": 1.0,
        "ONLINE_REG_WEIGHT": 1.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    # 7. ACROBOT-V1 (5-Step + Fast-Flush Buffer + Target-Only Reg)
    vanilla_acrobot_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Vanilla_Acrobot_v1",
        "ENV_NAME": "Acrobot-v1",
        "USE_HADAMARD": False,
        "USE_LAYERNORM": False,
        "USE_DUELING": True,
        "N_STEP": 5,
        "USE_PER": False,
        "EPISODES": 800,
        "BASELINE_RETURN": -500.0,
        "SOLVED_AVG_RETURN": -100.0,
        "HIDDEN_SIZE": 256,
        "LR": 5.0e-4,
        "GRADIENT_STEPS": 2,
        "TAU": 0.01,
        "BUFFER_SIZE": 30_000,
        "MIN_BUFFER_SIZE": 1_500,
        "EPS_START": 1.0,
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 100_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    hadamard_acrobot_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Hadamard_Acrobot_v1",
        "ENV_NAME": "Acrobot-v1",
        "USE_HADAMARD": True,
        "USE_LAYERNORM": True,
        "USE_DUELING": True,
        "N_STEP": 5,
        "USE_PER": False,
        "EPISODES": 800,
        "BASELINE_RETURN": -500.0,
        "SOLVED_AVG_RETURN": -100.0,
        "HIDDEN_SIZE": 256,
        "LR": 5.0e-4,
        "GRADIENT_STEPS": 2,
        "TAU": 0.01,
        "BUFFER_SIZE": 30_000,
        "MIN_BUFFER_SIZE": 1_500,
        "EPS_START": 0.50,
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 100_000,
        "EXPLORATION_SIGMA_START": 0.10,
        "EXPLORATION_SIGMA_END": 0.01,
        "TRAIN_SIGMA": 0.02,
        "TRAIN_SIGMA_WARMUP": 100_000,
        "BIAS_WEIGHT": 0.5,
        "ONLINE_REG_WEIGHT": 0.0,         # Prevents negative-step-cost bias collapse
        "OUTPUT_DIR": OUTPUT_STR,
    }

    # 8. MOUNTAINCAR-V0 (Anti-Collapse Single-Stream + Slow Target Drift)
    # =========================================================================
    # MOUNTAINCAR-V0 (Optimistic 1-Step + Low-Jitter Feature Exploration)
    # =========================================================================
    vanilla_mountaincar_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Vanilla_MountainCar_v0",
        "ENV_NAME": "MountainCar-v0",
        "USE_HADAMARD": False,
        "USE_LAYERNORM": False,
        "USE_DUELING": True,             # Avoids V(s) ~ -80 swamping small action advantages
        "N_STEP": 1,                      # Preserves optimistic Q-ridges during valley exploration
        "USE_PER": False,
        "EPISODES": 3_000,
        "BASELINE_RETURN": -200.0,
        "SOLVED_AVG_RETURN": -110.0,
        "HIDDEN_SIZE": 128,
        "LR": 1.0e-3,
        "GRADIENT_STEPS": 2,
        "TAU": 0.005,
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "EPS_START": 1.0,
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 80_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    hadamard_mountaincar_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Hadamard_MountainCar_v0",
        "ENV_NAME": "MountainCar-v0",
        "USE_HADAMARD": True,
        "USE_LAYERNORM": True,             # Preserves small velocity magnitude in 2D state
        "USE_DUELING": True,              # Avoids V(s) ~ -80 swamping small action advantages
        "N_STEP": 1,
        "USE_PER": False,
        "EPISODES": 3_000,
        "BASELINE_RETURN": -200.0,
        "SOLVED_AVG_RETURN": -110.0,
        "HIDDEN_SIZE": 128,
        "LR": 1.0e-3,
        "GRADIENT_STEPS": 2,
        "TAU": 0.005,
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "EPS_START": 1.0,
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 80_000,
        "EXPLORATION_SIGMA_START": 0.03,  # Gentle tie-breaking without scrambling swing-ups
        "EXPLORATION_SIGMA_END": 0.002,
        "TRAIN_SIGMA": 0.01,              # Accelerates Bellman backups on novel high-wall states
        "TRAIN_SIGMA_WARMUP": 80_000,
        "BIAS_WEIGHT": 1.0,
        "ONLINE_REG_WEIGHT": 0.0,         # Prevents bias-only constant Q = -100 collapse
        "OUTPUT_DIR": OUTPUT_STR,
    }

    # 9. LUNARLANDER-V3 (Reward Scaled 0.1x + Hover-Plateau Guard)
    vanilla_lunarlander_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Vanilla_LunarLander_v3",
        "ENV_NAME": "LunarLander-v3",
        "USE_HADAMARD": False,
        "USE_LAYERNORM": False,
        "USE_DUELING": True,
        "N_STEP": 3,
        "USE_PER": False,
        "EPISODES": 1_500,
        "BASELINE_RETURN": -250.0,
        "SOLVED_AVG_RETURN": 200.0,
        "HIDDEN_SIZE": 256,
        "LR": 5.0e-4,
        "REWARD_SCALE": 0.1,
        "GRADIENT_STEPS": 2,
        "TAU": 0.005,
        "BUFFER_SIZE": 100_000,
        "MIN_BUFFER_SIZE": 2_000,
        "EPS_START": 1.0,
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 80_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    hadamard_lunarlander_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Hadamard_LunarLander_v3",
        "ENV_NAME": "LunarLander-v3",
        "USE_HADAMARD": True,
        "USE_LAYERNORM": True,
        "USE_DUELING": True,
        "N_STEP": 3,
        "USE_PER": False,
        "EPISODES": 1_500,
        "BASELINE_RETURN": -250.0,
        "SOLVED_AVG_RETURN": 200.0,
        "HIDDEN_SIZE": 256,
        "LR": 5.0e-4,
        "REWARD_SCALE": 0.1,
        "GRADIENT_STEPS": 2,
        "TAU": 0.005,
        "BUFFER_SIZE": 100_000,
        "MIN_BUFFER_SIZE": 2_000,
        "EPS_START": 0.40,
        "EPS_END": 0.01,
        "EPS_DECAY_STEPS": 80_000,
        "EXPLORATION_SIGMA_START": 0.12,
        "EXPLORATION_SIGMA_END": 0.01,
        "TRAIN_SIGMA": 0.03,
        "TRAIN_SIGMA_WARMUP": 80_000,
        "BIAS_WEIGHT": 0.5,
        "ONLINE_REG_WEIGHT": 1.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    # 10. FROZENLAKE-V1 (Discrete One-Hot + Slippery Ceiling Calibrated)
    vanilla_frozenlake_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Vanilla_FrozenLake_v1",
        "ENV_NAME": "FrozenLake-v1",
        "USE_HADAMARD": False,
        "USE_LAYERNORM": False,
        "USE_DUELING": False,
        "N_STEP": 1,
        "USE_PER": False,
        "EPISODES": 5_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 0.70,
        "HIDDEN_SIZE": 128,
        "LR": 5.0e-4,
        "GRADIENT_STEPS": 2,
        "TAU": 0.005,
        "BUFFER_SIZE": 10_000,
        "MIN_BUFFER_SIZE": 500,
        "EPS_START": 1.0,
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 12_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    hadamard_frozenlake_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Hadamard_FrozenLake_v1",
        "ENV_NAME": "FrozenLake-v1",
        "USE_HADAMARD": True,
        "USE_LAYERNORM": False,             # Keep False for discrete one-hot state inputs
        "USE_DUELING": False,
        "N_STEP": 1,
        "USE_PER": False,
        "EPISODES": 5_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 0.70,
        "HIDDEN_SIZE": 128,
        "LR": 5.0e-4,
        "GRADIENT_STEPS": 2,
        "TAU": 0.005,
        "BUFFER_SIZE": 10_000,
        "MIN_BUFFER_SIZE": 500,
        "EPS_START": 0.60,
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 12_000,
        "EXPLORATION_SIGMA_START": 0.08,
        "EXPLORATION_SIGMA_END": 0.01,
        "TRAIN_SIGMA": 0.02,
        "TRAIN_SIGMA_WARMUP": 12_000,
        "BIAS_WEIGHT": 0.5,
        "ONLINE_REG_WEIGHT": 1.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    # 11. POINTMAZE_UMAZE-V3 (Episodic Goal Termination + 5-Step + Fast-Flush Buffer)
    vanilla_pointmaze_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Vanilla_PointMaze_UMaze_v3",
        "ENV_NAME": "PointMaze_UMaze-v3",
        "ENV_KWARGS": {"continuing_task": False},
        "USE_HADAMARD": False,
        "USE_LAYERNORM": False,
        "USE_DUELING": True,
        "N_STEP": 5,
        "USE_PER": False,
        "EPISODES": 500,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 0.85,
        "HIDDEN_SIZE": 256,
        "LR": 5.0e-4,
        "GRADIENT_STEPS": 1,
        "TAU": 0.01,
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 2_000,
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 120_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

    hadamard_pointmaze_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Hadamard_PointMaze_UMaze_v3",
        "ENV_NAME": "PointMaze_UMaze-v3",
        "ENV_KWARGS": {"continuing_task": False},
        "USE_HADAMARD": True,
        "USE_LAYERNORM": True,
        "USE_DUELING": True,
        "N_STEP": 5,
        "USE_PER": False,
        "EPISODES": 500,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 0.85,
        "HIDDEN_SIZE": 256,
        "LR": 5.0e-4,
        "GRADIENT_STEPS": 1,
        "TAU": 0.01,
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 2_000,
        "EPS_START": 0.50,
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 120_000,
        "EXPLORATION_SIGMA_START": 0.10,
        "EXPLORATION_SIGMA_END": 0.01,
        "TRAIN_SIGMA": 0.02,
        "TRAIN_SIGMA_WARMUP": 120_000,
        "BIAS_WEIGHT": 0.5,
        "ONLINE_REG_WEIGHT": 1.0,
        "OUTPUT_DIR": OUTPUT_STR,
    }

from gymnasium.envs.toy_text.frozen_lake import generate_random_map

# Pre-generate a single valid 16x16 map shared across all 4 vectorized workers and seeds
FROZENLAKE_16X16_MAP = generate_random_map(size=16, p=0.85, seed=42)

# =========================================================================
# FROZENLAKE-V1 16x16 (256 One-Hot States | 5-Step | 500-Step Horizon)
# =========================================================================
vanilla_frozenlake_16x16_config = {
    **SHARED_NON_MINATAR_PARAMS,
    "TAG": "Vanilla_FrozenLake_16x16",
    "ENV_NAME": "FrozenLake-v1",
    "ENV_KWARGS": {
        "desc": FROZENLAKE_16X16_MAP,
        "is_slippery": False,
        "max_episode_steps": 500,
    },
    "USE_HADAMARD": False,
    "USE_LAYERNORM": False,
    "USE_DUELING": False,
    "N_STEP": 5,                       # Propagates +1.0 goal across 30+ step path 5x faster
    "USE_PER": False,
    "EPISODES": 10_000,
    "BASELINE_RETURN": 0.0,
    "SOLVED_AVG_RETURN": 0.90,
    "HIDDEN_SIZE": 256,                # Sized for 256 discrete one-hot state inputs
    "LR": 5.0e-4,
    "GRADIENT_STEPS": 2,
    "TAU": 0.005,
    "BUFFER_SIZE": 100_000,
    "MIN_BUFFER_SIZE": 2_000,
    "EPS_START": 1.0,
    "EPS_END": 0.02,
    "EPS_DECAY_STEPS": 150_000,
    "EXPLORATION_SIGMA_START": 0.0,
    "EXPLORATION_SIGMA_END": 0.0,
    "TRAIN_SIGMA": 0.0,
    "BIAS_WEIGHT": 0.0,
    "ONLINE_REG_WEIGHT": 0.0,
    "OUTPUT_DIR": OUTPUT_STR,
}

hadamard_frozenlake_16x16_config = {
    **SHARED_NON_MINATAR_PARAMS,
    "TAG": "Hadamard_FrozenLake_16x16",
    "ENV_NAME": "FrozenLake-v1",
    "ENV_KWARGS": {
        "desc": FROZENLAKE_16X16_MAP,
        "is_slippery": False,
        "max_episode_steps": 500,
    },
    "USE_HADAMARD": True,
    "USE_LAYERNORM": False,            # Keep False for discrete one-hot state inputs
    "USE_DUELING": False,
    "N_STEP": 5,
    "USE_PER": False,
    "EPISODES": 10_000,
    "BASELINE_RETURN": 0.0,
    "SOLVED_AVG_RETURN": 0.90,
    "HIDDEN_SIZE": 256,
    "LR": 5.0e-4,
    "GRADIENT_STEPS": 2,
    "TAU": 0.005,
    "BUFFER_SIZE": 100_000,
    "MIN_BUFFER_SIZE": 2_000,
    "EPS_START": 0.80,                 # High initial exploration to discover (15, 15) across holes
    "EPS_END": 0.02,
    "EPS_DECAY_STEPS": 150_000,
    "EXPLORATION_SIGMA_START": 0.08,
    "EXPLORATION_SIGMA_END": 0.01,
    "TRAIN_SIGMA": 0.02,
    "TRAIN_SIGMA_WARMUP": 150_000,
    "BIAS_WEIGHT": 1.0,
    "ONLINE_REG_WEIGHT": 1.0,          # Positive-reward task; distributes 256-state features
    "OUTPUT_DIR": OUTPUT_STR,
}
# =========================================================================
    # FROZENLAKE-V1 8x8 (64 One-Hot States | 3-Step | Built-In 8x8 Map)
    # =========================================================================
vanilla_frozenlake_8x8_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Vanilla_FrozenLake_8x8",
        "ENV_NAME": "FrozenLake-v1",
        "ENV_KWARGS": {
            "map_name": "8x8",
            "is_slippery": True,
        },
        "USE_HADAMARD": False,
        "USE_LAYERNORM": False,
        "USE_DUELING": False,
        "N_STEP": 3,                       # Propagates +1.0 goal across ~14-step path 3x faster
        "USE_PER": False,
        "EPISODES": 10_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 0.70,         # Standard 8x8 slippery optimal ceiling is ~0.81
        "HIDDEN_SIZE": 256,                # Cleanly separates 64 discrete one-hot states
        "LR": 5.0e-4,
        "GRADIENT_STEPS": 2,
        "TAU": 0.005,
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "EPS_START": 1.0,
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 80_000,
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
}

hadamard_frozenlake_8x8_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Hadamard_FrozenLake_8x8",
        "ENV_NAME": "FrozenLake-v1",
        "ENV_KWARGS": {
            "map_name": "8x8",
            "is_slippery": True,
        },
        "USE_HADAMARD": True,
        "USE_LAYERNORM": False,            # Keep False for unit-norm discrete one-hot inputs
        "USE_DUELING": False,
        "N_STEP": 3,
        "USE_PER": False,
        "EPISODES": 10_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 0.70,
        "HIDDEN_SIZE": 256,
        "LR": 5.0e-4,
        "GRADIENT_STEPS": 2,
        "TAU": 0.005,
        "BUFFER_SIZE": 50_000,
        "MIN_BUFFER_SIZE": 1_000,
        "EPS_START": 0.80,                 # High initial exploration to overcome 0.15% random hit rate
        "EPS_END": 0.02,
        "EPS_DECAY_STEPS": 80_000,
        "EXPLORATION_SIGMA_START": 0.08,
        "EXPLORATION_SIGMA_END": 0.01,
        "TRAIN_SIGMA": 0.02,
        "TRAIN_SIGMA_WARMUP": 80_000,
        "BIAS_WEIGHT": 0.5,
        "ONLINE_REG_WEIGHT": 1.0,          # Positive-reward task; distributes 64-state features
        "OUTPUT_DIR": OUTPUT_STR,
}

# =========================================================================
    # FROZENLAKE-V1 16x16 SLIPPERY (1-Step Slip-Safe + Continuous BFS Potential)
    # =========================================================================
vanilla_frozenlake_16x16_slippery_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Vanilla_FrozenLake_16x16_Slippery",
        "ENV_NAME": "FrozenLake16x16Shaped-v0",
        "USE_HADAMARD": False,
        "USE_LAYERNORM": False,
        "USE_DUELING": True,
        "N_STEP": 1,                       # Critical: 1-step avoids 2/3 perpendicular slip trace noise
        "USE_PER": False,
        "EPISODES": 12_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 0.50,
        "HIDDEN_SIZE": 256,
        "LR": 1.0e-3,
        "GRADIENT_STEPS": 2,
        "TAU": 0.01,
        "BUFFER_SIZE": 100_000,
        "MIN_BUFFER_SIZE": 2_000,
        "EPS_START": 1.0,
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 450_000,        # Sustains exploration across ~3,000 episodes
        "EXPLORATION_SIGMA_START": 0.0,
        "EXPLORATION_SIGMA_END": 0.0,
        "TRAIN_SIGMA": 0.0,
        "BIAS_WEIGHT": 0.0,
        "ONLINE_REG_WEIGHT": 0.0,
        "OUTPUT_DIR": OUTPUT_STR,
}

hadamard_frozenlake_16x16_slippery_config = {
        **SHARED_NON_MINATAR_PARAMS,
        "TAG": "Hadamard_FrozenLake_16x16_Slippery",
        "ENV_NAME": "FrozenLake16x16Shaped-v0",
        "USE_HADAMARD": True,
        "USE_LAYERNORM": False,            # Keep False for unit-norm discrete one-hot inputs
        "USE_DUELING": True,
        "N_STEP": 1,                       # Critical: 1-step avoids 2/3 perpendicular slip trace noise
        "USE_PER": False,
        "EPISODES": 12_000,
        "BASELINE_RETURN": 0.0,
        "SOLVED_AVG_RETURN": 0.50,
        "HIDDEN_SIZE": 256,
        "LR": 1.0e-3,
        "GRADIENT_STEPS": 2,
        "TAU": 0.01,
        "BUFFER_SIZE": 100_000,
        "MIN_BUFFER_SIZE": 2_000,
        "EPS_START": 1.0,                  # Full initial epsilon-greedy exploration across 256 states
        "EPS_END": 0.05,
        "EPS_DECAY_STEPS": 450_000,
        "EXPLORATION_SIGMA_START": 0.03,
        "EXPLORATION_SIGMA_END": 0.005,
        "TRAIN_SIGMA": 0.02,
        "TRAIN_SIGMA_WARMUP": 450_000,
        "BIAS_WEIGHT": 1.0,
        "ONLINE_REG_WEIGHT": 0.0,          # Keeps 256 one-hot tile values sharp near hole edges
        "OUTPUT_DIR": OUTPUT_STR,
    }


# run_training_pipeline(vanilla_freeway_config)
# run_training_pipeline(hadamard_freeway_config)
# run_training_pipeline(vanilla_seaquest_config)
# run_training_pipeline(hadamard_seaquest_config)
# run_training_pipeline(vanilla_breakout_config)
# run_training_pipeline(hadamard_breakout_config)
# run_training_pipeline(vanilla_asterix_config)
# run_training_pipeline(hadamard_asterix_config)
# run_training_pipeline(vanilla_space_invaders_config)
# run_training_pipeline(hadamard_space_invaders_config)
run_training_pipeline(vanilla_cartpole_config)
run_training_pipeline(hadamard_cartpole_config)
run_training_pipeline(vanilla_acrobot_config)
run_training_pipeline(hadamard_acrobot_config)
run_training_pipeline(vanilla_mountaincar_config)
run_training_pipeline(hadamard_mountaincar_config)
run_training_pipeline(vanilla_lunarlander_config)
run_training_pipeline(hadamard_lunarlander_config)
run_training_pipeline(vanilla_frozenlake_config)
run_training_pipeline(hadamard_frozenlake_config)
run_training_pipeline(vanilla_pointmaze_config)
run_training_pipeline(hadamard_pointmaze_config)
run_training_pipeline(vanilla_frozenlake_16x16_config)
run_training_pipeline(hadamard_frozenlake_16x16_config)
run_training_pipeline(vanilla_frozenlake_8x8_config)
run_training_pipeline(hadamard_frozenlake_8x8_config)
# run_training_pipeline(vanilla_frozenlake_16x16_slippery_config)
# run_training_pipeline(hadamard_frozenlake_16x16_slippery_config)
