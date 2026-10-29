from pathlib import Path
from svd_analyzer import run_svd_analysis

if __name__ == "__main__":
    
    # Example 1: FrozenLake 4x4 Analysis
    fl_4x4_config = {
        "TITLE": "FrozenLake 4x4",
        "ENV_NAME": "FrozenLake-v1",
        "VANILLA_MODEL_PATH": "outputs/seed_2/fl_model.pt",
        "HADAMARD_MODEL_PATH": "outputs/seed_2/hadamard_fl_model.pt",
        "OUTPUT_PLOT_PATH": "outputs/singular_value_decay_frozenlake_4x4.png",
        "HIDDEN_SIZE": 64,
        "NUM_STATES_TO_COLLECT": 200
    }

    # Example 2: FrozenLake 8x8 Analysis
    fl_8x8_config = {
        "TITLE": "FrozenLake 8x8",
        "ENV_NAME": "FrozenLake-v1",
        "ENV_KWARGS": {"map_name": "8x8", "is_slippery": True},
        "VANILLA_MODEL_PATH": "outputs\\seed_3\\Vanilla_FrozenLake_8x8_model.pt",
        "HADAMARD_MODEL_PATH": "outputs\\seed_3\\Hadamard_FrozenLake_8x8_model.pt",
        "OUTPUT_PLOT_PATH": "outputs/singular_value_decay_frozenlake_8x8_3.png",
        "HIDDEN_SIZE": 128,
        "NUM_STATES_TO_COLLECT": 300
    }
    acrobot_config={
        "TITLE": "Acrobot",
        "ENV_NAME": "Acrobot-v1",
        "HADAMARD_USE_LAYERNORM": False,
        "VANILLA_MODEL_PATH": "outputs\\seed_3\\Vanilla_Acrobot_model.pt",
        "HADAMARD_MODEL_PATH": "outputs\\seed_3\\Hadamard_Acrobot_model.pt",
        "OUTPUT_PLOT_PATH": "outputs/singular_value_decay_acrobot_3.png",
        "HIDDEN_SIZE": 128,
        "NUM_STATES_TO_COLLECT": 200
    }
    pointmaze_config={
        "TITLE": "PointMaze",
        "ENV_NAME": "PointMaze_UMaze-v3",
        # "HADAMARD_USE_LAYERNORM": False,
        "VANILLA_MODEL_PATH": "outputs\\seed_3\\Vanilla_PointMaze_model.pt",
        "HADAMARD_MODEL_PATH": "outputs\\seed_3\\Hadamard_PointMaze_model.pt",
        "OUTPUT_PLOT_PATH": "outputs/singular_value_decay_pointmaze_3.png",
        "HIDDEN_SIZE": 128,
        "NUM_STATES_TO_COLLECT": 200
    }
    # Execute SVD analysis for desired configuration
    # run_svd_analysis(fl_4x4_config)
    # run_svd_analysis(fl_8x8_config)
    # run_svd_analysis(pointmaze_config)
    run_svd_analysis(acrobot_config)
    # run_svd_analysis(mountaincar_config)