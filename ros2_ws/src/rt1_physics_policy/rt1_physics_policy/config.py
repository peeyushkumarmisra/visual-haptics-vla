# ==================================================================================================
# config.py
# --------------------------------------------------------------------------------------------------
# Target:
#     Constants shared by training (Phase 3) and the live node (Phase 4), so the
#       two can never disagree on frame count, image size, normalisation or bins.
# ==================================================================================================

from pathlib import Path

# --- 1. PATHS (all under the bind-mounted data folder, so they survive `docker compose down`)
DATA_ROOT  = Path("/workspace/data")
EMBED_PATH = DATA_ROOT / "prompt_embeddings.npz"
RUNS_ROOT  = DATA_ROOT / "runs"

# ------------------ Model Input -------------------------------------------------------------------
NUMS_FRAMES     = 6
IMAGE_SIZE      = 224
EMBED_DIM       = 384
IMAGENET_MEAN   = (0.485, 0.456, 0.406)
IMAGENET_STD    = (0.229, 0.224, 0.225)

# --------------------------- ACTIONS --------------------------------------------------------------
# dims 0-3: joint deltas to the next 5 Hz step [rad] (limits from G3 action_limits.json)
# dim 4   : ABSOLUTE grip force for the next step [N] (> 0 squeeze, < 0 open).
#           The expert's force is piecewise constant (-1, 0.3, 2, 4.5, 3, 6 N), so a
#           delta is ~0 on almost every step and its percentile limits collapse.
NUM_BINS    = 256
ACTION_DIM  = 5
ACTION_NAME = ("d_joint1_rad", "d_joint2_rad", "d_joint3_rad", "d_joint4_rad", "grip_force_n")
GRIP_FORCE_RANGE = (-1.0, 7.0)      # 7 N = gripper controller max squeeze

# --------------------------- PROMPTS (text must match mystery_spawner.py PROMPTS) -----------------
PROMPT_TEXTS = {
    "P_STIFF_0": "sort by stiffness: put  soft blocks in the blue bin",
    "P_STIFF_1": "sort by stiffness: put  soft blocks in the  red bin",
    "P_MASS_0" : "sort by weight:    put light blocks in the blue bin",
    "P_MASS_1" : "sort by weight:    put light blocks in the  red bin",
}
PROMPT_SWAP = {
    "P_STIFF_0" : "P_STIFF_1", 
    "P_STIFF_1" : "P_STIFF_0",
    "P_MASS_0"  : "P_MASS_1", 
    "P_MASS_1"  : "P_MASS_0"
}

# ------- FSM STATE CODES (copy of rt1_interfaces/msg/FsmStatus.msg; training needs no ROS) ------
FSM_HOME = 1
FSM_ROUTE_BIN = 5
