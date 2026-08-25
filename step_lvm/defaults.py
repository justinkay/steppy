import os
from pathlib import Path


MOVEBENCH_DATA_ROOT = os.environ.get("MOVEBENCH_DATA_ROOT", "/archive/vision/beery/movebench/")
RUNS_DIR = Path("runs")
WANDB_ENTITY = "justinkay"
WANDB_PROJECT = "steppy3"
VALIDATION_MANIFEST = "fixed_validation_v4.json"

STUDY_SELECTION = "all"
TIMESCALES = ("1h", "12h", "1d", "7d")
TIMESCALE = "1h"
TIMESCALE_DEFAULTS = {
    "12h": {"sequence_len": 64},
    "1d": {"sequence_len": 16},
    "7d": {"sequence_len": 8},
}
VALIDATION_SPLITS = ("test_temporal", "test_individual")
VALIDATION_SPLIT = VALIDATION_SPLITS[0]
SEQUENCE_LEN = 128
BATCH_SIZE = 4
NUM_WORKERS = 16
PIN_MEMORY = True
PERSISTENT_WORKERS = True
PREFETCH_FACTOR = 2
ALPHAEARTH_GPU_CACHE = False
SEED = 0
TAXONOMY_CSV = Path("taxonomy_mappings.csv")

ENCODER = "spatial"
NEXT_LOCATION_ENCODING = "movement"
IMAGE_STEM = "vitc"
VIT_PATCH_SIZE = 16
DECODER = "unet"
NUM_FILTERS = 4
MOVEMENT_FILTER_BANK = ("gamma/von_mises=4",)
MOVEMENT_WTA_LOSS = False
MOVEMENT_LENGTH_UNITS = "pixels"
MOVEMENT_LENGTH_PARAMETERIZATION = "softplus"
N_LAYERS = 4
N_HEADS = 12
MLP_RATIO = 4
DROPOUT = 0.1
LR = 1e-4
WEIGHT_DECAY = 0.01
LOG_EVERY = 50
TIMING_EVERY = 50
VAL_EVERY = 5000
VAL_EXAMPLES = 2500
GRAD_CLIP = 0.0
