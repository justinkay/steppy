import os
from pathlib import Path

from reference.preparation.timescales import MOVEMENT_TIMESCALES


MOVEBENCH_DATA_ROOT = Path(
    os.environ.get("MOVEBENCH_DATA_ROOT", "/archive/vision/beery/movebench/")
)
TRAIN_DATASET = MOVEBENCH_DATA_ROOT / "compiled/training"
EVALUATION_DATASET = MOVEBENCH_DATA_ROOT / "compiled/evaluation"
RUNS_DIR = Path("runs")
WANDB_ENTITY = "justinkay"
WANDB_PROJECT = "steppy3"
VALIDATION_MANIFEST = "fixed_validation_v5.json"
MODEL_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs/models/movement-only-continuous-unified.yaml"
)

STUDY_SELECTION = "all"
TIMESCALES = tuple(MOVEMENT_TIMESCALES)
TIMESCALE = "1h"
TIMESCALE_DEFAULTS = {
    "12h": {"sequence_len": 64},
    "1d": {"sequence_len": 16},
    "7d": {"sequence_len": 8},
}
VALIDATION_SPLITS = ("test_temporal", "test_individual")
VALIDATION_SPLIT = VALIDATION_SPLITS[0]
SEQUENCE_LEN = 128
BATCH_SIZE = 8
NUM_WORKERS = 4
PIN_MEMORY = True
PERSISTENT_WORKERS = True
PREFETCH_FACTOR = 2
SEED = 0
TAXONOMY_CSV = Path("taxonomy_mappings.csv")

NEXT_LOCATION_ENCODING = "movement"
DECODER = "movement"
NUM_CATEGORICAL_FILTERS = 2
MOVEMENT_FILTER_BANK = ("gamma/von_mises=16",)
MOVEMENT_WTA_LOSS = False
MOVEMENT_CONTINUOUS_PDF = False
MOVEMENT_LENGTH_UNITS = "meters"
MOVEMENT_LENGTH_PARAMETERIZATION = "log-mean"
N_LAYERS = 4
N_HEADS = 12
MLP_RATIO = 4
DROPOUT = 0.1
LR = 2.5e-5
WEIGHT_DECAY = 0.01
EMA_ALPHA = 0.999
LOG_EVERY = 50
TIMING_EVERY = 50
VAL_EVERY = 1250
VAL_EXAMPLES = 5000
GRAD_CLIP = 0.0
