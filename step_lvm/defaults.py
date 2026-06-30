import os
from pathlib import Path


MOVEBENCH_DATA_ROOT = os.environ.get("MOVEBENCH_DATA_ROOT", "/archive/vision/beery/movebench/")

STUDY_SELECTION = "all"
TIMESCALE = "12h"
VALIDATION_SPLIT = "test_temporal"
SEQUENCE_LEN = 512
BATCH_SIZE = 4
CHIP_SIZE = 101
OUTPUT_HW = (CHIP_SIZE, CHIP_SIZE)
NUM_WORKERS = 0
TAXONOMY_CSV = Path("taxonomy_mappings.csv")

N_LAYERS = 4
N_HEADS = 12
MLP_RATIO = 4
DROPOUT = 0.1
LR = 1e-4
SMOKE_STUDY_SELECTION = "Batbayar_26c82518_raw_merged"
SMOKE_SEQUENCE_LEN = 2
SMOKE_BATCH_SIZE = 1
