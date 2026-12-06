"""
config.py (Part 2) - every path, constant and hyper-parameter for ViT + Transformer.
Part 1's data files are only READ. Part 2 outputs go to saved_models_vit/ and outputs_vit/.
"""
from pathlib import Path

# ---- paths ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images" / "Images"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_PATH = PROCESSED_DIR / "splits.json"                # Part 1's split (reused)
CLEAN_CAPTIONS_PATH = PROCESSED_DIR / "clean_captions.csv" # Part 1's cleaned captions
VOCAB_PATH = PROJECT_ROOT / "saved_models" / "vocab.json"  # Part 1's vocabulary (reused)

SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models_vit"       # Part 2 checkpoints
OUTPUTS_DIR = PROJECT_ROOT / "outputs_vit"                 # Part 2 results

# ---- reproducibility ----------------------------------------------------------
SEED = 42

# ---- text (must match Part 1 exactly) ---------------------------------------------
PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN = "<pad>", "<start>", "<end>", "<unk>"
PAD_IDX, START_IDX, END_IDX, UNK_IDX = 0, 1, 2, 3
MAX_CAPTION_LEN = 40                 # real words kept per caption
MAX_SEQ_LEN = MAX_CAPTION_LEN + 2    # + <start> and <end> = 42 (size of positional table)

# ---- Vision Transformer encoder ------------------------------------------------------
VIT_MODEL_NAME = "google/vit-base-patch16-224"
VIT_IMAGE_SIZE = 224
VIT_NUM_PATCHES = 196                # (224/16) * (224/16)
VIT_NUM_TOKENS = 197                 # 196 patches + 1 CLS token
VIT_DIM = 768

# ---- Transformer decoder (used from Phase 3) ---------------------------------------
D_MODEL = 512
N_HEADS = 8
NUM_LAYERS = 3
DIM_FEEDFORWARD = 2048
DROPOUT = 0.1

# ---- training defaults (used from Phase 5) --------------------------------------------
BATCH_SIZE = 16
NUM_WORKERS = 0                      # 0 is safest on Windows; use 2 on Colab
LEARNING_RATE = 1e-4
EPOCHS = 20