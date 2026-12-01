"""
config.py - ONE place for every path, constant and hyper-parameter.

Why? If your teacher asks "what image size do you use?" or "what is the minimum
word frequency?", the answer is always in this file. No magic numbers hidden
inside other files.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths (all relative to the project root, so the code runs on any computer)
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images" / "Images"
CAPTIONS_FILE = DATA_DIR / "captions.txt"
PROCESSED_DIR = DATA_DIR / "processed"
GLOVE_DIR = DATA_DIR / "glove"
GLOVE_FILE = GLOVE_DIR / "glove.6B.300d.txt"

SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Files produced by Phase 1
VOCAB_PATH = SAVED_MODELS_DIR / "vocab.json"
SPLITS_PATH = PROCESSED_DIR / "splits.json"
CLEAN_CAPTIONS_PATH = PROCESSED_DIR / "clean_captions.csv"
EMBEDDING_PATH = PROCESSED_DIR / "glove_embedding_matrix.npy"
BAD_IMAGES_PATH = PROCESSED_DIR / "bad_images.json"

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
SEED = 42

# ----------------------------------------------------------------------------
# Image preprocessing (InceptionV3 as shipped with torchvision)
# torchvision's official InceptionV3 ImageNet weights expect:
#   resize to 342 (bicubic) -> center-crop 299x299 -> ImageNet mean/std normalisation
# ----------------------------------------------------------------------------
RESIZE_SIZE = 342
IMAGE_SIZE = 299
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ----------------------------------------------------------------------------
# Dataset split (by unique image, NOT by caption row -> no data leakage)
# ----------------------------------------------------------------------------
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# ----------------------------------------------------------------------------
# Text / vocabulary
# ----------------------------------------------------------------------------
PAD_TOKEN = "<pad>"
START_TOKEN = "<start>"
END_TOKEN = "<end>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN]  # fixed order -> ids 0,1,2,3
PAD_IDX, START_IDX, END_IDX, UNK_IDX = 0, 1, 2, 3

MIN_WORD_FREQ = 5       # words seen fewer times than this in TRAIN captions become <unk>
MAX_CAPTION_LEN = 40    # maximum number of real words kept per caption (before <start>/<end>)

# ----------------------------------------------------------------------------
# GloVe
# ----------------------------------------------------------------------------
EMBEDDING_DIM = 300
# Mirrors are tried in order (Stanford's own server is sometimes slow or unreachable)
GLOVE_URLS = [
    "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip",
    "https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip",
    "https://nlp.stanford.edu/data/glove.6B.zip",
]

# ----------------------------------------------------------------------------
# DataLoader defaults (can be overridden from the command line)
# ----------------------------------------------------------------------------
BATCH_SIZE = 32
NUM_WORKERS = 2

# ----------------------------------------------------------------------------
# Phase 2: model and training
# ----------------------------------------------------------------------------
FEATURE_DIM = 2048        # size of InceptionV3's pooled output
HIDDEN_DIM = 512          # LSTM hidden size
DROPOUT = 0.5

FEATURES_PATH = PROCESSED_DIR / "inception_features.pt"   # cached CNN features
BEST_MODEL_PATH = SAVED_MODELS_DIR / "best_model.pth"
LAST_CHECKPOINT_PATH = SAVED_MODELS_DIR / "last_checkpoint.pth"
TRAIN_CONFIG_PATH = SAVED_MODELS_DIR / "train_config.json"
HISTORY_PATH = OUTPUTS_DIR / "training_history.json"
SAMPLES_DIR = OUTPUTS_DIR / "sample_predictions"

EPOCHS = 20
TRAIN_BATCH_SIZE = 64
LEARNING_RATE = 5e-4
GRAD_CLIP = 5.0           # limits the size of gradients (keeps LSTM training stable)
EARLY_STOP_PATIENCE = 4   # stop if validation loss does not improve for this many epochs
