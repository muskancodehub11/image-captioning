"""
preprocessing.py - everything that cleans RAW data (captions and images).

Functions
---------
clean_caption         : text cleaning (lowercase, punctuation removal, spaces)
load_captions         : read captions.txt into a pandas table
filter_valid_images   : drop rows whose image is missing or corrupted
split_image_names     : 80/10/10 split by unique image file name
get_image_transform   : the image pipeline expected by pretrained InceptionV3
load_image            : open one image safely and convert it to RGB
"""
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src import config


# ----------------------------------------------------------------------------
# Caption cleaning
# ----------------------------------------------------------------------------
def clean_caption(text: str) -> str:
    """
    Clean ONE caption.

    "A Dog's running -- in the GRASS!!"  ->  "a dogs running in the grass"

    Steps: lowercase -> delete apostrophes -> replace every non-letter
    (punctuation, digits) by a space -> collapse repeated spaces.
    The word "a" is kept on purpose: it is a meaningful word in captions.
    """
    text = str(text).lower()
    text = text.replace("'", "")             # dog's -> dogs
    text = re.sub(r"[^a-z\s]", " ", text)    # punctuation / digits -> space
    text = re.sub(r"\s+", " ", text).strip() # normalise whitespace
    return text


# ----------------------------------------------------------------------------
# Reading captions.txt
# ----------------------------------------------------------------------------
def load_captions(captions_file: Path = config.CAPTIONS_FILE) -> pd.DataFrame:
    """
    Read the captions file and return a DataFrame with columns:
        image     (file name, e.g. 1000268201_693b08cb0e.jpg)
        caption   (original text)
        clean     (cleaned text)

    Two common Flickr8k formats are supported:
      1. Kaggle format   : CSV with header "image,caption"
      2. Original format : "image.jpg#0<TAB>caption text" (Flickr8k.token.txt)
    """
    captions_file = Path(captions_file)
    if not captions_file.exists():
        raise FileNotFoundError(
            f"Captions file not found: {captions_file}\n"
            "Download Flickr8k and put the captions file at data/captions.txt "
            "(see README.md, 'Dataset preparation')."
        )

    first_line = captions_file.read_text(encoding="utf-8").splitlines()[0]
    if "\t" in first_line and "#" in first_line:           # original format
        rows = []
        with open(captions_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or "\t" not in line:
                    continue
                key, cap = line.split("\t", 1)
                rows.append((key.split("#")[0], cap))
        df = pd.DataFrame(rows, columns=["image", "caption"])
    else:                                                    # Kaggle CSV format
        df = pd.read_csv(captions_file)
        df.columns = [c.strip().lower() for c in df.columns]
        if not {"image", "caption"}.issubset(df.columns):
            raise ValueError(
                f"Expected columns 'image' and 'caption' but found {list(df.columns)}."
            )
        df = df[["image", "caption"]]

    df = df.dropna().copy()
    df["image"] = df["image"].astype(str).str.strip()
    df["clean"] = df["caption"].apply(clean_caption)
    df = df[df["clean"].str.len() > 0].reset_index(drop=True)  # drop empty captions
    return df


# ----------------------------------------------------------------------------
# Image checks
# ----------------------------------------------------------------------------
def load_image(path: Path) -> Image.Image:
    """Open an image and convert it to 3-channel RGB (handles grayscale / PNG alpha)."""
    with Image.open(path) as img:
        return img.convert("RGB")


def filter_valid_images(df: pd.DataFrame, images_dir: Path = config.IMAGES_DIR
                        ) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """
    Keep only rows whose image file exists AND can be fully decoded.

    Returns the filtered DataFrame and a report {"missing": [...], "corrupted": [...]}.
    """
    images_dir = Path(images_dir)
    missing, corrupted, good = [], [], set()

    for name in sorted(df["image"].unique()):
        path = images_dir / name
        if not path.is_file():
            missing.append(name)
            continue
        try:
            load_image(path)          # full decode: raises if file is damaged
            good.add(name)
        except Exception:             # PIL raises several different error types
            corrupted.append(name)

    filtered = df[df["image"].isin(good)].reset_index(drop=True)
    return filtered, {"missing": missing, "corrupted": corrupted}


# ----------------------------------------------------------------------------
# Train / validation / test split
# ----------------------------------------------------------------------------
def split_image_names(image_names: List[str],
                      train_ratio: float = config.TRAIN_RATIO,
                      val_ratio: float = config.VAL_RATIO,
                      seed: int = config.SEED) -> Dict[str, List[str]]:
    """
    Split UNIQUE image names into train / val / test (default 80 / 10 / 10).

    We split images, not caption rows, so the 5 captions of one picture can never
    be spread over train and test (that would be data leakage).
    """
    names = sorted(set(image_names))              # sorted -> same order every run
    rng = np.random.RandomState(seed)
    rng.shuffle(names)

    n = len(names)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    return {
        "train": sorted(names[:n_train]),
        "val": sorted(names[n_train:n_train + n_val]),
        "test": sorted(names[n_train + n_val:]),
    }


# ----------------------------------------------------------------------------
# Image transform (the SAME one must be used in training AND in predict.py)
# ----------------------------------------------------------------------------
def get_image_transform() -> transforms.Compose:
    """
    PIL image -> normalised tensor of shape (3, 299, 299).

    1. Resize shorter side to 342 (bicubic)   } torchvision's official
    2. Center-crop 299 x 299                  } InceptionV3 recipe
    3. ToTensor: pixels 0-255 -> floats 0-1, layout (C, H, W)
    4. Normalize with ImageNet mean/std (what the CNN saw when it was pre-trained)
    """
    return transforms.Compose([
        transforms.Resize(config.RESIZE_SIZE, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])
