"""
dataset.py - PyTorch Dataset + DataLoader code.

Two datasets are provided:

CaptionDataset
    One item = ONE (image, caption) pair. Flickr8k has 5 captions per image, so
    an image appears 5 times (with a different caption each time).
    Used for TRAINING and for computing VALIDATION loss.

EvalImageDataset
    One item = ONE image + ALL its reference captions.
    Used for TEST evaluation (BLEU / METEOR / ROUGE compare one generated caption
    against all 5 human captions) in Phase 3.
"""
from functools import partial
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src import config
from src.preprocessing import get_image_transform, load_image
from src.vocabulary import Vocabulary


class CaptionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_names: List[str], images_dir: Path,
                 vocab: Vocabulary, transform=None,
                 max_len: int = config.MAX_CAPTION_LEN):
        keep = set(image_names)
        subset = df[df["image"].isin(keep)]
        self.samples: List[Tuple[str, str]] = list(zip(subset["image"], subset["clean"]))
        self.images_dir = Path(images_dir)
        self.vocab = vocab
        self.transform = transform or get_image_transform()
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        # If an image cannot be opened (should not happen after filtering),
        # skip to the next sample instead of crashing a long training run.
        for offset in range(len(self.samples)):
            image_name, caption = self.samples[(idx + offset) % len(self.samples)]
            try:
                image = load_image(self.images_dir / image_name)
                break
            except Exception as err:
                print(f"[warning] could not read {image_name}: {err}")
        else:
            raise RuntimeError("No readable images found in this dataset.")

        image = self.transform(image)                                   # (3, 299, 299)
        ids = torch.tensor(self.vocab.encode(caption, self.max_len),    # [<start> ... <end>]
                           dtype=torch.long)
        return image, ids


def collate_fn(batch, pad_idx: int = config.PAD_IDX):
    """
    Captions in one batch have different lengths, but a tensor must be rectangular.
    We pad the shorter captions with <pad> up to the longest one in the batch.

    Returns
        images   : (B, 3, 299, 299)
        captions : (B, T)  padded token ids   (T = longest caption in this batch)
        lengths  : (B,)    real length of every caption (including <start>/<end>)
    """
    images, captions = zip(*batch)
    images = torch.stack(images, dim=0)
    lengths = torch.tensor([len(c) for c in captions], dtype=torch.long)
    captions = pad_sequence(captions, batch_first=True, padding_value=pad_idx)
    return images, captions, lengths


class EvalImageDataset(Dataset):
    """One item per image, together with all of its cleaned reference captions."""

    def __init__(self, df: pd.DataFrame, image_names: List[str], images_dir: Path,
                 transform=None):
        keep = set(image_names)
        subset = df[df["image"].isin(keep)]
        self.references: Dict[str, List[str]] = subset.groupby("image")["clean"].apply(list).to_dict()
        self.image_names = sorted(self.references.keys())
        self.images_dir = Path(images_dir)
        self.transform = transform or get_image_transform()

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int):
        name = self.image_names[idx]
        image = self.transform(load_image(self.images_dir / name))
        return image, name, self.references[name]


def eval_collate_fn(batch):
    images, names, refs = zip(*batch)
    return torch.stack(images, dim=0), list(names), list(refs)


# ----------------------------------------------------------------------------
# Convenience builders
# ----------------------------------------------------------------------------
def build_dataloaders(df: pd.DataFrame, splits: Dict[str, List[str]], vocab: Vocabulary,
                      images_dir: Path = config.IMAGES_DIR,
                      batch_size: int = config.BATCH_SIZE,
                      num_workers: int = config.NUM_WORKERS) -> Dict[str, DataLoader]:
    """Return {'train': ..., 'val': ..., 'test': ...} DataLoaders of (image, caption) pairs."""
    transform = get_image_transform()
    collate = partial(collate_fn, pad_idx=vocab.pad_idx)
    pin = torch.cuda.is_available()          # faster CPU->GPU copies

    loaders = {}
    for split in ("train", "val", "test"):
        ds = CaptionDataset(df, splits[split], images_dir, vocab, transform)
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, collate_fn=collate, pin_memory=pin,
        )
    return loaders


def build_eval_loader(df: pd.DataFrame, image_names: List[str],
                      images_dir: Path = config.IMAGES_DIR,
                      batch_size: int = config.BATCH_SIZE,
                      num_workers: int = config.NUM_WORKERS) -> DataLoader:
    """Image-level loader (image + all references) used for BLEU/METEOR/ROUGE."""
    ds = EvalImageDataset(df, image_names, images_dir)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      collate_fn=eval_collate_fn, pin_memory=torch.cuda.is_available())


# ----------------------------------------------------------------------------
# Phase 2: training on cached CNN features
# ----------------------------------------------------------------------------
class FeatureCaptionDataset(Dataset):
    """
    Same idea as CaptionDataset, but instead of loading a picture we return its
    ALREADY COMPUTED 2048-number InceptionV3 feature vector (see extract_features.py).
    Valid because the CNN is frozen: the same image always gives the same vector.
    """

    def __init__(self, df: pd.DataFrame, image_names: List[str],
                 features: Dict[str, torch.Tensor], vocab: Vocabulary,
                 max_len: int = config.MAX_CAPTION_LEN):
        subset = df[df["image"].isin(set(image_names))]
        missing = set(subset["image"]) - set(features)
        if missing:
            raise KeyError(f"{len(missing)} images have no cached features, e.g. "
                           f"{sorted(missing)[:3]}. Run: python -m src.extract_features")
        self.samples = list(zip(subset["image"], subset["clean"]))
        self.features = features
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        name, caption = self.samples[idx]
        ids = torch.tensor(self.vocab.encode(caption, self.max_len), dtype=torch.long)
        return self.features[name], ids


def load_features(path: Path = config.FEATURES_PATH) -> Dict[str, torch.Tensor]:
    """Load the cached features file as {image_name: tensor of shape (2048,)}."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.extract_features")
    blob = torch.load(path, map_location="cpu")
    return {name: blob["features"][i] for i, name in enumerate(blob["image_names"])}


def build_feature_loaders(df: pd.DataFrame, splits: Dict[str, List[str]], vocab: Vocabulary,
                          features: Dict[str, torch.Tensor],
                          batch_size: int = config.TRAIN_BATCH_SIZE,
                          num_workers: int = 0) -> Dict[str, DataLoader]:
    """{'train','val','test'} loaders of (feature_vector, caption_ids). Fast: no image reading."""
    collate = partial(collate_fn, pad_idx=vocab.pad_idx)   # torch.stack works for vectors too
    loaders = {}
    for split in ("train", "val", "test"):
        ds = FeatureCaptionDataset(df, splits[split], features, vocab)
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                                    num_workers=num_workers, collate_fn=collate)
    return loaders
