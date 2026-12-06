"""
dataset.py (Part 2) - PyTorch Datasets and DataLoaders for ViT.

ViTCaptionDataset : one item = one (image, caption) PAIR  -> training / validation loss
ViTEvalDataset    : one item = one image + all 5 references -> BLEU / METEOR / ROUGE
Images go through the ViT's OWN image processor (resize 224x224 + normalise),
so training, evaluation and prediction all use identical preprocessing.
"""
from functools import partial
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor

from vit_transformer import config
from vit_transformer.vocabulary import Vocabulary


def get_processor():
    """The official preprocessing for google/vit-base-patch16-224."""
    return AutoImageProcessor.from_pretrained(config.VIT_MODEL_NAME)


def load_pixels(path: Path, processor) -> torch.Tensor:
    """Open one image file -> normalised tensor of shape (3, 224, 224)."""
    image = Image.open(path).convert("RGB")
    return processor(images=image, return_tensors="pt")["pixel_values"][0]


class ViTCaptionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_names: List[str], vocab: Vocabulary,
                 processor, images_dir: Path = config.IMAGES_DIR,
                 max_len: int = config.MAX_CAPTION_LEN):
        subset = df[df["image"].isin(set(image_names))]
        self.samples = list(zip(subset["image"], subset["clean"]))
        self.vocab, self.processor = vocab, processor
        self.images_dir, self.max_len = Path(images_dir), max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        name, caption = self.samples[idx]
        pixels = load_pixels(self.images_dir / name, self.processor)     # (3, 224, 224)
        ids = torch.tensor(self.vocab.encode(caption, self.max_len), dtype=torch.long)
        return pixels, ids


def collate_fn(batch, pad_idx: int = config.PAD_IDX):
    """
    Pad captions of different lengths with <pad> so they form one rectangle.
    Returns: images (B,3,224,224), captions (B,T), lengths (B,)
    """
    images, captions = zip(*batch)
    lengths = torch.tensor([len(c) for c in captions], dtype=torch.long)
    captions = pad_sequence(captions, batch_first=True, padding_value=pad_idx)
    return torch.stack(images), captions, lengths


class ViTEvalDataset(Dataset):
    """One item per image, with ALL of its cleaned reference captions."""

    def __init__(self, df: pd.DataFrame, image_names: List[str], processor,
                 images_dir: Path = config.IMAGES_DIR):
        subset = df[df["image"].isin(set(image_names))]
        self.references: Dict[str, List[str]] = subset.groupby("image")["clean"].apply(list).to_dict()
        self.image_names = sorted(self.references)
        self.processor, self.images_dir = processor, Path(images_dir)

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int):
        name = self.image_names[idx]
        return load_pixels(self.images_dir / name, self.processor), name, self.references[name]


def eval_collate_fn(batch):
    images, names, refs = zip(*batch)
    return torch.stack(images), list(names), list(refs)


def build_dataloaders(df, splits, vocab, processor,
                      batch_size: int = config.BATCH_SIZE,
                      num_workers: int = config.NUM_WORKERS) -> Dict[str, DataLoader]:
    """{'train','val','test'} loaders of (image, caption) pairs. Only train is shuffled."""
    collate = partial(collate_fn, pad_idx=config.PAD_IDX)
    loaders = {}
    for split in ("train", "val", "test"):
        ds = ViTCaptionDataset(df, splits[split], vocab, processor)
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                                    num_workers=num_workers, collate_fn=collate,
                                    pin_memory=torch.cuda.is_available())
    return loaders


def build_eval_loader(df, image_names, processor, batch_size: int = config.BATCH_SIZE,
                      num_workers: int = config.NUM_WORKERS) -> DataLoader:
    ds = ViTEvalDataset(df, image_names, processor)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      collate_fn=eval_collate_fn)