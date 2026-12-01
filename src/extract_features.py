"""
extract_features.py - runs every image through the frozen InceptionV3 ONCE and saves
the resulting 2048-number vectors to data/processed/inception_features.pt.

Why? The CNN is frozen, so an image always produces the same vector. Computing it once
(instead of 5 captions x 20 epochs = 100 times per image) makes training ~100x faster.

Run:  python -m src.extract_features
      (GPU: ~2 minutes.  CPU: roughly 15-40 minutes - run it on Colab/Kaggle if slow,
       then download inception_features.pt into data/processed/)
"""
import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src import config
from src.model import InceptionEncoder
from src.preprocessing import get_image_transform, load_image
from src.utils import ensure_dirs, get_device, set_seed


class ImageFileDataset(Dataset):
    def __init__(self, names, images_dir, transform):
        self.names, self.images_dir, self.transform = names, images_dir, transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        return self.transform(load_image(self.images_dir / self.names[idx]))


def main():
    p = argparse.ArgumentParser(description="Cache InceptionV3 features for all images.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--random-weights", action="store_true",
                   help="TESTING ONLY: skip pretrained weights. Never use for real training.")
    args = p.parse_args()

    set_seed()
    ensure_dirs()
    device = get_device()
    print(f"Device: {device}")

    if not config.CLEAN_CAPTIONS_PATH.exists():
        raise SystemExit("Phase 1 output missing. Run: python -m src.verify_phase1")
    names = sorted(pd.read_csv(config.CLEAN_CAPTIONS_PATH)["image"].unique())
    print(f"Images to process: {len(names)}")

    print("Loading InceptionV3 (first time it downloads ~100 MB of ImageNet weights)...")
    encoder = InceptionEncoder(pretrained=not args.random_weights).to(device).eval()

    loader = DataLoader(ImageFileDataset(names, config.IMAGES_DIR, get_image_transform()),
                        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    chunks = []
    for images in tqdm(loader, desc="Extracting"):
        chunks.append(encoder(images.to(device)).cpu())   # (B, 2048)
    features = torch.cat(chunks, dim=0)

    assert features.shape == (len(names), config.FEATURE_DIM), features.shape
    assert torch.isfinite(features).all(), "NaN/inf in features"
    torch.save({"image_names": names, "features": features}, config.FEATURES_PATH)
    print(f"\nFeature matrix shape: {tuple(features.shape)}  (images x {config.FEATURE_DIM})")
    print(f"Value range: {features.min():.3f} to {features.max():.3f}, mean {features.mean():.3f}")
    print(f"Saved to: {config.FEATURES_PATH}")


if __name__ == "__main__":
    main()
