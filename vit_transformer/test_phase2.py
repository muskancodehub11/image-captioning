"""Phase 2 check: encoder output shape, frozen weights, determinism."""
import json

import pandas as pd
import torch

from vit_transformer import config
from vit_transformer.dataset import build_dataloaders, get_processor, load_pixels
from vit_transformer.utils import load_json, set_seed
from vit_transformer.vocabulary import Vocabulary

set_seed(config.SEED)
from vit_transformer.vit_encoder import ViTEncoder

encoder = ViTEncoder()
processor = get_processor()

# 1) parameters: all frozen
total = sum(p.numel() for p in encoder.parameters())
trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
print(f"[1] parameters: {total:,} | trainable: {trainable:,}")
assert trainable == 0

# 2) one real image
splits = load_json(config.SPLITS_PATH)
img_path = config.IMAGES_DIR / splits["train"][0]
pixels = load_pixels(img_path, processor).unsqueeze(0)          # (1, 3, 224, 224)
out = encoder(pixels)
print("[2] one image :", tuple(pixels.shape), "->", tuple(out.shape))
assert tuple(out.shape) == (1, 197, 768)

# 3) a real batch from the Phase 1 DataLoader
df = pd.read_csv(config.CLEAN_CAPTIONS_PATH)
vocab = Vocabulary.load()
images, captions, lengths = next(iter(build_dataloaders(df, splits, vocab, processor)["train"]))
out = encoder(images)
print("[3] batch     :", tuple(images.shape), "->", tuple(out.shape))
assert tuple(out.shape) == (16, 197, 768)
print("    CLS token  :", tuple(out[:, 0].shape), "| patch tokens:", tuple(out[:, 1:].shape))
print("    has NaN    :", bool(torch.isnan(out).any()))

# 4) train() must not switch a frozen encoder out of eval mode; output is deterministic
encoder.train()
print("[4] after .train(): vit.training =", encoder.vit.training)
assert encoder.vit.training is False
again = encoder(images)
print("    same output twice:", bool(torch.allclose(out, again)))
assert torch.allclose(out, again)

# 5) no gradient flows into the encoder
print("[5] output requires_grad:", out.requires_grad)
assert out.requires_grad is False

print("PHASE 2 CHECK PASSED")