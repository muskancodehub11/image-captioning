"""Phase 1 check: vocabulary matches Part 1, splits are clean, one batch has the right shapes."""
import sys

import pandas as pd

from vit_transformer import config
from vit_transformer.dataset import build_dataloaders, build_eval_loader, get_processor
from vit_transformer.utils import load_json, set_seed
from vit_transformer.vocabulary import Vocabulary

FULL = "--full" in sys.argv     # also try to open every image file (a minute or two)
set_seed(config.SEED)

# 1) Part 2 settings must equal Part 1 settings (read-only comparison)
from src import config as c1
from src.vocabulary import Vocabulary as Vocab1
assert (c1.PAD_IDX, c1.START_IDX, c1.END_IDX, c1.UNK_IDX) == (0, 1, 2, 3)
assert c1.MAX_CAPTION_LEN == config.MAX_CAPTION_LEN
vocab = Vocabulary.load()
assert vocab.word2idx == Vocab1.load().word2idx, "vocabulary differs from Part 1!"
print(f"[1] vocabulary identical to Part 1: {len(vocab)} words, max caption length {config.MAX_CAPTION_LEN}")

# 2) splits: sizes, no leakage, every image exists on disk
splits = load_json(config.SPLITS_PATH)
sets = {k: set(v) for k, v in splits.items()}
assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
missing = [n for v in splits.values() for n in v if not (config.IMAGES_DIR / n).exists()]
assert not missing, f"{len(missing)} images missing, e.g. {missing[:3]}"
print("[2] splits:", {k: len(v) for k, v in splits.items()}, "| overlap: 0 | all files exist")

# 3) captions: 5 per image, only split images used
df = pd.read_csv(config.CLEAN_CAPTIONS_PATH)
assert set(df["image"]) == set().union(*sets.values())
print("[3] caption pairs per split:",
      {k: int(df["image"].isin(v).sum()) for k, v in sets.items()})

# 4) encode / decode round trip
caption = df["clean"].iloc[0]
ids = vocab.encode(caption)
print("[4] caption :", caption)
print("    ids     :", ids)
print("    decoded :", vocab.decode(ids))

# 5) one training batch
processor = get_processor()
print("[5] processor mean/std:", processor.image_mean, processor.image_std)
loaders = build_dataloaders(df, splits, vocab, processor)
images, captions, lengths = next(iter(loaders["train"]))
print("    images  :", tuple(images.shape), images.dtype,
      f"| min {images.min():.2f} max {images.max():.2f}")
print("    captions:", tuple(captions.shape), captions.dtype)
print("    lengths :", lengths.tolist())
assert images.shape[1:] == (3, 224, 224)
assert captions.shape[0] == images.shape[0] == lengths.shape[0]
assert (captions[:, 0] == config.START_IDX).all()
print("    first caption decoded:", vocab.decode(captions[0]))

# 6) one evaluation batch (image + all references)
eval_images, names, refs = next(iter(build_eval_loader(df, splits["test"], processor)))
print("[6] eval batch:", tuple(eval_images.shape), "| first image:", names[0],
      "| references:", len(refs[0]))
assert len(refs[0]) == 5

# 7) optional: try to open every image
if FULL:
    from PIL import Image
    bad = []
    for n in sorted(set().union(*sets.values())):
        try:
            Image.open(config.IMAGES_DIR / n).convert("RGB")
        except Exception as e:
            bad.append((n, str(e)))
    print("[7] unreadable images:", bad if bad else "none")
    assert not bad

print("PHASE 1 CHECK PASSED")