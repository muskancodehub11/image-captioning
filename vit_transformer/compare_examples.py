"""
compare_examples.py (Part 2) - CNN-LSTM vs ViT-Transformer captions on the same test images.

Needs outputs_vit/test_predictions.json (written by vit_transformer.evaluate).
    python -m vit_transformer.compare_examples
    python -m vit_transformer.compare_examples --n 12 --seed 7

Writes outputs_vit/comparison_examples.png and comparison_examples.json.
Part 1 files are only READ.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src import config as cfg1
from src.predict import load_captioning_model
from src.preprocessing import get_image_transform, load_image
from vit_transformer import config
from vit_transformer.utils import load_json, save_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=8, help="number of random test images")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    pred_path = config.OUTPUTS_DIR / "test_predictions.json"
    if not pred_path.exists():
        raise SystemExit("Run `python -m vit_transformer.evaluate` first.")
    vit_preds = {r["image"]: r for r in load_json(pred_path)}

    rng = np.random.RandomState(args.seed)
    names = list(rng.choice(sorted(vit_preds), size=min(args.n, len(vit_preds)), replace=False))

    encoder, decoder, vocab, device = load_captioning_model()   # Part 1 model
    transform = get_image_transform()

    rows = []
    for name in names:
        img = load_image(cfg1.IMAGES_DIR / name)
        with torch.no_grad():
            feats = encoder(transform(img).unsqueeze(0).to(device))
            ids = decoder.generate_greedy(
                feats, vocab.start_idx, vocab.end_idx,
                blocked_ids=[vocab.pad_idx, vocab.start_idx, vocab.unk_idx],
                max_len=cfg1.MAX_CAPTION_LEN + 1)
        rows.append({"image": name,
                     "cnn_lstm": vocab.decode(ids[0].cpu().tolist()),
                     "vit_transformer": vit_preds[name]["generated"],
                     "reference": vit_preds[name]["references"][0]})

    cols = min(4, len(rows))
    nrows = int(np.ceil(len(rows) / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(4.6 * cols, 5.2 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, r in zip(axes, rows):
        ax.imshow(load_image(cfg1.IMAGES_DIR / r["image"]))
        ax.set_title(f"CNN-LSTM: {r['cnn_lstm']}\nViT-Transformer: {r['vit_transformer']}\n"
                     f"REF: {r['reference']}", fontsize=7, wrap=True)
    fig.tight_layout()
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.OUTPUTS_DIR / "comparison_examples.png", dpi=130)
    plt.close(fig)
    save_json(rows, config.OUTPUTS_DIR / "comparison_examples.json")

    for r in rows:
        print(f"\n{r['image']}\n  CNN-LSTM       : {r['cnn_lstm']}\n"
              f"  ViT-Transformer: {r['vit_transformer']}\n  reference      : {r['reference']}")
    print("\nSaved to:", config.OUTPUTS_DIR)


if __name__ == "__main__":
    main()
