"""
train.py - trains the LSTM decoder (the CNN is frozen and its features are cached).

Run:  python -m src.train
      python -m src.train --epochs 20 --batch-size 64 --lr 0.0005

Each EPOCH = one full pass over all 32,365 training (feature, caption) pairs.
Training uses TEACHER FORCING and CrossEntropyLoss that ignores <pad>.
"""
import argparse
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from src import config
from src.dataset import build_feature_loaders, load_features
from src.model import CaptionDecoder, load_decoder, save_checkpoint
from src.preprocessing import load_image
from src.utils import ensure_dirs, get_device, load_json, save_json, set_seed
from src.vocabulary import Vocabulary

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Train the caption decoder.")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.TRAIN_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--hidden-dim", type=int, default=config.HIDDEN_DIM)
    p.add_argument("--dropout", type=float, default=config.DROPOUT)
    p.add_argument("--patience", type=int, default=config.EARLY_STOP_PATIENCE,
                   help="early stopping: epochs without validation improvement")
    p.add_argument("--finetune-embeddings", action="store_true",
                   help="also train the GloVe embeddings (default: frozen)")
    p.add_argument("--num-samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=config.SEED)
    return p.parse_args()


def run_epoch(decoder, loader, criterion, device, optimizer=None, desc=""):
    """One pass over `loader`. Trains if an optimizer is given, otherwise only measures loss."""
    training = optimizer is not None
    decoder.train(training)
    total_loss, total_tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for features, captions, _ in tqdm(loader, desc=desc, leave=False):
            features, captions = features.to(device), captions.to(device)
            # Teacher forcing: input = caption without last token, target = caption shifted by 1
            #   input : <start> a   dog  runs
            #   target:   a    dog  runs <end>
            inputs, targets = captions[:, :-1], captions[:, 1:]
            logits = decoder(features, inputs)                      # (B, T-1, V)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(decoder.parameters(), config.GRAD_CLIP)
                optimizer.step()
            n = int((targets != decoder.pad_idx).sum())             # real (non-pad) words
            total_loss += loss.item() * n
            total_tokens += n
    return total_loss / max(total_tokens, 1)


def plot_curve(values_dict, title, path):
    plt.figure(figsize=(7, 4))
    for label, vals in values_dict.items():
        plt.plot(range(1, len(vals) + 1), vals, marker="o", label=label)
    plt.xlabel("Epoch"); plt.ylabel("Loss (cross-entropy)"); plt.title(title)
    plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=130); plt.close()


def save_sample_predictions(decoder, vocab, df, splits, features, device, n, seed):
    """Greedy captions for n VALIDATION images (test images stay untouched until Phase 3)."""
    rng = np.random.RandomState(seed)
    names = list(rng.choice(splits["val"], size=min(n, len(splits["val"])), replace=False))
    feats = torch.stack([features[nm] for nm in names]).to(device)
    ids = decoder.generate_greedy(feats, vocab.start_idx, vocab.end_idx,
                                  blocked_ids=[vocab.pad_idx, vocab.start_idx, vocab.unk_idx])
    results = []
    cols = min(4, len(names)); rows = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for i, nm in enumerate(names):
        generated = vocab.decode(ids[i].tolist())
        refs = df[df["image"] == nm]["clean"].tolist()
        results.append({"image": nm, "generated": generated, "references": refs})
        axes[i].imshow(load_image(config.IMAGES_DIR / nm))
        axes[i].set_title(f"GENERATED: {generated}\nREF: {refs[0]}", fontsize=7, wrap=True)
    fig.tight_layout()
    config.SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.SAMPLES_DIR / "validation_samples.png", dpi=130)
    plt.close(fig)
    save_json(results, config.SAMPLES_DIR / "validation_samples.json")
    return results


def main():
    args = parse_args()
    set_seed(args.seed)
    ensure_dirs()
    device = get_device()
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # ---- data -------------------------------------------------------------------
    for f in (config.VOCAB_PATH, config.SPLITS_PATH, config.EMBEDDING_PATH,
              config.CLEAN_CAPTIONS_PATH, config.FEATURES_PATH):
        if not f.exists():
            raise SystemExit(f"Missing {f}\nRun Phase 1 verification and "
                             "`python -m src.extract_features` first.")
    vocab = Vocabulary.load(config.VOCAB_PATH)
    splits = load_json(config.SPLITS_PATH)
    df = pd.read_csv(config.CLEAN_CAPTIONS_PATH)
    features = load_features()
    loaders = build_feature_loaders(df, splits, vocab, features, args.batch_size)
    embedding_matrix = np.load(config.EMBEDDING_PATH)
    print(f"Vocabulary: {len(vocab)} words | train pairs: {len(loaders['train'].dataset)} | "
          f"val pairs: {len(loaders['val'].dataset)}")

    # ---- model ------------------------------------------------------------------
    decoder = CaptionDecoder(len(vocab), embedding_matrix, hidden_dim=args.hidden_dim,
                             dropout=args.dropout, pad_idx=vocab.pad_idx,
                             freeze_embeddings=not args.finetune_embeddings).to(device)
    trainable = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in decoder.parameters() if not p.requires_grad)
    print(f"Trainable parameters: {trainable:,} | frozen (GloVe): {frozen:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)   # <pad> positions ignored
    optimizer = torch.optim.Adam([p for p in decoder.parameters() if p.requires_grad], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)

    save_json({**vars(args), "vocab_size": len(vocab), "device": str(device),
               "train_pairs": len(loaders["train"].dataset), "val_pairs": len(loaders["val"].dataset),
               "decoder_hparams": decoder.hparams}, config.TRAIN_CONFIG_PATH)

    # ---- training loop ----------------------------------------------------------
    history = {"train_loss": [], "val_loss": [], "lr": []}
    best_val, bad_epochs, epochs_done = float("inf"), 0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(decoder, loaders["train"], criterion, device, optimizer, f"epoch {epoch} train")
        val_loss = run_epoch(decoder, loaders["val"], criterion, device, None, f"epoch {epoch} val")
        scheduler.step(val_loss)
        epochs_done = epoch
        lr_now = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(train_loss); history["val_loss"].append(val_loss); history["lr"].append(lr_now)

        improved = val_loss < best_val
        if improved:
            best_val, bad_epochs = val_loss, 0
            save_checkpoint(config.BEST_MODEL_PATH, decoder, epoch, train_loss, val_loss)
        else:
            bad_epochs += 1
        save_checkpoint(config.LAST_CHECKPOINT_PATH, decoder, epoch, train_loss, val_loss)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} | val loss {val_loss:.4f} "
              f"(perplexity {math.exp(val_loss):.1f}) | lr {lr_now:.2e} | {time.time()-t0:.0f}s"
              + ("  <- best, saved" if improved else ""))
        save_json(history, config.HISTORY_PATH)
        if bad_epochs >= args.patience:
            print(f"Early stopping: no validation improvement for {args.patience} epochs.")
            break

    # ---- plots + samples from the BEST checkpoint ---------------------------------
    plot_curve({"Training loss": history["train_loss"]}, "Training loss", config.OUTPUTS_DIR / "training_loss.png")
    plot_curve({"Validation loss": history["val_loss"]}, "Validation loss", config.OUTPUTS_DIR / "validation_loss.png")
    plot_curve({"Training": history["train_loss"], "Validation": history["val_loss"]},
               "Training vs validation loss", config.OUTPUTS_DIR / "loss_curves.png")

    best_decoder, ckpt = load_decoder(config.BEST_MODEL_PATH, device)
    samples = save_sample_predictions(best_decoder, vocab, df, splits, features, device,
                                      args.num_samples, args.seed)

    print("\n" + "=" * 70)
    print("PHASE 2 TRAINING SUMMARY")
    print("=" * 70)
    print(f"Epochs completed        : {epochs_done}")
    print(f"Final training loss     : {history['train_loss'][-1]:.4f}")
    print(f"Final validation loss   : {history['val_loss'][-1]:.4f}")
    print(f"Best validation loss    : {ckpt['val_loss']:.4f} (epoch {ckpt['epoch']})")
    print(f"Best checkpoint         : {config.BEST_MODEL_PATH}")
    print(f"Plots                   : {config.OUTPUTS_DIR}")
    print("\nSample generated captions (validation images):")
    for r in samples:
        print(f"  {r['image']}\n    generated: {r['generated']}\n    reference: {r['references'][0]}")


if __name__ == "__main__":
    main()
