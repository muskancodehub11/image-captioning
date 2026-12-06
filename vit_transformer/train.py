"""
train.py (Part 2) - train the Transformer decoder on top of a frozen ViT.
Run from the project root:  python -m vit_transformer.train --epochs 20
"""
import argparse
import math
import time

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from vit_transformer import config
from vit_transformer.dataset import build_dataloaders, get_processor
from vit_transformer.model import build_model, save_checkpoint
from vit_transformer.utils import load_json, save_json, set_seed
from vit_transformer.vocabulary import Vocabulary


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--num_workers", type=int, default=config.NUM_WORKERS)
    p.add_argument("--save_dir", type=str, default=str(config.SAVED_MODELS_DIR))
    p.add_argument("--out_dir", type=str, default=str(config.OUTPUTS_DIR))
    p.add_argument("--resume", action="store_true", help="continue from last_checkpoint.pth")
    p.add_argument("--max_steps", type=int, default=0, help="debug: stop each epoch early")
    return p.parse_args()


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None,
              scaler=None, grad_clip=1.0, desc="", max_steps=0):
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    use_amp = device.type == "cuda"
    bar = tqdm(loader, desc=desc, leave=False)
    for step, (images, captions, _) in enumerate(bar):
        if max_steps and step >= max_steps:
            break
        images, captions = images.to(device, non_blocking=True), captions.to(device)
        cap_in, cap_tgt = captions[:, :-1], captions[:, 1:]          # shifted by one
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images, cap_in)
            loss = criterion(logits.float().reshape(-1, logits.size(-1)), cap_tgt.reshape(-1))
        if training:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.decoder.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.decoder.parameters(), grad_clip)
                optimizer.step()
            scheduler.step()
        total += loss.item()
        count += 1
        bar.set_postfix(loss=f"{loss.item():.3f}")
    return total / max(count, 1)


def make_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, history["train_loss"], marker="o", label="train loss")
    plt.plot(epochs, history["val_loss"], marker="o", label="validation loss")
    plt.xlabel("epoch"); plt.ylabel("cross-entropy loss"); plt.title("ViT + Transformer")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()


def main():
    args = parse_args()
    set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU (slow!)")

    save_dir, out_dir = __import__("pathlib").Path(args.save_dir), __import__("pathlib").Path(args.out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = Vocabulary.load()
    splits = load_json(config.SPLITS_PATH)
    df = pd.read_csv(config.CLEAN_CAPTIONS_PATH)
    loaders = build_dataloaders(df, splits, vocab, get_processor(),
                                batch_size=args.batch_size, num_workers=args.num_workers)

    model = build_model(len(vocab)).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"trainable: {trainable:,} | frozen (ViT): {frozen:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=config.PAD_IDX)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(loaders["train"])
    scheduler = make_scheduler(optimizer, args.warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history = {"train_loss": [], "val_loss": [], "lr": [], "epoch_seconds": []}
    best_val, bad_epochs, start_epoch = float("inf"), 0, 1
    last_path, best_path = save_dir / "last_checkpoint.pth", save_dir / "best_model.pth"

    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"--resume given but {last_path} does not exist")
        ckpt = torch.load(last_path, map_location=device)
        model.decoder.load_state_dict(ckpt["decoder_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        history, best_val, bad_epochs = ckpt["history"], ckpt["best_val"], ckpt["bad_epochs"]
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from epoch {ckpt['epoch']} (best val {best_val:.4f})")

    save_json({**vars(args), "vocab_size": len(vocab), "device": str(device),
               "train_pairs": len(loaders["train"].dataset), "val_pairs": len(loaders["val"].dataset),
               "trainable_params": trainable, "frozen_params": frozen,
               "decoder_hparams": model.decoder.hparams}, save_dir / "train_config.json")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, loaders["train"], criterion, device, optimizer, scheduler,
                       scaler, args.grad_clip, f"epoch {epoch} train", args.max_steps)
        va = run_epoch(model, loaders["val"], criterion, device, desc=f"epoch {epoch} val",
                       max_steps=args.max_steps)
        secs = time.time() - t0
        history["train_loss"].append(tr); history["val_loss"].append(va)
        history["lr"].append(optimizer.param_groups[0]["lr"]); history["epoch_seconds"].append(secs)

        improved = va < best_val
        if improved:
            best_val, bad_epochs = va, 0
            save_checkpoint(best_path, model.decoder, epoch, tr, va)
        else:
            bad_epochs += 1
        save_checkpoint(last_path, model.decoder, epoch, tr, va, extra={
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history, "best_val": best_val, "bad_epochs": bad_epochs})
        save_json(history, out_dir / "training_history.json")
        plot_history(history, out_dir / "loss_curves.png")
        print(f"Epoch {epoch:02d}/{args.epochs} | train {tr:.4f} | val {va:.4f} | "
              f"ppl {math.exp(va):.1f} | lr {history['lr'][-1]:.2e} | {secs:.0f}s"
              + ("  <- best, saved" if improved else ""))
        if bad_epochs >= args.patience:
            print(f"Early stopping: no validation improvement for {args.patience} epochs.")
            break

    print(f"Done. Best val loss {best_val:.4f}. Total training time "
          f"{sum(history['epoch_seconds'])/60:.1f} min.")


if __name__ == "__main__":
    main()