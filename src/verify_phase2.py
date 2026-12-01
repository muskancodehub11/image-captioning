"""
verify_phase2.py - quick checks of the model BEFORE the long training run.

Run:  python -m src.verify_phase2

Checks: embedding alignment, output shapes, initial loss, frozen CNN, 2048-d features from
a real image, and an "overfit test" (the model must be able to memorise 4 captions and
reproduce them with greedy decoding - this proves training and inference match).
"""
import argparse
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src import config
from src.dataset import collate_fn
from src.model import CaptionDecoder, InceptionEncoder
from src.preprocessing import get_image_transform, load_image
from src.utils import get_device, load_json, set_seed
from src.vocabulary import Vocabulary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--random-weights", action="store_true", help="TESTING ONLY")
    args = p.parse_args()
    set_seed()
    device = get_device()
    checks = {}
    print("=" * 70 + "\nPHASE 2 - MODEL VERIFICATION\n" + "=" * 70)
    print(f"Device: {device}")

    vocab = Vocabulary.load(config.VOCAB_PATH)
    matrix = np.load(config.EMBEDDING_PATH)
    df = pd.read_csv(config.CLEAN_CAPTIONS_PATH)
    splits = load_json(config.SPLITS_PATH)
    V = len(vocab)

    # 1. decoder + parameter counts + embedding alignment
    dec = CaptionDecoder(V, matrix, pad_idx=vocab.pad_idx).to(device)
    trainable = sum(p.numel() for p in dec.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in dec.parameters() if not p.requires_grad)
    print(f"\n[1] Decoder built. Trainable params: {trainable:,} | frozen GloVe params: {frozen:,}")
    w = vocab.word2idx["dog"]
    checks["glove_rows_aligned_with_vocab"] = bool(torch.allclose(dec.embedding.weight[w].cpu(),
                                                                  torch.tensor(matrix[w])))
    checks["glove_embeddings_frozen"] = not dec.embedding.weight.requires_grad

    # 2. shapes + initial loss (a random model should score about ln(vocab_size))
    train_caps = df[df["image"].isin(splits["train"])]["clean"]
    batch = [(torch.randn(config.FEATURE_DIM), torch.tensor(vocab.encode(c))) for c in train_caps.iloc[:8]]
    feats, caps, _ = collate_fn(batch, vocab.pad_idx)
    feats, caps = feats.to(device), caps.to(device)
    dec.eval()
    logits = dec(feats, caps[:, :-1])
    loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)(logits.reshape(-1, V), caps[:, 1:].reshape(-1))
    print(f"\n[2] features {tuple(feats.shape)}, captions {tuple(caps.shape)} -> logits {tuple(logits.shape)}")
    print(f"    Initial loss {loss.item():.3f} (random guessing would be ln({V}) = {np.log(V):.3f})")
    checks["logits_shape"] = tuple(logits.shape) == (caps.size(0), caps.size(1) - 1, V)
    checks["initial_loss_reasonable"] = 0.7 * np.log(V) < loss.item() < 1.4 * np.log(V)

    # 3. real image through the CNN
    print("\n[3] InceptionV3 encoder on one real image...")
    try:
        enc = InceptionEncoder(pretrained=not args.random_weights).to(device)
        enc.train()  # must stay in eval mode anyway
        name = sorted(splits["train"])[0]
        img = get_image_transform()(load_image(config.IMAGES_DIR / name)).unsqueeze(0).to(device)
        out = enc(img)
        print(f"    image tensor {tuple(img.shape)} -> feature vector {tuple(out.shape)}")
        checks["encoder_output_2048"] = tuple(out.shape) == (1, 2048)
        checks["encoder_frozen"] = all(not p.requires_grad for p in enc.parameters())
        checks["encoder_stays_in_eval_mode"] = not enc.net.training
    except Exception as err:
        print(f"    FAILED to load pretrained InceptionV3: {err}")
        print("    See README troubleshooting: the weights come from download.pytorch.org.")
        checks["encoder_loads"] = False

    # 4. overfit test: training and inference must agree
    print("\n[4] Overfit test: can the model memorise 4 captions and reproduce them?")
    ok_caps = [c for c in train_caps.unique() if all(wd in vocab.word2idx for wd in c.split())][:4]
    torch.manual_seed(0)
    tiny = CaptionDecoder(V, matrix, dropout=0.0, pad_idx=vocab.pad_idx).to(device)
    f4 = torch.randn(4, config.FEATURE_DIM, device=device)
    _, c4, _ = collate_fn([(f4[i].cpu(), torch.tensor(vocab.encode(c))) for i, c in enumerate(ok_caps)], vocab.pad_idx)
    c4 = c4.to(device)
    opt = torch.optim.Adam([p for p in tiny.parameters() if p.requires_grad], lr=3e-3)
    crit = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    tiny.train()
    for step in range(250):
        out = tiny(f4, c4[:, :-1])
        l = crit(out.reshape(-1, V), c4[:, 1:].reshape(-1))
        opt.zero_grad(); l.backward(); opt.step()
        if step in (0, 249):
            print(f"    step {step + 1:3d}: loss {l.item():.4f}")
    gen = tiny.generate_greedy(f4, vocab.start_idx, vocab.end_idx,
                               blocked_ids=[vocab.pad_idx, vocab.start_idx, vocab.unk_idx])
    exact = 0
    for i, c in enumerate(ok_caps):
        g = vocab.decode(gen[i].tolist())
        exact += g == c
        print(f"    target   : {c}\n    generated: {g}")
    checks["overfit_loss_low"] = l.item() < 0.1
    checks["greedy_reproduces_training_captions"] = exact == len(ok_caps)

    print("\n" + "=" * 70 + "\nCHECKS")
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    ok = all(checks.values())
    print("=" * 70)
    print("PHASE 2 MODEL VERIFIED - ready to train." if ok else "NOT VERIFIED - fix the FAIL items.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
