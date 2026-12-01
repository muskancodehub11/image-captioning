"""
verify_phase1.py - runs the WHOLE of Phase 1 and checks that it works.

Run from the project root:
    python -m src.verify_phase1

Steps
  1. read + clean captions            5. build vocabulary (train captions only)
  2. drop missing/corrupted images    6. build GloVe embedding matrix
  3. split 80/10/10 by image          7. create DataLoaders, print batch shapes
  4. no-leakage check                 8. save report + sample image

At the end it prints "PHASE 1 VERIFIED" only if every check passed.
"""
import argparse
import sys

import matplotlib
matplotlib.use("Agg")  # draw plots without a screen (works on servers / Colab)
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.dataset import build_dataloaders, build_eval_loader
from src.preprocessing import filter_valid_images, load_captions, split_image_names
from src.utils import (ReportLogger, denormalize, ensure_dirs, save_json, set_seed)
from src.vocabulary import Vocabulary, build_embedding_matrix


def parse_args():
    p = argparse.ArgumentParser(description="Verify Phase 1 (data preparation).")
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    p.add_argument("--min-freq", type=int, default=config.MIN_WORD_FREQ)
    p.add_argument("--glove-path", type=str, default=str(config.GLOVE_FILE))
    return p.parse_args()


def main():
    args = parse_args()
    rep = ReportLogger()
    checks = {}                     # name -> True/False
    set_seed()
    ensure_dirs()

    rep.log("=" * 70)
    rep.log("PHASE 1 - DATASET PREPARATION AND PREPROCESSING")
    rep.log("=" * 70)

    # ---- 1. captions ---------------------------------------------------------
    df = load_captions(config.CAPTIONS_FILE)
    rep.log(f"\n[1] Captions read from: {config.CAPTIONS_FILE}")
    rep.log(f"    Caption rows (after removing empty ones): {len(df)}")

    rep.log("\n    Example cleaning (original -> cleaned):")
    for _, row in df.sample(3, random_state=config.SEED).iterrows():
        rep.log(f"      {row['caption']!r}\n        -> {row['clean']!r}")

    # ---- 2. image validation -------------------------------------------------
    rep.log("\n[2] Checking that every image exists and can be decoded (may take ~1 minute)...")
    df, bad = filter_valid_images(df, config.IMAGES_DIR)
    save_json(bad, config.BAD_IMAGES_PATH)
    rep.log(f"    Missing images   : {len(bad['missing'])}  {bad['missing'][:5]}")
    rep.log(f"    Corrupted images : {len(bad['corrupted'])}  {bad['corrupted'][:5]}")
    n_images = df["image"].nunique()
    checks["has_usable_images"] = n_images > 0
    if n_images == 0:
        rep.log("\n    ERROR: no usable images. Is data/images/ filled? See README.md.")
        rep.save(config.OUTPUTS_DIR / "phase1_report.txt")
        sys.exit(1)
    df.to_csv(config.CLEAN_CAPTIONS_PATH, index=False)
    rep.log(f"    Total usable images   : {n_images}")
    rep.log(f"    Total usable captions : {len(df)}")
    rep.log(f"    Captions per image    : {len(df) / n_images:.2f} (Flickr8k should be 5)")

    # ---- 3 + 4. split and leakage check -------------------------------------
    splits = split_image_names(df["image"].unique().tolist())
    save_json(splits, config.SPLITS_PATH)
    s_train, s_val, s_test = (set(splits[k]) for k in ("train", "val", "test"))
    checks["no_split_overlap"] = not (s_train & s_val or s_train & s_test or s_val & s_test)
    checks["split_covers_all_images"] = len(s_train | s_val | s_test) == n_images
    rep.log("\n[3] Split by unique image name (80/10/10):")
    for k in ("train", "val", "test"):
        n_cap = int(df["image"].isin(splits[k]).sum())
        rep.log(f"    {k:<5}: {len(splits[k]):>5} images, {n_cap:>6} captions")
    rep.log(f"    Any image shared between splits? {'NO (good)' if checks['no_split_overlap'] else 'YES - DATA LEAKAGE!'}")

    # ---- 5. vocabulary ------------------------------------------------------
    train_caps = df[df["image"].isin(s_train)]["clean"]
    vocab, counter = Vocabulary.build(train_caps, min_freq=args.min_freq)
    vocab.save(config.VOCAB_PATH, extra={"min_word_freq": args.min_freq,
                                         "max_caption_len": config.MAX_CAPTION_LEN})
    reloaded = Vocabulary.load(config.VOCAB_PATH)
    checks["vocab_save_load_roundtrip"] = reloaded.word2idx == vocab.word2idx
    checks["special_token_ids"] = (vocab.pad_idx, vocab.start_idx, vocab.end_idx, vocab.unk_idx) == (0, 1, 2, 3)
    rep.log(f"\n[4] Vocabulary (built from TRAIN captions only, min_freq={args.min_freq}):")
    rep.log(f"    Distinct words in train captions : {len(counter)}")
    rep.log(f"    Vocabulary size (with 4 specials): {len(vocab)}")
    rep.log(f"    Saved to: {config.VOCAB_PATH}")
    rep.log(f"    Most common words: {counter.most_common(8)}")

    sample = train_caps.iloc[0]
    ids = vocab.encode(sample)
    rep.log("\n    Example tokenisation:")
    rep.log(f"      cleaned : {sample!r}")
    rep.log(f"      tokens  : {[vocab.idx2word[i] for i in ids]}")
    rep.log(f"      ids     : {ids}")
    rep.log(f"      decoded : {vocab.decode(ids)!r}")
    checks["encode_starts_ends"] = ids[0] == vocab.start_idx and ids[-1] == vocab.end_idx

    # ---- 6. GloVe -----------------------------------------------------------
    rep.log("\n[5] GloVe embedding matrix:")
    try:
        matrix, stats = build_embedding_matrix(vocab, args.glove_path)
        np.save(config.EMBEDDING_PATH, matrix)
        checks["embedding_shape_matches_vocab"] = matrix.shape == (len(vocab), config.EMBEDDING_DIM)
        checks["pad_row_is_zero"] = bool(np.all(matrix[vocab.pad_idx] == 0))
        # row of a real word must equal what we expect from the aligned vocabulary
        rep.log(f"    Matrix shape        : {matrix.shape}  (vocab_size x {config.EMBEDDING_DIM})")
        rep.log(f"    Found in GloVe      : {stats['found_in_glove']} / {stats['words_in_vocab_excluding_special']}"
                f"  ({stats['coverage_percent']}%)")
        rep.log(f"    Missing from GloVe  : {stats['missing_from_glove']}  e.g. {stats['missing_examples']}")
        rep.log(f"    Saved to: {config.EMBEDDING_PATH}")
    except FileNotFoundError as err:
        checks["glove_available"] = False
        rep.log(f"    SKIPPED: {err}")

    # ---- 7. DataLoaders -----------------------------------------------------
    rep.log("\n[6] DataLoaders:")
    loaders = build_dataloaders(df, splits, vocab, config.IMAGES_DIR,
                                args.batch_size, args.num_workers)
    for k in ("train", "val", "test"):
        rep.log(f"    {k:<5}: {len(loaders[k].dataset):>6} (image, caption) pairs, {len(loaders[k])} batches")

    images, captions, lengths = next(iter(loaders["train"]))
    rep.log("\n    One training batch:")
    rep.log(f"      images   : {tuple(images.shape)}   dtype={images.dtype}")
    rep.log(f"      captions : {tuple(captions.shape)}   dtype={captions.dtype}  (batch, longest caption)")
    rep.log(f"      lengths  : {tuple(lengths.shape)}   values={lengths.tolist()[:8]}...")
    rep.log(f"      image value range: {images.min():.2f} to {images.max():.2f}  (normalised)")
    checks["image_shape"] = tuple(images.shape[1:]) == (3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    checks["caption_batch_is_2d"] = captions.dim() == 2 and captions.shape[0] == images.shape[0]
    checks["padding_correct"] = bool((captions[0, lengths[0]:] == vocab.pad_idx).all())

    eval_loader = build_eval_loader(df, splits["test"], config.IMAGES_DIR,
                                    args.batch_size, args.num_workers)
    e_images, e_names, e_refs = next(iter(eval_loader))
    rep.log("\n    One test (evaluation) batch:")
    rep.log(f"      images: {tuple(e_images.shape)}, first file: {e_names[0]}, "
            f"references per image: {len(e_refs[0])}")

    # ---- 8. save a sample picture ------------------------------------------
    fig, axes = plt.subplots(1, min(4, images.shape[0]), figsize=(14, 4))
    axes = np.atleast_1d(axes)
    for i, ax in enumerate(axes):
        ax.imshow(denormalize(images[i]).permute(1, 2, 0).numpy())
        ax.set_title(vocab.decode(captions[i].tolist()), fontsize=7, wrap=True)
        ax.axis("off")
    out_png = config.OUTPUTS_DIR / "phase1_sample_batch.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    rep.log(f"\n[7] Sample batch picture saved to: {out_png}")

    # ---- summary -----------------------------------------------------------
    rep.log("\n" + "=" * 70)
    rep.log("CHECKS")
    for name, ok in checks.items():
        rep.log(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    all_ok = all(checks.values())
    rep.log("=" * 70)
    rep.log("PHASE 1 VERIFIED - you can move to Phase 2." if all_ok
            else "PHASE 1 NOT VERIFIED - fix the FAIL/SKIPPED items above and re-run.")

    report_path = config.OUTPUTS_DIR / "phase1_report.txt"
    rep.save(report_path)
    save_json({"n_images": n_images, "n_captions": len(df), "vocab_size": len(vocab),
               "split_images": {k: len(v) for k, v in splits.items()},
               "checks": checks}, config.OUTPUTS_DIR / "phase1_report.json")
    print(f"\nReport saved to {report_path}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
