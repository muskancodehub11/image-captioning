"""
evaluate.py (Part 2) - test-set evaluation of the ViT + Transformer captioner.

Same metrics, same smoothing and same test images as Part 1 (src/evaluate.py):
BLEU-1..4 (corpus level), METEOR (mean), ROUGE-L (best of the 5 references, mean).

Run from the project folder:
    python -m vit_transformer.evaluate
    python -m vit_transformer.evaluate --checkpoint saved_models_vit/last_checkpoint.pth
"""
import argparse

import nltk
import pandas as pd
import torch
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from tqdm import tqdm

from vit_transformer import config
from vit_transformer.dataset import build_eval_loader, get_processor
from vit_transformer.model import ViTCaptioningModel
from vit_transformer.transformer_decoder import TransformerCaptionDecoder
from vit_transformer.utils import load_json, save_json
from vit_transformer.vit_encoder import ViTEncoder
from vit_transformer.vocabulary import Vocabulary


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate the ViT + Transformer captioner.")
    p.add_argument("--checkpoint", default=str(config.SAVED_MODELS_DIR / "best_model.pth"))
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    for path in (args.checkpoint, config.VOCAB_PATH, config.SPLITS_PATH, config.CLEAN_CAPTIONS_PATH):
        if not __import__("pathlib").Path(path).exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    vocab = Vocabulary.load()
    splits = load_json(config.SPLITS_PATH)
    df = pd.read_csv(config.CLEAN_CAPTIONS_PATH)

    # ---- model: frozen ViT (downloaded) + trained decoder (from checkpoint) ----------
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    decoder = TransformerCaptionDecoder(**ckpt["hparams"])
    decoder.load_state_dict(ckpt["decoder_state_dict"])
    model = ViTCaptioningModel(ViTEncoder(), decoder).to(device).eval()
    print(f"Checkpoint epoch {ckpt['epoch']} | val loss {ckpt['val_loss']:.4f}")

    loader = build_eval_loader(df, splits[args.split], get_processor(),
                               batch_size=args.batch_size, num_workers=args.num_workers)
    print(f"{args.split} images:", len(loader.dataset))

    blocked = [config.PAD_IDX, config.START_IDX, config.UNK_IDX]
    all_refs, all_preds, samples = [], [], []

    with torch.no_grad():
        for images, names, references in tqdm(loader, desc="generating"):
            ids = model.generate_greedy(images.to(device), blocked_ids=blocked)
            for i, name in enumerate(names):
                caption = vocab.decode(ids[i].cpu().tolist())
                all_refs.append([r.split() for r in references[i]])
                all_preds.append(caption.split())
                samples.append({"image": name, "generated": caption, "references": references[i]})

    # ---- metrics (identical formulas to Part 1) ---------------------------------------
    smooth = SmoothingFunction().method1
    bleu = {f"BLEU-{n}": corpus_bleu(all_refs, all_preds, weights=tuple([1 / n] * n + [0] * (4 - n)),
                                     smoothing_function=smooth) for n in (1, 2, 3, 4)}

    meteor = sum(meteor_score(r, p) if p else 0.0 for r, p in zip(all_refs, all_preds)) / len(all_preds)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge = 0.0
    for refs, pred in zip(all_refs, all_preds):
        hyp = " ".join(pred)
        rouge += max(scorer.score(" ".join(r), hyp)["rougeL"].fmeasure for r in refs)
    rouge /= len(all_preds)

    results = {"split": args.split, "images": len(all_preds), "checkpoint_epoch": ckpt["epoch"],
               **{k: round(v, 4) for k, v in bleu.items()},
               "METEOR": round(meteor, 4), "ROUGE-L": round(rouge, 4)}

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(results, config.OUTPUTS_DIR / "evaluation_results.json")
    save_json(samples, config.OUTPUTS_DIR / f"{args.split}_predictions.json")

    print("\n========== ViT + TRANSFORMER RESULTS ==========")
    for k, v in results.items():
        print(f"{k}: {v}")

    # ---- side-by-side with Part 1 if its results exist ----------------------------------
    part1_path = config.PROJECT_ROOT / "outputs" / "evaluation_results.json"
    if part1_path.exists():
        part1 = load_json(part1_path)
        print("\nMetric     CNN-LSTM   ViT-Transformer")
        for m in ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L"):
            print(f"{m:<10} {part1[m]:<10} {results[m]}")
    print("\nSaved to:", config.OUTPUTS_DIR)


if __name__ == "__main__":
    main()