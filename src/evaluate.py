"""
evaluate.py
Evaluate the trained image captioning model using BLEU, METEOR and ROUGE-L.
"""

import json

import nltk
import torch
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from tqdm import tqdm

from src import config
from src.dataset import build_eval_loader
from src.model import InceptionEncoder, load_decoder
from src.preprocessing import load_captions
from src.utils import get_device, load_json, ensure_dirs
from src.vocabulary import Vocabulary


def evaluate():
    """Evaluate the trained model on the test dataset."""

    ensure_dirs()
    device = get_device()

    print("Device:", device)
    print("Loading vocabulary and test data...")

    # Download the WordNet data required by NLTK METEOR.
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    # Check required files.
    required_files = [
        config.BEST_MODEL_PATH,
        config.VOCAB_PATH,
        config.SPLITS_PATH,
        config.CAPTIONS_FILE,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    # Load the vocabulary and saved train/validation/test split.
    vocab = Vocabulary.load(config.VOCAB_PATH)
    splits = load_json(config.SPLITS_PATH)

    # Load and clean the captions.
    df = load_captions(config.CAPTIONS_FILE)

    # Build a loader containing each test image and all its reference captions.
    test_loader = build_eval_loader(
        df=df,
        image_names=splits["test"],
        images_dir=config.IMAGES_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=0,
    )

    print("Test images:", len(test_loader.dataset))

    # Load the trained decoder and pretrained CNN encoder.
    decoder, checkpoint = load_decoder(config.BEST_MODEL_PATH, device)

    encoder = InceptionEncoder(pretrained=True).to(device)
    encoder.eval()
    decoder.eval()

    # Store generated captions and reference captions for metric calculation.
    all_references = []
    all_predictions = []

    print("\nGenerating captions for test images...")

    with torch.no_grad():
        for images, names, references in tqdm(test_loader):

            images = images.to(device)

            # Extract image features using InceptionV3.
            features = encoder(images)

            # Generate captions using the LSTM decoder.
            generated_ids = decoder.generate_greedy(
                features=features,
                start_idx=vocab.start_idx,
                end_idx=vocab.end_idx,
                blocked_ids=[
                    vocab.pad_idx,
                    vocab.start_idx,
                    vocab.unk_idx,
                ],
                max_len=config.MAX_CAPTION_LEN + 1,
            )

            # Convert word IDs into readable sentences.
            for i in range(len(names)):
                prediction = vocab.decode(
                    generated_ids[i].cpu().tolist()
                )

                reference_tokens = [
                    ref.split() for ref in references[i]
                ]

                prediction_tokens = prediction.split()

                all_references.append(reference_tokens)
                all_predictions.append(prediction_tokens)

    if not all_predictions:
        raise ValueError("No test captions were generated.")

    # BLEU scores.
    smoothing = SmoothingFunction().method1

    bleu1 = corpus_bleu(
        all_references,
        all_predictions,
        weights=(1, 0, 0, 0),
        smoothing_function=smoothing,
    )

    bleu2 = corpus_bleu(
        all_references,
        all_predictions,
        weights=(0.5, 0.5, 0, 0),
        smoothing_function=smoothing,
    )

    bleu3 = corpus_bleu(
        all_references,
        all_predictions,
        weights=(1/3, 1/3, 1/3, 0),
        smoothing_function=smoothing,
    )

    bleu4 = corpus_bleu(
        all_references,
        all_predictions,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=smoothing,
    )

    # METEOR score.
    meteor_scores = []

    for references, prediction in zip(
        all_references, all_predictions
    ):
        if prediction:
            meteor_scores.append(
                meteor_score(references, prediction)
            )
        else:
            meteor_scores.append(0.0)

    meteor = sum(meteor_scores) / len(meteor_scores)

    # ROUGE-L score.
    rouge = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=True,
    )

    rouge_scores = []

    for references, prediction in zip(
        all_references, all_predictions
    ):
        predicted_sentence = " ".join(prediction)

        # Compare against every reference and keep the best score.
        scores_for_image = []

        for reference in references:
            reference_sentence = " ".join(reference)

            score = rouge.score(
                reference_sentence,
                predicted_sentence,
            )

            scores_for_image.append(score["rougeL"].fmeasure)

        rouge_scores.append(
            max(scores_for_image) if scores_for_image else 0.0
        )

    rouge_l = sum(rouge_scores) / len(rouge_scores)

    # Store all results.
    results = {
        "test_images": len(all_predictions),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "BLEU-1": round(bleu1, 4),
        "BLEU-2": round(bleu2, 4),
        "BLEU-3": round(bleu3, 4),
        "BLEU-4": round(bleu4, 4),
        "METEOR": round(meteor, 4),
        "ROUGE-L": round(rouge_l, 4),
    }

    results_path = config.OUTPUTS_DIR / "evaluation_results.json"

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n========== TEST EVALUATION RESULTS ==========")

    for metric, value in results.items():
        print(f"{metric}: {value}")

    print("=============================================")
    print("\nResults saved to:", results_path)


if __name__ == "__main__":
    evaluate()
