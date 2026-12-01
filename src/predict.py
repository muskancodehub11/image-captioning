"""
predict.py
Generate a caption for a new image using the trained CNN + LSTM model.
"""

from pathlib import Path

import torch

from src import config
from src.model import InceptionEncoder, load_decoder
from src.preprocessing import load_image, get_image_transform
from src.utils import get_device
from src.vocabulary import Vocabulary


def load_captioning_model():
    """Load the trained LSTM decoder, pretrained CNN encoder and vocabulary."""

    device = get_device()

    if not config.BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {config.BEST_MODEL_PATH}"
        )

    if not config.VOCAB_PATH.exists():
        raise FileNotFoundError(
            f"Vocabulary not found: {config.VOCAB_PATH}"
        )

    # Load the trained decoder from Phase 2.
    decoder, checkpoint = load_decoder(config.BEST_MODEL_PATH, device)

    # Load the frozen pretrained InceptionV3 encoder.
    encoder = InceptionEncoder(pretrained=True).to(device)
    encoder.eval()

    # Load the vocabulary used during training.
    vocab = Vocabulary.load(config.VOCAB_PATH)

    return encoder, decoder, vocab, device


def predict_image(image_path):
    """
    Generate a caption for one image.

    Args:
        image_path: Path of the image.

    Returns:
        Generated caption as a string.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    encoder, decoder, vocab, device = load_captioning_model()

    # Open the image and convert it to RGB.
    image = load_image(image_path)

    # Apply exactly the same preprocessing used during training.
    transform = get_image_transform()
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Extract 2048 image features using InceptionV3.
    with torch.no_grad():
        features = encoder(image_tensor)

        # Generate words one by one using the LSTM.
        generated_ids = decoder.generate_greedy(
            features=features,
            start_idx=vocab.start_idx,
            end_idx=vocab.end_idx,
            blocked_ids=[vocab.pad_idx, vocab.start_idx, vocab.unk_idx],
            max_len=config.MAX_CAPTION_LEN + 1,
        )

    # Convert generated word IDs back into a sentence.
    caption = vocab.decode(generated_ids[0].cpu().tolist())

    return caption


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate a caption for an image."
    )
    parser.add_argument(
        "image",
        type=str,
        help="Path to the image file."
    )
    args = parser.parse_args()

    result = predict_image(args.image)

    print("\nGenerated Caption:")
    print(result)
