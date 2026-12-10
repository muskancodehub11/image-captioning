"""
predict.py (Part 2) - caption one image with the ViT + Transformer model.

    python -m vit_transformer.predict path\\to\\image.jpg
    python -m vit_transformer.predict path\\to\\image.jpg --checkpoint saved_models_vit\\last_checkpoint.pth
"""
import argparse
from pathlib import Path

import torch

from vit_transformer import config
from vit_transformer.dataset import get_processor, load_pixels
from vit_transformer.model import ViTCaptioningModel
from vit_transformer.transformer_decoder import TransformerCaptionDecoder
from vit_transformer.vit_encoder import ViTEncoder
from vit_transformer.vocabulary import Vocabulary


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    decoder = TransformerCaptionDecoder(**ckpt["hparams"])
    decoder.load_state_dict(ckpt["decoder_state_dict"])
    return ViTCaptioningModel(ViTEncoder(), decoder).to(device).eval()


def caption_image(image_path, model, vocab, processor, device) -> str:
    pixels = load_pixels(Path(image_path), processor).unsqueeze(0).to(device)
    with torch.no_grad():
        ids = model.generate_greedy(
            pixels, blocked_ids=[config.PAD_IDX, config.START_IDX, config.UNK_IDX])
    return vocab.decode(ids[0].cpu().tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Caption an image (ViT + Transformer).")
    parser.add_argument("image", help="path to an image file")
    parser.add_argument("--checkpoint", default=str(config.SAVED_MODELS_DIR / "best_model.pth"))
    args = parser.parse_args()

    if not Path(args.image).exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    caption = caption_image(args.image, model, Vocabulary.load(), get_processor(), device)
    print("\nGenerated Caption:")
    print(caption)
