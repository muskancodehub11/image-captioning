"""
model.py (Part 2) - ViT encoder + Transformer decoder.
No LSTM states, no InceptionV3 features: the image tokens are the decoder's cross-attention memory.
"""
from typing import List, Optional

import torch
import torch.nn as nn

from vit_transformer import config
from vit_transformer.transformer_decoder import TransformerCaptionDecoder
from vit_transformer.vit_encoder import ViTEncoder


class ViTCaptioningModel(nn.Module):
    def __init__(self, encoder: ViTEncoder, decoder: TransformerCaptionDecoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, pixel_values: torch.Tensor, captions_in: torch.Tensor) -> torch.Tensor:
        """Teacher forcing. pixel_values (B,3,224,224), captions_in (B,T) -> logits (B,T,vocab)."""
        features = self.encoder(pixel_values)          # (B, 197, 768), frozen, no grad
        return self.decoder(features, captions_in)

    @torch.no_grad()
    def generate_greedy(self, pixel_values: torch.Tensor,
                        start_idx: int = config.START_IDX, end_idx: int = config.END_IDX,
                        blocked_ids: Optional[List[int]] = None,
                        max_len: int = config.MAX_SEQ_LEN - 1) -> torch.Tensor:
        """
        Greedy decoding: at each step pick the single most likely next word.
        Returns ids (B, steps) WITHOUT <start>; positions after <end> are filled with <pad>.
        blocked_ids (e.g. <pad>, <start>, <unk>) can never be generated.
        """
        was_training = self.training
        self.eval()
        memory = self.decoder.encode_memory(self.encoder(pixel_values))   # computed ONCE
        B = pixel_values.size(0)
        seq = torch.full((B, 1), start_idx, dtype=torch.long, device=pixel_values.device)
        finished = torch.zeros(B, dtype=torch.bool, device=pixel_values.device)
        for _ in range(max_len):
            logits = self.decoder.decode(seq, memory)[:, -1, :]           # next-word scores
            if blocked_ids:
                logits[:, blocked_ids] = float("-inf")
            nxt = logits.argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, config.PAD_IDX), nxt)
            seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
            finished |= nxt == end_idx
            if finished.all():
                break
        self.train(was_training)
        return seq[:, 1:]


def build_model(vocab_size: int, freeze_vit: bool = True, **decoder_kwargs) -> ViTCaptioningModel:
    return ViTCaptioningModel(ViTEncoder(freeze=freeze_vit),
                              TransformerCaptionDecoder(vocab_size, **decoder_kwargs))


def save_checkpoint(path, decoder: TransformerCaptionDecoder, epoch: int,
                    train_loss: float, val_loss: float, extra: Optional[dict] = None) -> None:
    """Only the DECODER is saved: the ViT is frozen and reloaded from Hugging Face."""
    torch.save({"decoder_state_dict": decoder.state_dict(), "hparams": decoder.hparams,
                "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                **(extra or {})}, path)


def load_decoder(path, device="cpu") -> TransformerCaptionDecoder:
    ckpt = torch.load(path, map_location=device)
    decoder = TransformerCaptionDecoder(**ckpt["hparams"])
    decoder.load_state_dict(ckpt["decoder_state_dict"])
    return decoder.to(device)