"""
vit_encoder.py (Part 2) - frozen pretrained Vision Transformer.
Input : pixel_values (B, 3, 224, 224)  (already normalised by the ViT image processor)
Output: (B, 197, 768)  = 1 CLS token + 196 patch tokens, each 768 numbers
"""
import torch
import torch.nn as nn
from transformers import ViTModel

from vit_transformer import config


class ViTEncoder(nn.Module):
    def __init__(self, model_name: str = config.VIT_MODEL_NAME, freeze: bool = True):
        super().__init__()
        self.vit = ViTModel.from_pretrained(model_name)
        # The pooler (CLS -> one vector) is never used and was newly initialised, so remove it.
        self.vit.pooler = None
        self.frozen = freeze
        if freeze:
            for p in self.vit.parameters():
                p.requires_grad = False
            self.vit.eval()

    def train(self, mode: bool = True):
        # A frozen encoder must stay in eval mode (its dropout must stay off)
        # even when the parent model is switched to train mode.
        return super().train(False if self.frozen else mode)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.frozen:
            with torch.no_grad():          # no gradients stored -> saves memory and time
                return self.vit(pixel_values=pixel_values).last_hidden_state
        return self.vit(pixel_values=pixel_values).last_hidden_state