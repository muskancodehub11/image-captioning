"""
transformer_decoder.py (Part 2) - Transformer caption decoder.
Inputs : image_features (B, 197, 768)  = ViT output (the "memory")
         captions_in    (B, T)         = [<start>, w1, w2, ...] token ids
Output : logits (B, T, vocab_size)     = scores for the NEXT word at every position
"""
import math

import torch
import torch.nn as nn

from vit_transformer import config


class TransformerCaptionDecoder(nn.Module):
    def __init__(self, vocab_size: int,
                 d_model: int = config.D_MODEL,
                 nhead: int = config.N_HEADS,
                 num_layers: int = config.NUM_LAYERS,
                 dim_feedforward: int = config.DIM_FEEDFORWARD,
                 dropout: float = config.DROPOUT,
                 vit_dim: int = config.VIT_DIM,
                 max_seq_len: int = config.MAX_SEQ_LEN,
                 pad_idx: int = config.PAD_IDX):
        super().__init__()
        # saved inside checkpoints so the same architecture can be rebuilt later
        self.hparams = dict(vocab_size=vocab_size, d_model=d_model, nhead=nhead,
                            num_layers=num_layers, dim_feedforward=dim_feedforward,
                            dropout=dropout, vit_dim=vit_dim, max_seq_len=max_seq_len,
                            pad_idx=pad_idx)
        self.d_model, self.pad_idx = d_model, pad_idx

        # 768 -> 512 projection of the image tokens
        self.memory_proj = nn.Sequential(nn.Linear(vit_dim, d_model), nn.LayerNorm(d_model))

        # word + position embeddings
        self.word_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.emb_dropout = nn.Dropout(dropout)

        layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                                           dim_feedforward=dim_feedforward,
                                           dropout=dropout, batch_first=True,
                                           norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers,
                                             norm=nn.LayerNorm(d_model))
        self.fc = nn.Linear(d_model, vocab_size)

    @staticmethod
    def causal_mask(T: int, device) -> torch.Tensor:
        """(T, T) bool; True = NOT allowed to look (the future)."""
        return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)

    def encode_memory(self, image_features: torch.Tensor) -> torch.Tensor:
        """(B, 197, 768) -> (B, 197, 512)."""
        return self.memory_proj(image_features)

    def decode(self, captions_in: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """captions_in (B, T), memory (B, 197, 512) -> logits (B, T, vocab)."""
        B, T = captions_in.shape
        positions = torch.arange(T, device=captions_in.device).unsqueeze(0)      # (1, T)
        x = self.word_emb(captions_in) * math.sqrt(self.d_model) + self.pos_emb(positions)
        x = self.emb_dropout(x)
        out = self.decoder(
            tgt=x, memory=memory,
            tgt_mask=self.causal_mask(T, captions_in.device),
            tgt_key_padding_mask=(captions_in == self.pad_idx),
        )
        return self.fc(out)

    def forward(self, image_features: torch.Tensor, captions_in: torch.Tensor) -> torch.Tensor:
        return self.decode(captions_in, self.encode_memory(image_features))