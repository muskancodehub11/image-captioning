"""
model.py - the CNN encoder + LSTM decoder, written with PyTorch nn.Module.

    Image -> InceptionV3 -> 2048 numbers -> projection -> LSTM -> words

Classes
-------
InceptionEncoder       frozen pretrained CNN: image (B,3,299,299) -> features (B,2048)
CaptionDecoder         trainable part: feature projection + GloVe embedding + LSTM + output layer
ImageCaptioningModel   encoder + decoder glued together (used for new images in Phase 3)

Conditioning method (how the LSTM "sees" the image)
---------------------------------------------------
The image feature is projected to the LSTM hidden size and turned into the LSTM's
STARTING memory (h0 and c0). The LSTM then reads <start> and begins writing words,
already "knowing" what the picture contains. Training and inference use exactly the
same `init_state()` function, so they cannot drift apart.
"""
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torchvision.models import Inception_V3_Weights, inception_v3

from src import config


# ----------------------------------------------------------------------------
# ENCODER
# ----------------------------------------------------------------------------
class InceptionEncoder(nn.Module):
    """
    Pretrained InceptionV3 with its final classification layer removed.

    The network ends with global average pooling, which squeezes the last feature map
    (2048 channels x 8 x 8) into ONE vector of 2048 numbers. Each number measures how
    strongly one learned visual pattern (texture, shape, object part) appears in the image.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        if pretrained:
            # torchvision automatically sets transform_input=True for these weights,
            # which converts our ImageNet-normalised input to what the weights expect.
            net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        else:  # random weights: ONLY for fast code tests, never for real results
            net = inception_v3(weights=None, aux_logits=False, init_weights=True,
                               transform_input=False)
        net.aux_logits = False       # drop the auxiliary training-time classifier
        net.AuxLogits = None
        net.fc = nn.Identity()       # remove the 1000-class ImageNet layer -> output is 2048-d
        self.net = net

        for p in self.net.parameters():   # frozen: no learning inside the CNN
            p.requires_grad = False
        self.net.eval()

    def train(self, mode: bool = True):
        # Even if the parent model is switched to train mode, keep the CNN in eval mode
        # (BatchNorm statistics and dropout must stay fixed for a frozen network).
        return super().train(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images)      # (B, 2048)


# ----------------------------------------------------------------------------
# DECODER
# ----------------------------------------------------------------------------
class CaptionDecoder(nn.Module):
    def __init__(self, vocab_size: int, embedding_matrix=None, embed_dim: int = config.EMBEDDING_DIM,
                 hidden_dim: int = config.HIDDEN_DIM, feature_dim: int = config.FEATURE_DIM,
                 dropout: float = config.DROPOUT, pad_idx: int = config.PAD_IDX,
                 freeze_embeddings: bool = True):
        super().__init__()
        # Saved inside the checkpoint so the SAME architecture can be rebuilt for inference.
        self.hparams = dict(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim,
                            feature_dim=feature_dim, dropout=dropout, pad_idx=pad_idx,
                            freeze_embeddings=freeze_embeddings)
        self.pad_idx = pad_idx

        # 1) Word embeddings, initialised from GloVe (row i = vector of word with id i)
        if embedding_matrix is not None:
            weight = torch.as_tensor(embedding_matrix, dtype=torch.float32)
            if weight.shape != (vocab_size, embed_dim):
                raise ValueError(f"Embedding matrix {tuple(weight.shape)} does not match "
                                 f"(vocab_size={vocab_size}, embed_dim={embed_dim})")
            self.embedding = nn.Embedding.from_pretrained(weight, freeze=freeze_embeddings,
                                                          padding_idx=pad_idx)
        else:  # used when loading a checkpoint: real values come from the saved weights
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
            self.embedding.weight.requires_grad = not freeze_embeddings

        # 2) Feature projection: 2048 CNN numbers -> hidden_dim (what the LSTM can use)
        self.feature_proj = nn.Sequential(nn.Dropout(dropout),
                                          nn.Linear(feature_dim, hidden_dim),
                                          nn.ReLU())
        # 3) Turn the projected image into the LSTM's initial hidden state and cell state
        self.init_h = nn.Linear(hidden_dim, hidden_dim)
        self.init_c = nn.Linear(hidden_dim, hidden_dim)

        # 4) LSTM + dropout + output layer (hidden state -> one score per vocabulary word)
        self.embed_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.out_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    # ---- shared by training AND inference ----------------------------------------
    def init_state(self, features: torch.Tensor):
        """features (B,2048) -> (h0, c0), each of shape (1, B, hidden_dim)."""
        z = self.feature_proj(features)
        h0 = torch.tanh(self.init_h(z)).unsqueeze(0)
        c0 = torch.tanh(self.init_c(z)).unsqueeze(0)
        return h0.contiguous(), c0.contiguous()

    def step(self, token_ids: torch.Tensor, state):
        """One decoding step. token_ids (B,) -> logits (B, vocab), new state."""
        emb = self.embedding(token_ids).unsqueeze(1)           # (B, 1, 300)
        out, state = self.lstm(emb, state)                     # (B, 1, hidden)
        return self.fc(out.squeeze(1)), state

    # ---- training: teacher forcing --------------------------------------------------
    def forward(self, features: torch.Tensor, captions_in: torch.Tensor) -> torch.Tensor:
        """
        features    : (B, 2048)
        captions_in : (B, T)   = caption WITHOUT its last token  ([<start>, a, dog, ...])
        returns     : (B, T, vocab)  scores for the NEXT word at every position

        Teacher forcing: at every step the LSTM receives the TRUE previous word from the
        dataset, not its own (possibly wrong) prediction.
        """
        emb = self.embed_dropout(self.embedding(captions_in))
        out, _ = self.lstm(emb, self.init_state(features))
        return self.fc(self.out_dropout(out))

    # ---- inference: greedy decoding -------------------------------------------------
    @torch.no_grad()
    def generate_greedy(self, features: torch.Tensor, start_idx: int, end_idx: int,
                        blocked_ids: Optional[List[int]] = None,
                        max_len: int = config.MAX_CAPTION_LEN + 1) -> torch.Tensor:
        """
        Greedy decoding: at each step pick the single most likely next word, feed it back
        in, repeat until <end> or max_len. Returns ids (B, steps).
        `blocked_ids` (e.g. <pad>, <start>, <unk>) can never be generated.
        """
        was_training = self.training
        self.eval()
        h = self.init_state(features)
        tokens = torch.full((features.size(0),), start_idx, dtype=torch.long,
                            device=features.device)
        finished = torch.zeros_like(tokens, dtype=torch.bool)
        generated = []
        for _ in range(max_len):
            logits, h = self.step(tokens, h)
            if blocked_ids:
                logits[:, blocked_ids] = float("-inf")
            tokens = logits.argmax(dim=-1)
            generated.append(tokens)
            finished |= tokens == end_idx
            if bool(finished.all()):
                break
        self.train(was_training)
        return torch.stack(generated, dim=1)


# ----------------------------------------------------------------------------
# FULL MODEL (image in, caption ids out)
# ----------------------------------------------------------------------------
class ImageCaptioningModel(nn.Module):
    """Image -> InceptionV3 -> features -> CaptionDecoder -> caption."""

    def __init__(self, decoder: CaptionDecoder, pretrained_encoder: bool = True):
        super().__init__()
        self.encoder = InceptionEncoder(pretrained=pretrained_encoder)
        self.decoder = decoder

    def forward(self, images: torch.Tensor, captions_in: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(images), captions_in)

    @torch.no_grad()
    def generate(self, images: torch.Tensor, start_idx: int, end_idx: int,
                 blocked_ids: Optional[List[int]] = None,
                 max_len: int = config.MAX_CAPTION_LEN + 1) -> torch.Tensor:
        return self.decoder.generate_greedy(self.encoder(images), start_idx, end_idx,
                                            blocked_ids, max_len)


# ----------------------------------------------------------------------------
# Checkpoints. Only the DECODER is saved: the CNN is frozen, so torchvision's
# pretrained weights are simply loaded again when needed (keeps the file small).
# ----------------------------------------------------------------------------
def save_checkpoint(path, decoder: CaptionDecoder, epoch: int, train_loss: float,
                    val_loss: float) -> None:
    torch.save({"decoder_state_dict": decoder.state_dict(), "hparams": decoder.hparams,
                "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}, path)


def load_decoder(path, device) -> (CaptionDecoder, dict):
    """Rebuild the decoder from a checkpoint. Returns (decoder, checkpoint_dict)."""
    ckpt = torch.load(path, map_location=device)
    decoder = CaptionDecoder(**ckpt["hparams"])
    decoder.load_state_dict(ckpt["decoder_state_dict"])
    return decoder.to(device).eval(), ckpt
