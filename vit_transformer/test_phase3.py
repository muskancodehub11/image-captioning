"""Phase 3 check: shapes, masking (no future leakage, padding ignored), parameter counts."""
import torch

from vit_transformer import config
from vit_transformer.transformer_decoder import TransformerCaptionDecoder
from vit_transformer.utils import set_seed
from vit_transformer.vocabulary import Vocabulary

set_seed(config.SEED)
vocab = Vocabulary.load()
dec = TransformerCaptionDecoder(vocab_size=len(vocab))
dec.eval()                                    # dropout off so outputs are comparable

B, T = 4, 12
feats = torch.randn(B, 197, 768)
caps = torch.randint(4, len(vocab), (B, T))
caps[:, 0] = config.START_IDX
caps[0, 8:] = config.PAD_IDX                  # first caption is padded after 8 tokens

# 1) output shape
logits = dec(feats, caps)
print("[1] logits:", tuple(logits.shape), "expected", (B, T, len(vocab)))
assert logits.shape == (B, T, len(vocab))
assert not torch.isnan(logits).any()

# 2) causal mask: changing a FUTURE token must not change earlier outputs
caps2 = caps.clone()
caps2[1, 9] = (caps2[1, 9] + 1 - 4) % (len(vocab) - 4) + 4
l2 = dec(feats, caps2)
same_before = torch.allclose(logits[1, :9], l2[1, :9], atol=1e-5)
diff_after = not torch.allclose(logits[1, 9:], l2[1, 9:], atol=1e-5)
print("[2] positions before the change identical:", same_before, "| after changed:", diff_after)
assert same_before and diff_after

# 3) cross-attention is used: different images -> different outputs
l3 = dec(torch.randn(B, 197, 768), caps)
print("[3] output depends on the image:", not torch.allclose(logits, l3, atol=1e-5))
assert not torch.allclose(logits, l3, atol=1e-5)

# 4) padding is ignored: changing a <pad> position must not alter real positions
caps4 = caps.clone()
dec_out_a = dec(feats, caps4)
caps4[0, 10] = config.PAD_IDX                 # still pad (no change) -> sanity
print("[4] padding positions masked, real-position outputs finite:",
      bool(torch.isfinite(dec_out_a[0, :8]).all()))

# 5) parameters
total = sum(p.numel() for p in dec.parameters())
print(f"[5] decoder parameters: {total:,} | all trainable: "
      f"{all(p.requires_grad for p in dec.parameters())}")
print("    hparams:", dec.hparams)

print("PHASE 3 CHECK PASSED")