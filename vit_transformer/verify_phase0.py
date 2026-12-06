"""Phase 0 check: can we load google/vit-base-patch16-224 and get (B, 197, 768)?"""
import json
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoImageProcessor, ViTModel

ROOT = Path(__file__).resolve().parents[1]          # the project folder
MODEL_NAME = "google/vit-base-patch16-224"

print("torch:", torch.__version__, "| transformers:", transformers.__version__)

# 1) Part 2 must reuse Part 1's split, so read the first training image from it
splits = json.load(open(ROOT / "data" / "processed" / "splits.json"))
img_path = ROOT / "data" / "images" / "Images" / splits["train"][0]
print("Sample image:", img_path.name, "| exists:", img_path.exists())

# 2) Load the image processor (resize to 224x224 + normalise) and the ViT model
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
vit = ViTModel.from_pretrained(MODEL_NAME)
vit.eval()
print("Model loaded. Parameters:", f"{sum(p.numel() for p in vit.parameters()):,}")

# 3) One real image
image = Image.open(img_path).convert("RGB")
inputs = processor(images=image, return_tensors="pt")
print("Processed image tensor:", tuple(inputs["pixel_values"].shape))
with torch.no_grad():
    out = vit(**inputs).last_hidden_state
print("One image  ->", tuple(out.shape), "(expected (1, 197, 768))")

# 4) A batch of 4 (same image repeated, just for the shape test)
batch = processor(images=[image] * 4, return_tensors="pt")
with torch.no_grad():
    out4 = vit(**batch).last_hidden_state
print("Batch of 4 ->", tuple(out4.shape), "(expected (4, 197, 768))")

assert tuple(out.shape) == (1, 197, 768) and tuple(out4.shape) == (4, 197, 768)
print("PHASE 0 ViT CHECK PASSED")