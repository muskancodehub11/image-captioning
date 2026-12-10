"""
app_vit.py - Streamlit UI: upload an image, get a caption from the ViT + Transformer model,
optionally next to the Part 1 CNN-LSTM caption, plus the test-set scores of both models.

Run from the project folder (the one that contains src/ and vit_transformer/):
    streamlit run app_vit.py
"""
import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps

from vit_transformer import config as cfg2
from vit_transformer.dataset import get_processor
from vit_transformer.predict import load_model as load_vit_model
from vit_transformer.vocabulary import Vocabulary as VitVocab

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(page_title="Image Captioning", page_icon="🖼️", layout="wide")


# ---------------------------------------------------------------- cached model loading
@st.cache_resource(show_spinner="Loading ViT + Transformer model...")
def get_vit(checkpoint: str):
    return load_vit_model(checkpoint, DEVICE), VitVocab.load(), get_processor()


@st.cache_resource(show_spinner="Loading CNN-LSTM model...")
def get_cnn_lstm():
    from src.predict import load_captioning_model
    from src.preprocessing import get_image_transform
    encoder, decoder, vocab, device = load_captioning_model()
    return encoder, decoder, vocab, device, get_image_transform()


def caption_vit(image: Image.Image, model, vocab, processor) -> str:
    pixels = processor(images=image, return_tensors="pt")["pixel_values"].to(DEVICE)
    with torch.no_grad():
        ids = model.generate_greedy(
            pixels, blocked_ids=[cfg2.PAD_IDX, cfg2.START_IDX, cfg2.UNK_IDX])
    return vocab.decode(ids[0].cpu().tolist())


def caption_cnn_lstm(image: Image.Image) -> str:
    from src import config as cfg1
    encoder, decoder, vocab, device, transform = get_cnn_lstm()
    with torch.no_grad():
        feats = encoder(transform(image).unsqueeze(0).to(device))
        ids = decoder.generate_greedy(
            feats, vocab.start_idx, vocab.end_idx,
            blocked_ids=[vocab.pad_idx, vocab.start_idx, vocab.unk_idx],
            max_len=cfg1.MAX_CAPTION_LEN + 1)
    return vocab.decode(ids[0].cpu().tolist())


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Settings")
checkpoints = {p.name: p for p in sorted(cfg2.SAVED_MODELS_DIR.glob("*.pth"))}
if not checkpoints:
    st.error(f"No checkpoint found in {cfg2.SAVED_MODELS_DIR}. Put best_model.pth there.")
    st.stop()
default = list(checkpoints).index("best_model.pth") if "best_model.pth" in checkpoints else 0
ckpt_name = st.sidebar.selectbox("ViT checkpoint", list(checkpoints), index=default)
compare = st.sidebar.checkbox("Also show CNN-LSTM caption (Part 1)", value=True)
st.sidebar.caption(f"Running on: {DEVICE.type.upper()}")

# ---------------------------------------------------------------- main page
st.title("🖼️ Image Captioning")
st.write("Upload a photo and the model describes it in one sentence. "
         "ViT encoder + Transformer decoder, trained on Flickr8k.")

tab_demo, tab_scores = st.tabs(["Caption an image", "Test-set scores"])

with tab_demo:
    upload = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
    if upload is None:
        st.info("Upload a JPG or PNG to get a caption.")
    else:
        image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
        left, right = st.columns([1, 1])
        left.image(image, caption=upload.name, use_container_width=True)

        with right:
            with st.spinner("Generating caption..."):
                model, vocab, processor = get_vit(str(checkpoints[ckpt_name]))
                vit_caption = caption_vit(image, model, vocab, processor)
            st.subheader("ViT + Transformer")
            st.success(vit_caption.capitalize() + "." if vit_caption else "(no caption produced)")

            if compare:
                try:
                    with st.spinner("Generating CNN-LSTM caption..."):
                        cnn_caption = caption_cnn_lstm(image)
                    st.subheader("CNN-LSTM (Part 1)")
                    st.info(cnn_caption.capitalize() + "." if cnn_caption else "(no caption produced)")
                except Exception as e:  # Part 1 files missing or broken: keep the ViT result
                    st.warning(f"CNN-LSTM model could not be loaded: {e}")

        st.caption("Greedy decoding. Trained on everyday photos of people, animals and "
                   "outdoor scenes, so other kinds of images may get odd captions.")

with tab_scores:
    part1 = read_json(ROOT / "outputs" / "evaluation_results.json")
    part2 = read_json(ROOT / "outputs_vit" / "evaluation_results.json")
    if not (part1 and part2):
        st.info("Run `python -m vit_transformer.evaluate` to see the scores here.")
    else:
        metrics = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L"]
        st.dataframe(
            {"Metric": metrics,
             "CNN-LSTM": [part1[m] for m in metrics],
             "ViT-Transformer": [part2[m] for m in metrics]},
            hide_index=True, use_container_width=True)
        st.caption(f"{part2.get('images', 809)} test images, same vocabulary and scoring for both models.")
        st.bar_chart({"CNN-LSTM": {m: part1[m] for m in metrics},
                      "ViT-Transformer": {m: part2[m] for m in metrics}})

    img_path = ROOT / "outputs_vit" / "comparison_examples.png"
    if img_path.exists():
        st.subheader("Example captions from both models")
        st.image(str(img_path), use_container_width=True)
