"""
app.py
Streamlit web application for the Image Captioning project.
"""

import streamlit as st
import torch

from src import config
from src.model import InceptionEncoder
from src.preprocessing import load_image, get_image_transform
from src.utils import get_device
from src.vocabulary import Vocabulary
from src.model import load_decoder


st.set_page_config(
    page_title="Image Caption Generator",
    page_icon="📷",
    layout="centered",
)

st.title("📷 Image Caption Generator")
st.write(
    "Upload an image and the CNN + LSTM model will generate "
    "a natural-language caption describing it."
)


@st.cache_resource
def load_model():
    """Load the trained model once and reuse it between app interactions."""

    device = get_device()

    decoder, checkpoint = load_decoder(
        config.BEST_MODEL_PATH,
        device,
    )

    encoder = InceptionEncoder(pretrained=True).to(device)
    encoder.eval()
    decoder.eval()

    vocab = Vocabulary.load(config.VOCAB_PATH)

    return encoder, decoder, vocab, device


uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:

    # Display the uploaded image.
    from PIL import Image

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True,
    )

    if st.button("Generate Caption", type="primary"):

        try:
            with st.spinner("Generating caption..."):

                # Load the model and vocabulary.
                encoder, decoder, vocab, device = load_model()

                # Apply the same image preprocessing used during training.
                transform = get_image_transform()
                image_tensor = transform(image).unsqueeze(0).to(device)

                # Extract image features and generate the caption.
                with torch.no_grad():

                    features = encoder(image_tensor)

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

                caption = vocab.decode(
                    generated_ids[0].cpu().tolist()
                )

            st.success("Caption generated successfully!")

            st.subheader("Generated Caption")
            st.write(caption)

        except Exception as error:
            st.error(f"Something went wrong: {error}")

st.divider()

st.caption(
    "Project: Image Captioning using CNN (InceptionV3) "
    "+ LSTM with GloVe word embeddings."
)
