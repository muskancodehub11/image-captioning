# Image Captioning AI Using CNN and LSTM (PyTorch)

Encoder-Decoder image captioning: **InceptionV3 (CNN encoder) + LSTM (decoder) + GloVe 300D embeddings**,
implemented fully in PyTorch, with a Streamlit front end. Dataset: Flickr8k.

> Status: **Phases 1 and 2 are implemented.** Phase 3 (evaluation, predict.py, Streamlit app) is added next
> and this README grows with it.

## 1. Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate      Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```
On your own GPU PC install the matching PyTorch build from https://pytorch.org first.
Google Colab and Kaggle already include PyTorch.

## 2. Dataset preparation (manual - Kaggle login required)

The download needs a free Kaggle account and accepting the dataset terms, so it cannot be automated blindly.

1. Open https://www.kaggle.com/datasets/adityajn105/flickr8k and click **Download**.
2. Unzip. You get an `Images/` folder (8,091 jpg files) and `captions.txt`.
3. Place them like this:
   ```
   data/images/          <- all the .jpg files directly inside (not in a sub-folder)
   data/captions.txt
   ```
   The original `Flickr8k.token.txt` format is also accepted - just save it as `data/captions.txt`.

**On Kaggle Notebook:** add the dataset via "Add data", then set `config.IMAGES_DIR` and
`config.CAPTIONS_FILE` to the `/kaggle/input/...` paths (or copy files into `data/`).
**On Colab:** upload the zip to Google Drive, mount Drive, and unzip into `data/`.

## 3. GloVe embeddings

```bash
python -m src.download_glove
```
Downloads `glove.6B.zip` (~820 MB) from Stanford, extracts `glove.6B.300d.txt` to `data/glove/`,
and deletes the zip. If it fails, download manually from https://nlp.stanford.edu/projects/glove/
and put `glove.6B.300d.txt` in `data/glove/`.

## 4. Phase 1 - verify the data pipeline

```bash
python -m src.verify_phase1
```
Prints and saves: image/caption counts, split sizes, vocabulary size, cleaned and tokenised examples,
tensor shapes, GloVe coverage, and a list of PASS/FAIL checks. It ends with `PHASE 1 VERIFIED` only if
everything passed. Output files:

| File | Content |
|---|---|
| `saved_models/vocab.json` | word <-> id mappings |
| `data/processed/splits.json` | train/val/test image names |
| `data/processed/clean_captions.csv` | cleaned captions |
| `data/processed/glove_embedding_matrix.npy` | (vocab_size x 300) embedding matrix |
| `data/processed/bad_images.json` | missing / corrupted images |
| `outputs/phase1_report.txt/.json` | full report |
| `outputs/phase1_sample_batch.png` | sample images with their captions |

## 5. Phase 2 - model and training

```bash
python -m src.extract_features      # run InceptionV3 once on every image, cache the 2048-d vectors
python -m src.verify_phase2         # sanity-check the model BEFORE the long training run
python -m src.train                 # train the LSTM decoder (options: --epochs --batch-size --lr)
```
* The CNN is frozen, so its output for an image never changes. Features are computed once and cached in
  `data/processed/inception_features.pt`; training then only runs the LSTM (seconds to a few minutes per epoch).
* `extract_features` is the only slow step on a CPU (roughly 15-40 min). On Google Colab / Kaggle with a GPU it takes
  a couple of minutes: run it there, then download `inception_features.pt` into `data/processed/`.
* Outputs: `saved_models/best_model.pth`, `saved_models/last_checkpoint.pth`, `saved_models/train_config.json`,
  `outputs/training_loss.png`, `outputs/validation_loss.png`, `outputs/loss_curves.png`,
  `outputs/sample_predictions/validation_samples.png`.
* Only the decoder is stored in the checkpoint; the pretrained CNN is loaded from torchvision when needed.

**Troubleshooting - pretrained weights cannot be downloaded:** torchvision fetches InceptionV3 weights from
`download.pytorch.org` into `~/.cache/torch/hub/checkpoints/` (Windows: `C:\Users\<you>\.cache\torch\hub\checkpoints\`).
If your network blocks it, run the extraction on Colab/Kaggle instead.

## 6. Project structure

```
data/            images, captions.txt, glove/, processed/
src/
  config.py         all paths and constants
  utils.py          seeding, device, json helpers
  preprocessing.py  caption cleaning, image transform, split, image validation
  vocabulary.py     Vocabulary class + GloVe embedding matrix
  dataset.py        PyTorch Dataset, collate function, DataLoaders
  download_glove.py GloVe downloader
  verify_phase1.py  Phase 1 verification script
  model.py          InceptionEncoder + CaptionDecoder (LSTM) + full model
  extract_features.py  caches InceptionV3 features
  verify_phase2.py  model sanity checks
  train.py          training loop, checkpoints, plots, sample captions
  (evaluate.py, predict.py - Phase 3)
saved_models/    vocab.json, best_model.pth (after training)
outputs/         reports, plots, sample predictions
```
Improvement over the suggested layout: `download_glove.py` and `verify_phase1.py` were added so each
step can be run and checked on its own, and GloVe lives in its own `data/glove/` folder.
