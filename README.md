# Multimodal Hateful Meme Detection

Binary classification of memes (hateful vs. non-hateful) on the **Facebook (Meta) Hateful Memes Challenge** dataset, comparing unimodal visual, unimodal text, and multimodal image+text fusion approaches.

**Tech Stack:** Python · TensorFlow / Keras · TensorFlow Hub (`BERT`) · Hugging Face `transformers` (`DistilBERT`) · `VGG16` · `InceptionV3` · scikit-learn · pandas · NumPy · Matplotlib / Seaborn · Google Colab

![Architecture Overview](docs/architecture.png)

## Models & Results

| Model | Notebook | Modality | Architecture | Reported Accuracy |
| :--- | :--- | :--- | :--- | :---: |
| **Model 1** | [`Model_1.ipynb`](Model_1.ipynb) | Image only | Frozen ImageNet `VGG16` (`224×224`) → `GlobalMaxPooling2D` → `Dense(64)` → `Sigmoid` | **54%** |
| **Model 2** | [`Model_2.ipynb`](Model_2.ipynb) | Text only | Frozen TF Hub `BERT` (`768`-d pooled output) → `Dropout(0.1)` → `Sigmoid` (+ `DistilBERT` fine-tuning) | **56%** (`test_seen`) / **62.15%** (`test_unseen`) |
| **Model 3** | [`Model_3.ipynb`](Model_3.ipynb) | Image + Text | Frozen `InceptionV3` (`2048`-d) + TF Hub `BERT` (`768`-d) with Early, Additive, Late, and Tensor Fusion | **59%** (best reported) |

## Highlights

- **Three-way modality comparison:** Benchmarks visual-only (`VGG16`), text-only (`BERT` / `DistilBERT`), and joint multimodal models on the same dataset splits (`8,500` train, `500` `dev_seen`, `1,000` `test_seen`).
- **Multiple fusion strategies (`Model_3.ipynb`):**
  - **Early Fusion:** Concatenates `2048`-d image and `768`-d text features into a `Dense(512)` + stacked `LSTM(512 → 216)` head (`55.4%` on `test_seen`).
  - **Additive Fusion:** Combines `Dense(256)` image features and `LSTM(256)` text features via element-wise addition.
  - **Late Fusion:** Concatenates `64`-d projected image features with `LSTM(64)` text features before an MLP head (`51.6%` on `test_seen`).
  - **Tensor Fusion:** Computes outer-product interaction (`(64 + 1) × (64 + 1) = 4225`-d) followed by a 4-layer MLP (`53.0%` on `test_seen`).
- **Embedding visualization:** Includes 2D and 3D `t-SNE` plots of image, text, and tensor-fused representations alongside training/validation loss and accuracy curves.

## Dataset

Trained and evaluated on the **Facebook Hateful Memes Challenge** dataset, where each sample pairs a meme image (`img/*.png`) with its extracted caption (`text`) and binary hate-speech label (`0` non-hateful, `1` hateful) stored in JSONL manifests (`train.jsonl`, `dev_seen.jsonl`, `test_seen.jsonl`, and unseen splits in `Model_2.ipynb`).

### Sample Memes

| | | | | |
| :---: | :---: | :---: | :---: | :---: |
| ![Meme 01546](Memes/01546.png) | ![Meme 01578](Memes/01578.png) | ![Meme 03794](Memes/03794.png) | ![Meme 28063](Memes/28063.png) | ![Meme 46802](Memes/46802.png) |

## Repository Structure

```text
Multimodal-hateful-meme-detection/
├── Model_1.ipynb          # Image-only classifier (frozen VGG16)
├── Model_2.ipynb          # Text-only classifier (TF Hub BERT + DistilBERT fine-tuning)
├── Model_3.ipynb          # Multimodal fusion models (InceptionV3 + BERT + t-SNE)
├── Memes/                 # Sample meme images from the dataset
└── docs/
    └── architecture.png   # End-to-end architecture diagram
```

## Getting Started

The notebooks were developed for **Google Colab** (with GPU runtime and Google Drive storage).

1. **Obtain the dataset:** Download the Facebook Hateful Memes Challenge archive (`hateful_memes.zip` containing `train.jsonl`, `dev_seen.jsonl`, `test_seen.jsonl`, `dev_unseen.jsonl`, `test_unseen.jsonl`, and `img/`) and upload it to your Google Drive.
2. **Open a notebook in Google Colab** (or Jupyter with TensorFlow, Keras, TensorFlow Hub, `tensorflow-text`, `transformers`, `evaluate`, `scikit-learn`, `pandas`, `matplotlib`, and `seaborn` installed):
   - `Model_1.ipynb` — visual-only baseline
   - `Model_2.ipynb` — text-only baseline and `DistilBERT` fine-tuning
   - `Model_3.ipynb` — multimodal feature extraction (`InceptionV3` + `BERT`), fusion experiments, and `t-SNE` analysis
3. **Update Drive paths:** Adjust the `/content/gdrive/MyDrive/...` dataset and checkpoint paths in the top cells to match your Drive folder, then run all cells sequentially.