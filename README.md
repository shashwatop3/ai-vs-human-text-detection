# AI vs. Human Text Detection

Comparative analysis and binary classification of human-written vs. AI-generated text using a hybrid of BERT embeddings and handcrafted statistical/linguistic features, with LSTM and Transformer classifiers.

> Final report: [`docs/NLPFinal.pdf`](docs/NLPFinal.pdf) · Project proposal: [`docs/NLPProject.pdf`](docs/NLPProject.pdf)

## Overview

With AI-generated content now widespread across writing, art, and code, reliably telling human authorship apart from machine authorship has become an important and hard problem. This project builds a binary text classifier that combines:

- **Semantic representation** — 768-dim `[CLS]` embeddings from a pre-trained BERT model, reduced to 50 dimensions via PCA (retaining ~76% of variance).
- **Structural representation** — 20 handcrafted statistical/linguistic features (punctuation ratio, word-length distribution, stopword ratio, sentence length, etc.).

These are concatenated into a **70-dimensional hybrid embedding** and fed to LSTM and Transformer classifiers, benchmarked against BERT-only (768-dim) baselines. The project also compares two data-augmentation strategies for balancing AI-generated samples: **random sampling** vs. **query expansion** (retrieval-augmented generation using a Wikipedia corpus).

Trained and evaluated on 600k+ human/AI text samples across two datasets (an 80/10/10 train/val/test split).

## Results

Test-set comparison of BERT-only vs. hybrid embeddings:

| Metric    | LSTM · BERT (768) | LSTM · Hybrid (70) | Transformer · BERT (768) | Transformer · Hybrid (70) |
|-----------|:---:|:---:|:---:|:---:|
| Accuracy  | 0.9954 | **0.9963** | 0.9855 | **0.9862** |
| Precision | 0.9932 | **0.9945** | 0.9756 | **0.9822** |
| Recall    | 0.9947 | **0.9958** | **0.9959** | 0.9903 |
| F1-score  | 0.9939 | **0.9951** | 0.9856 | **0.9862** |
| ROC-AUC   | 0.9998 | 0.9998 | **0.9983** | 0.9982 |

The 70-dim hybrid embedding matches or slightly exceeds full 768-dim BERT embeddings across both classifiers, despite a **>90% reduction in dimensionality** — a much cheaper representation for downstream storage/inference with no loss in discriminative power.

Query expansion vs. random sampling (for generating AI responses to balance classes): query-augmented responses were substantially closer to human writing in semantic similarity (0.617 vs. 0.304 cosine similarity) and lexical richness, though this closeness makes them modestly harder to classify — confirming that more human-like AI text is intrinsically harder to detect.

Full methodology, ablations, linguistic analysis, and discussion are in [`docs/NLPFinal.pdf`](docs/NLPFinal.pdf).

## Repository structure

```
.
├── notebooks/
│   ├── kaggle_binary_combined.ipynb   # End-to-end pipeline: load data → preprocess → linguistic
│   │                                  # analysis → statistical features → BERT embeddings → LSTM
│   ├── 08_hybrid_embeddings.ipynb     # Builds the 70-dim hybrid embedding (PCA-BERT + stats)
│   └── 09_hybrid_lstm_training.ipynb  # Trains/evaluates the hybrid-embedding LSTM vs. BERT baseline
├── docs/
│   ├── NLPFinal.pdf                   # Final report (IEEE format)
│   └── NLPProject.pdf                 # Earlier project proposal / interim report
├── requirements.txt
└── README.md
```

## Pipeline

1. **Data collection** — ~600k+ samples from two sources: a prompt/human-story/multi-LLM-response dataset (used for query expansion) and a large balanced human-vs-AI labeled dataset (used for classification).
2. **Preprocessing** — drop nulls, strip HTML/URLs/emails, normalize whitespace, remove length outliers.
3. **Linguistic analysis** — compare human vs. AI text on TTR, entropy, readability, vocabulary richness, sentence length, etc.
4. **Feature extraction** — 20 statistical features per sample (character/word/sentence counts, punctuation/uppercase/digit/space ratios, word-length ratios, stopword ratio).
5. **BERT embeddings** — `[CLS]` token, 768-dim, cached to disk.
6. **PCA reduction** — 768 → 50 dims (~76% variance retained).
7. **Hybrid embedding** — concatenate 50 PCA dims + 20 standardized statistical features → 70 dims.
8. **Classification** — LSTM (2 layers, hidden dim 256, dropout 0.3) and Transformer (8 heads, 3 encoder layers, feedforward dim 512) trained on both BERT-only and hybrid embeddings.
9. **Augmentation comparison** — random sampling vs. Wikipedia-retrieval query expansion for generating balanced AI responses.

## Tech stack

Python · PyTorch · HuggingFace `transformers` & `datasets` · scikit-learn (PCA, StandardScaler) · pandas/NumPy · Jupyter

## Getting started

```bash
git clone <this-repo-url>
cd NLP_project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/kaggle_binary_combined.ipynb
```

The notebooks expect precomputed BERT embeddings/datasets to be available locally or via Kaggle input paths (referenced but not included in this repo due to size); adjust the data paths at the top of each notebook to point at your own copies.

## Authors

Adla Vedh, Akhil Menon, Shashwat Ashvini Chaturvedi, Anjali R, Anand Kumar M — Dept. of Information Technology, NIT Karnataka, Surathkal.

## License

MIT — see [LICENSE](LICENSE).
