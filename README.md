# MM-CTR Challenge (WWW 2025 EReL@MIR) – Task 1 & 2 cascaded pipeline

Multimodal click-through-rate prediction on **MicroLens-1M** (MM-CTR version).
Metric: **AUC**. The **whole** test set (343,025 rows) is predicted.

![Graphical abstract](graphical_abstract.png)

## Main file

**`MMCTR_pipeline_kaggle_v3.ipynb`** – the final, commented notebook (Task 1 + Task 2 + submission file).
All results below come from it. It runs on a Kaggle GPU (about 34 min) and also on CPU (much slower; use `QUICK_TEST = True` to check it quickly).

## Approach

Two **separate, disjoint** models (cascade, no end-to-end training), as required.

### Task 1 – Item embeddings
A 128-d vector per item, without labels or external data:

`embedding = [ PCA-64(provided embedding, standardised) | SVD-64(PPMI of item co-occurrences in user histories) ]`

* content block: provided 128-d embedding, standardised then reduced with PCA;
* behaviour block: items clicked close together (window of 3) in 1M sampled user histories -> PPMI matrix -> truncated SVD;
* both blocks are rescaled to the same magnitude and concatenated.

### Task 2 – CTR model
A single neural network, trained end to end on the frozen Task-1 embeddings (no trees, no ensemble):

* **target attention (DIN-style)** over the **50** last clicks, with time-gap embeddings;
* **DCNv2** cross layers (3) in parallel with an MLP;
* item representation: ID embedding + projected Task-1 embedding + tags;
* extra features: user ID, likes/views level, hour, weekday, popularity (item/user counts, item age), cosine similarity between the candidate and the history (max / mean / last);
* dropout 0.2, AdamW, cosine learning-rate schedule, validation every 5,000 steps, **best checkpoint kept**.

## Training setup (final run)

| Setting | Value |
|---|---|
| Training data | all 6,155,540 rows of `train.parquet` |
| Validation / test | all 340,220 / 343,025 rows |
| History length | 50 (full) |
| Batch size / learning rate | 256 / 5e-4 |
| Epochs | 5 (~120,000 steps) |
| Hardware | Kaggle GPU, about 34 minutes |

## Results

| Model | Setting | Valid AUC |
|---|---|---|
| Neural v1 (DIN + DCNv2, provided embeddings) | CPU, 200k rows, 1 epoch | 0.559 |
| Neural v1 | CPU, 2M rows, 3 epochs | 0.708 |
| Neural v2 (+ Task 1 embeddings, popularity features, regularisation) | CPU, 2M rows, 2 epochs, batch 4096, history 20 | 0.8237 (Codabench test: 0.8243) |
| **Neural v3 (this notebook)** | **GPU, full train, 5 epochs, batch 256, history 50** | **0.8709** (Codabench test: 0,8709) |
| LightGBM baseline (trees: not allowed by the official rules, reference only) | CPU |

Validation AUC curve: `auc_validation.png` (produced by the notebook).

### What made the difference
The largest gain (0.824 -> 0.871) came from **many more update steps** (batch 4096 -> 256, i.e. ~120k steps instead of ~1k) and from using the full training set and the full 50-click history. The ID embeddings (91,718 items, about 1M users) need many updates to be learned. Note that v2 also added Task-1 embeddings, popularity features and regularisation on top of v1, so these gains are not attributable to the embeddings alone.

### Limits
The winning solutions of the challenge reach about 0.98 AUC (Transformer over the history + DCNv2, extensive tuning). Our model is below that: it uses a lighter attention (DIN) instead of a Transformer, and validation AUC plateaus at epoch 5 while the training loss keeps decreasing (starting to overfit). Our dataset version (6.16M training rows) also differs from the one described in the winners' report (~3.6M), so scores are not strictly comparable. Next steps: Transformer encoder over the history, stronger regularisation on ID embeddings, richer Task-1 embeddings (text/image).

## Run

1. Put `train.parquet`, `valid.parquet`, `test_unlabeled.parquet`, `item_info.parquet` in a folder (locally `./MicroLens`, or as a Kaggle dataset).
2. Open `MMCTR_pipeline_kaggle_v3.ipynb` (Jupyter Lab or Kaggle with GPU) and run all cells.
3. Output: `item_emb_task1.npy`, `prediction.csv`, `submission.zip` (upload to Codabench), `auc_validation.png`.

`pip install -r requirements.txt` installs the dependencies.

## Rules compliance
Only the provided data; no external data; Task-1 embeddings are produced by a separate model without labels; one neural network for CTR, trained end to end with frozen item embeddings; no tree model, no ensemble in the submitted pipeline.
