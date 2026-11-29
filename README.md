# MM-CTR Challenge (WWW 2025 EReL@MIR) – Task 1 & 2 cascaded pipeline

Multimodal click-through-rate prediction on **MicroLens-1M**, CPU-only (no GPU needed).
Evaluation metric: **AUC**. The whole test set (343,025 rows) is predicted.

![Graphical abstract](graphical_abstract.png)

## Approach

Two **separate, disjoint** models (cascade, no end-to-end training), as required by the challenge.

### Task 1 – Item embeddings (`task1_embeddings.py`)
Builds a 128-d vector for every item, without using any label or external data:

`embedding = [ PCA-64(provided multimodal embedding) | SVD-64(PPMI of item co-occurrences in user histories) ]`

* content part: provided 128-d embedding, standardised, reduced with PCA;
* behavioural part: items clicked close together in user histories (window of 3) -> PPMI matrix -> truncated SVD;
* both blocks are rescaled to the same magnitude and concatenated.

### Task 2 – CTR model (`train_nn.py`)
A single neural network trained end to end (frozen item embeddings, no trees, no ensemble):

* **Target attention (DIN-style)** over the last 20 clicked items, with time-gap embeddings;
* **DCNv2** cross network + MLP on top;
* item features: ID embedding, projected Task-1 embedding, tags;
* context features: user ID, likes/views level, hour, weekday, popularity buckets (item/user counts, item age), cosine similarity between the candidate and the history (max / mean / last);
* regularisation: dropout, weight decay, cosine LR schedule, validation every 250 steps with best-checkpoint selection.

## Run

Easiest: open `MMCTR_pipeline.ipynb` in Jupyter Lab and run all cells (set `QUICK_TEST = True` for a fast check). Or with the scripts:

```bash
pip install -r requirements.txt
# put train.parquet, valid.parquet, test_unlabeled.parquet, item_info.parquet in ./MicroLens
python task1_embeddings.py     # -> item_emb_task1.npy   (~1 min)
python train_nn.py             # -> prediction_nn.csv    (~35 min on CPU, 2M training rows, 2 epochs)
```

Optional environment variables: `N_TRAIN` (training rows, `0` = all), `EPOCHS`, `EVAL_EVERY`, `N_SEQ`, `EMB_FILE`, `MICROLENS_DIR`.
Submission file: copy `prediction_nn.csv` to `prediction.csv` and zip it for Codabench.

## Results (validation AUC)

| Model | Embeddings | AUC valid |
|---|---|---|
| Neural v1 (DIN + DCNv2, 200k rows, 1 epoch) | provided | 0.559 |
| Neural v1 (2M rows, 3 epochs, best epoch) | provided | 0.708 |
| **Neural v2 (this repo, 2M rows, 2 epochs)** | **Task 1 embeddings** | **0.8237** |
| LightGBM baseline (not allowed by the official rules, reference only) | provided | 0.82371 |

Validation AUC curve: see `auc_validation.png`. Codabench test score: 0.8243.

Note: v2 also adds popularity features and stronger regularisation, so the gain between v1 and v2 is not due to the Task 1 embeddings alone.
Only 2M of the 6.15M training rows were used because of the CPU-only setting; using all rows and more epochs is the obvious next step.

## Rules compliance
Only the provided data; no external data; one neural network for CTR; item embeddings are produced by a separate model; no tree model or ensemble in the submitted pipeline.
