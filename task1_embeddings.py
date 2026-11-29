"""TASK 1 - Embeddings multimodaux d'items (128 dimensions), sans GPU.

Idee : on ne se contente pas de l'embedding fourni. On le combine avec un embedding
"comportemental" appris a partir des historiques d'utilisateurs (items cliques ensemble).

    embedding final (128) = [ PCA_64(embedding fourni, standardise)  |  SVD_64(PPMI co-occurrences) ]

Contraintes respectees : donnees fournies uniquement, aucun label utilise, modele
independant du modele CTR (cascade, pas de bout en bout).

Usage :   py task1_embeddings.py
Sortie :  item_emb_task1.npy  (matrice n_item x 128, indexee par item_id, ligne 0 = padding)
Variables : N_SEQ (nb de sequences echantillonnees, defaut 400000), MICROLENS_DIR
"""
import os
import time

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.decomposition import PCA, TruncatedSVD

D = os.environ.get("MICROLENS_DIR", "MicroLens")
N_SEQ = int(os.environ.get("N_SEQ", 400_000))
L, WIN, DIM = 20, 3, 64
SEED = 0
OUT = "item_emb_task1.npy"
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)


train = pl.read_parquet(f"{D}/train.parquet")
valid = pl.read_parquet(f"{D}/valid.parquet")
test = pl.read_parquet(f"{D}/test_unlabeled.parquet")
info = pl.read_parquet(f"{D}/item_info.parquet")
ids = info["item_id"].to_numpy()
n_item = int(max(ids.max(), *(d["item_id"].max() for d in (train, valid, test)))) + 1

# ---- 1) contenu : embedding fourni -> standardisation -> PCA 64
raw = np.asarray(info["item_emb_d128"].to_list(), dtype=np.float32)
raw = (raw - raw.mean(0)) / (raw.std(0) + 1e-6)
content = np.zeros((n_item, DIM), np.float32)
content[ids] = PCA(DIM, random_state=SEED).fit_transform(raw)
log("contenu OK")

# ---- 2) comportement : co-occurrences dans les historiques (sans label)
hists = pl.concat([d.select("hist_seq") for d in (train, valid, test)])
hists = hists.sample(min(N_SEQ, hists.height), seed=SEED)["hist_seq"].to_list()
H = np.zeros((len(hists), L), np.int32)
for i, h in enumerate(hists):
    h = h[-L:]
    if len(h):
        H[i, L - len(h):] = h
rows, cols = [], []
for k in range(1, WIN + 1):
    a, b = H[:, :-k], H[:, k:]
    m = (a > 0) & (b > 0)
    rows.append(a[m])
    cols.append(b[m])
r, c = np.concatenate(rows), np.concatenate(cols)
C = sp.coo_matrix((np.ones(len(r), np.float32), (r, c)), shape=(n_item, n_item)).tocsr()
C = C + C.T
log("co-occurrences :", C.nnz, "paires distinctes")

# PPMI (lissage 0.75 sur les marginales)
C = C.tocoo()
rs = np.asarray(C.sum(1)).ravel()
cs = np.asarray(C.sum(0)).ravel() ** 0.75
tot = rs.sum()
pmi = np.log((C.data * cs.sum()) / (rs[C.row] * cs[C.col] + 1e-9) + 1e-9)
keep = pmi > 0
P = sp.csr_matrix((pmi[keep], (C.row[keep], C.col[keep])), shape=(n_item, n_item))
svd = TruncatedSVD(DIM, algorithm="randomized", n_iter=5, random_state=SEED)
U = svd.fit_transform(P).astype(np.float32)          # = U * S
log("SVD OK")

# ---- 3) fusion 128 d, chaque bloc remis a la meme echelle
def scale(x):
    nz = np.abs(x).sum(1) > 0
    return x / (x[nz].std() + 1e-8)


E = np.concatenate([scale(content), scale(U)], axis=1).astype(np.float32)
E[0] = 0
np.save(OUT, E)
log("ecrit", OUT, E.shape, "| items avec signal comportemental :", int((np.abs(U).sum(1) > 0).sum()))
