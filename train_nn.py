"""TASK 2 - Modele CTR neuronal (DIN + DCNv2), 100 % PyTorch, tourne sur CPU.

Usage (depuis E:\\LaFac\\S3\\webAnalytic\\competition) :
    py task1_embeddings.py          # Task 1 -> item_emb_task1.npy
    py train_nn.py                  # Task 2 -> prediction_nn.csv (utilise item_emb_task1.npy s'il existe)

Variables d'environnement optionnelles :
    N_TRAIN        lignes de train utilisees (defaut 2000000, 0 = tout)
    EPOCHS         epoques (defaut 2)
    EVAL_EVERY     evaluation sur valid tous les N pas (defaut 250) -> garde le meilleur modele
    EMB_FILE       fichier d'embeddings (defaut item_emb_task1.npy, sinon embedding fourni)
    MICROLENS_DIR  dossier des parquet (defaut "MicroLens")

Respecte le reglement Task 2 : un seul reseau de neurones entraine de bout en bout,
embeddings d'items geles, pas d'arbres, pas d'ensemble.
"""
import copy
import os
import time

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

# ------------------------------------------------------------------ config
D = os.environ.get("MICROLENS_DIR", "MicroLens")
L = 20
N_TRAIN = int(os.environ.get("N_TRAIN", 2_000_000))
EPOCHS = int(os.environ.get("EPOCHS", 2))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", 250))
EMB_FILE = os.environ.get("EMB_FILE", "item_emb_task1.npy")
BATCH, LR = 4096, 1e-3
EMB, TAG_D, USER_D = 64, 16, 16
NB_GAP = NB_CNT = 24
SEED = 0
OUT = "prediction_nn.csv"

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(os.cpu_count() or 4)
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ donnees
train_full = pl.read_parquet(f"{D}/train.parquet")
valid = pl.read_parquet(f"{D}/valid.parquet")
test = pl.read_parquet(f"{D}/test_unlabeled.parquet")
info = pl.read_parquet(f"{D}/item_info.parquet")
log("train", train_full.shape, "valid", valid.shape, "test", test.shape)
train = train_full if N_TRAIN <= 0 else train_full.sample(min(N_TRAIN, train_full.height), seed=SEED)

n_item = int(max(info["item_id"].max(), *(d["item_id"].max() for d in (train_full, valid, test)))) + 1
n_user = int(max(d["user_id"].max() for d in (train_full, valid, test))) + 1
ids = info["item_id"].to_numpy()

if os.path.exists(EMB_FILE):
    E = np.load(EMB_FILE).astype(np.float32)
    if E.shape[0] < n_item:
        E = np.vstack([E, np.zeros((n_item - E.shape[0], E.shape[1]), np.float32)])
    log("embeddings Task 1 charges :", EMB_FILE, E.shape)
else:
    E = np.zeros((n_item, 128), np.float32)
    E[ids] = np.asarray(info["item_emb_d128"].to_list(), dtype=np.float32)
    log("embeddings fournis utilises (", EMB_FILE, "introuvable )")
E = E[:n_item]
nz = np.abs(E).sum(1) > 0
E[nz] = (E[nz] - E[nz].mean(0)) / (E[nz].std(0) + 1e-6)
E[0] = 0
EMB_DIM = E.shape[1]
En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)

T = np.zeros((n_item, 5), np.int64)
T[ids] = np.asarray(info["item_tags"].to_list(), dtype=np.int64)
n_tag = int(T.max()) + 1

# statistiques globales SANS label (train+valid+test), comme dans la baseline
allv = pl.concat([d.select(["user_id", "item_id", "timestamp"]) for d in (train_full, valid, test)])
item_cnt = np.bincount(allv["item_id"].to_numpy(), minlength=n_item)
user_cnt = np.bincount(allv["user_id"].to_numpy(), minlength=n_user)
first_ts = np.zeros(n_item, np.int64)
g = allv.group_by("item_id").agg(pl.col("timestamp").min().alias("t"))
first_ts[g["item_id"].to_numpy()] = g["t"].to_numpy()
del allv


def bucket(x):
    return np.minimum(np.floor(np.log2(np.maximum(x, 0) + 1)).astype(np.int64) + 1, NB_CNT - 1)


def to_mat(lists, width=L):
    out = np.zeros((len(lists), width), dtype=np.int64)
    for i, h in enumerate(lists):
        h = h[-width:]
        if len(h):
            out[i, width - len(h):] = h
    return out


def prepare(df):
    item = df["item_id"].to_numpy().astype(np.int64)
    user = df["user_id"].to_numpy().astype(np.int64)
    ts = df["timestamp"].to_numpy().astype(np.int64)
    hist = to_mat(df["hist_seq"].to_list())
    hts = to_mat(df["hist_seq_ts"].to_list())
    mask = hist > 0
    hours = np.clip((ts[:, None] - hts) / 3.6e6, 0, None)
    gap = np.where(mask, bucket(hours), 0)
    d = {
        "item": item, "user": user,
        "hist": hist.astype(np.int32), "gap": gap.astype(np.uint8),
        "hour": ((ts // 3_600_000) % 24).astype(np.int64),
        "dow": ((ts // 86_400_000) % 7).astype(np.int64),
        "likes": df["likes_level"].fill_null(0).to_numpy().astype(np.int64),
        "views": df["views_level"].fill_null(0).to_numpy().astype(np.int64),
        "icnt": bucket(item_cnt[item]).astype(np.uint8),
        "ucnt": bucket(user_cnt[user]).astype(np.uint8),
        "age": bucket((ts - first_ts[item]) / 3.6e6).astype(np.uint8),
    }
    if "label" in df.columns:
        d["y"] = df["label"].to_numpy().astype(np.float32)
    return d


log("preparation des features...")
tr, va, te = prepare(train), prepare(valid), prepare(test)
n_lik = int(max(d["likes"].max() for d in (tr, va, te))) + 1
n_view = int(max(d["views"].max() for d in (tr, va, te))) + 1
log("pret :", len(tr["item"]), "lignes d'entrainement")


# ------------------------------------------------------------------ modele
class Net(nn.Module):
    """Attention cible (DIN) sur l'historique + reseau de croisement DCNv2 + MLP."""

    def __init__(self):
        super().__init__()
        d_i = 2 * EMB + TAG_D
        self.id = nn.Embedding(n_item, EMB, padding_idx=0)
        self.mm = nn.Embedding.from_pretrained(torch.from_numpy(E), freeze=True, padding_idx=0)
        self.register_buffer("mmn", torch.from_numpy(En))
        self.mm_proj = nn.Sequential(nn.Linear(EMB_DIM, EMB), nn.LayerNorm(EMB))
        self.tag = nn.Embedding(n_tag, TAG_D, padding_idx=0)
        self.register_buffer("tags", torch.from_numpy(T))
        self.gap = nn.Embedding(NB_GAP, d_i, padding_idx=0)
        self.att = nn.Sequential(nn.Linear(4 * d_i, 80), nn.ReLU(), nn.Linear(80, 1))
        self.user = nn.Embedding(n_user, USER_D)
        self.lik, self.view = nn.Embedding(n_lik, 8), nn.Embedding(n_view, 8)
        self.hour, self.dow = nn.Embedding(24, 8), nn.Embedding(7, 4)
        self.inh, self.nh = nn.Embedding(2, 8), nn.Embedding(L + 1, 8)
        self.icnt, self.ucnt, self.age = (nn.Embedding(NB_CNT, 8) for _ in range(3))
        d = 3 * d_i + USER_D + 44 + 24 + 3
        self.drop = nn.Dropout(0.2)
        self.cross = nn.ModuleList([nn.Linear(d, d) for _ in range(3)])
        self.mlp = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2))
        self.out = nn.Linear(d + 256, 1)

    def rep(self, ids):
        tg = self.tags[ids]
        tm = (tg > 0).float().unsqueeze(-1)
        tvec = (self.tag(tg) * tm).sum(-2) / tm.sum(-2).clamp(min=1)
        return torch.cat([self.id(ids), self.mm_proj(self.mm(ids)), tvec], -1)

    def forward(self, b):
        q = self.rep(b["item"])
        h = b["hist"]
        m = h > 0
        k = self.rep(h) + self.gap(b["gap"])
        qe = q.unsqueeze(1).expand_as(k)
        s = self.att(torch.cat([qe, k, qe - k, qe * k], -1)).squeeze(-1)
        w = torch.softmax(s.masked_fill(~m, -1e9), 1) * m.any(1, keepdim=True)
        interest = (w.unsqueeze(-1) * k).sum(1)
        in_h = ((h == b["item"].unsqueeze(1)) & m).any(1).long()
        # similarite cosinus candidat <-> historique (embeddings Task 1)
        cs = torch.einsum("bld,bd->bl", self.mmn[h], self.mmn[b["item"]])
        cnt = m.sum(1, keepdim=True).clamp(min=1)
        cmax = cs.masked_fill(~m, -2).max(1, keepdim=True).values * m.any(1, keepdim=True)
        cmean = (cs * m).sum(1, keepdim=True) / cnt
        clast = cs[:, -1:] * m[:, -1:]
        x0 = torch.cat([q, interest, q * interest, self.user(b["user"]),
                        self.lik(b["likes"]), self.view(b["views"]),
                        self.hour(b["hour"]), self.dow(b["dow"]),
                        self.inh(in_h), self.nh(m.sum(1)),
                        self.icnt(b["icnt"]), self.ucnt(b["ucnt"]), self.age(b["age"]),
                        cmax, cmean, clast], -1)
        x0 = self.drop(x0)
        x = x0
        for lin in self.cross:
            x = x0 * lin(x) + x
        return self.out(torch.cat([x, self.mlp(x0)], -1)).squeeze(-1)


KEYS = ["item", "user", "hist", "gap", "hour", "dow", "likes", "views", "icnt", "ucnt", "age"]


def batch(d, idx):
    return {k: torch.from_numpy(d[k][idx]).long() for k in KEYS}


@torch.no_grad()
def predict(model, d, bs=16384):
    model.eval()
    n = len(d["item"])
    out = np.empty(n, np.float32)
    for s in range(0, n, bs):
        sl = slice(s, min(n, s + bs))
        out[sl] = torch.sigmoid(model(batch(d, sl))).numpy()
    return out


# ------------------------------------------------------------------ entrainement
model = Net()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
n = len(tr["item"])
steps = EPOCHS * ((n + BATCH - 1) // BATCH)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
lossf = nn.BCEWithLogitsLoss()

best_auc, best_state, step = 0.0, None, 0


def evaluate(tag):
    global best_auc, best_state
    auc = roc_auc_score(va["y"], predict(model, va))
    flag = ""
    if auc > best_auc:
        best_auc, best_state, flag = auc, copy.deepcopy(model.state_dict()), "  <- meilleur"
    log(f"=== {tag} : AUC valid = {auc:.5f}{flag}")
    model.train()


for ep in range(EPOCHS):
    model.train()
    perm = np.random.permutation(n)
    run = 0.0
    for s in range(0, n, BATCH):
        idx = perm[s:s + BATCH]
        loss = lossf(model(batch(tr, idx)), torch.from_numpy(tr["y"][idx]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item()
        step += 1
        if step % 100 == 0:
            log(f"epoch {ep + 1} step {step} loss {run / 100:.4f}")
            run = 0.0
        if step % EVAL_EVERY == 0:
            evaluate(f"epoch {ep + 1} step {step}")
evaluate("fin d'entrainement")

model.load_state_dict(best_state)
log(f"meilleur AUC valid = {best_auc:.5f}")
pte = predict(model, te)
pd.DataFrame({"ID": np.arange(len(pte)), "Task1&2": pte}).to_csv(OUT, index=False)
log("ecrit", OUT, pte.shape)
