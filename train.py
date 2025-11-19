# train.py  (classification)
from __future__ import annotations
import random, math
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from gin_model import GINERegressor

graphs = torch.load("molecule_graphs.pt")
assert graphs and graphs[0].y is not None, "Run data_to_graph.py first."

in_dim = graphs[0].x.size(1)
edge_dim = graphs[0].edge_attr.size(1) if graphs[0].edge_attr is not None else 4
HAS_GLOBAL_DESC = hasattr(graphs[0], "global_desc")
extra_dim = graphs[0].global_desc.numel() if HAS_GLOBAL_DESC else 0
print(f"Loaded {len(graphs)} graphs | node={in_dim} | edge={edge_dim} | extra={extra_dim}")

def scaffold_of(smiles: str) -> str:
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: return ""
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), isomericSmiles=True)
    except Exception:
        return ""

by_scaf = {}
have_smiles = all(hasattr(g, "smiles") for g in graphs)
if have_smiles:
    for i, g in enumerate(graphs):
        scaf = scaffold_of(getattr(g, "smiles"))
        by_scaf.setdefault(scaf, []).append(i)

def scaffold_split(indices_by_bucket, ratios=(0.8, 0.1, 0.1), seed=42):
    rng = random.Random(seed)
    buckets = list(indices_by_bucket.values())
    rng.shuffle(buckets)
    N = sum(len(b) for b in buckets)
    n_tr, n_va = int(ratios[0]*N), int(ratios[1]*N)
    tr, va, te, count = [], [], [], 0
    for b in buckets:
        if count < n_tr: tr += b
        elif count < n_tr + n_va: va += b
        else: te += b
        count += len(b)
    return tr, va, te

if have_smiles and len(by_scaf) > 0:
    train_idx, val_idx, test_idx = scaffold_split(by_scaf)
else:
    # stratified random by label
    ys = [float(g.y.item()) for g in graphs]
    idx0 = [i for i, y in enumerate(ys) if y < 0.5]
    idx1 = [i for i, y in enumerate(ys) if y >= 0.5]
    rng = random.Random(42); rng.shuffle(idx0); rng.shuffle(idx1)
    def split_class(idxs):
        n = len(idxs); nt = int(0.1*n); nv = int(0.1*n)
        return idxs[nv+nt:], idxs[:nv], idxs[nv:nv+nt]
    tr0, va0, te0 = split_class(idx0)
    tr1, va1, te1 = split_class(idx1)
    train_idx = tr0 + tr1; rng.shuffle(train_idx)
    val_idx   = va0 + va1; rng.shuffle(val_idx)
    test_idx  = te0 + te1; rng.shuffle(test_idx)

train_graphs = [graphs[i] for i in train_idx]
val_graphs   = [graphs[i] for i in val_idx]
test_graphs  = [graphs[i] for i in test_idx]
print(f"Split -> train {len(train_graphs)}, val {len(val_graphs)}, test {len(test_graphs)}")

dl_tr = DataLoader(train_graphs, batch_size=128, shuffle=True)
dl_va = DataLoader(val_graphs, batch_size=256, shuffle=False)
dl_te = DataLoader(test_graphs, batch_size=256, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GINERegressor(
    in_dim=in_dim,
    edge_dim=edge_dim,
    hidden=256,
    num_layers=5,
    dropout=0.35,
    extra_dim=(extra_dim if HAS_GLOBAL_DESC else 0),
).to(device)

n_pos = sum(1 for g in train_graphs if g.y.item() >= 0.5)
n_neg = len(train_graphs) - n_pos
pos_weight = torch.tensor([max(n_neg / max(n_pos, 1), 1.0)], device=device)
loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=10)

@torch.no_grad()
def eval_epoch(loader):
    model.eval()
    total, N = 0.0, 0
    probs_all, y_all = [], []
    for b in loader:
        b = b.to(device)
        if HAS_GLOBAL_DESC:
            gd = torch.stack([d.global_desc for d in b.to_data_list()]).to(device)
            logits = model(b.x, b.edge_index, b.batch, b.edge_attr, gd)
        else:
            logits = model(b.x, b.edge_index, b.batch, b.edge_attr)
        y = b.y.view_as(logits).float()
        loss = loss_fn(logits, y)
        probs = torch.sigmoid(logits)
        total += loss.item()*y.size(0); N += y.size(0)
        probs_all.append(probs.cpu()); y_all.append(y.cpu())
    loss = total/max(N,1)
    probs = torch.cat(probs_all).numpy()
    ytrue = torch.cat(y_all).numpy()
    # metrics
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
        auroc = float(roc_auc_score(ytrue, probs)) if len(set(ytrue.ravel())) > 1 else float("nan")
        auprc = float(average_precision_score(ytrue, probs))
        acc   = float(accuracy_score(ytrue, (probs >= 0.5).astype(float)))
    except Exception:
        import numpy as np
        pred_bin = (probs >= 0.5).astype(float)
        acc = float((pred_bin == ytrue).mean())
        auroc = float("nan"); auprc = float("nan")
    return {"loss": loss, "acc": acc, "auroc": auroc, "auprc": auprc}

def train_epoch(loader):
    model.train()
    total, N = 0.0, 0
    for b in loader:
        b = b.to(device)
        if HAS_GLOBAL_DESC:
            gd = torch.stack([d.global_desc for d in b.to_data_list()]).to(device)
            logits = model(b.x, b.edge_index, b.batch, b.edge_attr, gd)
        else:
            logits = model(b.x, b.edge_index, b.batch, b.edge_attr)
        y = b.y.view_as(logits).float()
        loss = loss_fn(logits, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        total += loss.item()*y.size(0); N += y.size(0)
    return total/max(N,1)

best_metric, best_state, bad, patience = -1.0, None, 0, 40
for ep in range(1, 401):
    tr_loss = train_epoch(dl_tr)
    val = eval_epoch(dl_va)
    sched.step(val["auroc"] if not math.isnan(val["auroc"]) else val["acc"])
    improved = (val["auroc"] > best_metric + 1e-5) if not math.isnan(val["auroc"]) else (val["acc"] > best_metric + 1e-5)
    if improved:
        best_metric = val["auroc"] if not math.isnan(val["auroc"]) else val["acc"]
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        bad = 0
    else:
        bad += 1
    if ep % 10 == 0 or ep == 1:
        print(f"epoch {ep:03d} | tr_loss {tr_loss:.4f} | va_loss {val['loss']:.4f} | va_acc {val['acc']:.3f} | va_auroc {val['auroc']:.3f} | lr {opt.param_groups[0]['lr']:.2e}")
    if bad >= patience:
        print(f"Early stop at epoch {ep} (best metric={best_metric:.4f})"); break

if best_state: model.load_state_dict(best_state)

test = eval_epoch(dl_te)
print(f"TEST -> acc {test['acc']:.3f} | auroc {test['auroc']:.3f} | auprc {test['auprc']:.3f}")

ckpt = {
    "model_state": model.state_dict(),
    "arch": "GINERegressor",
    "task": "binary_classification",
    "in_dim": in_dim, "edge_dim": edge_dim,
    "hidden": 256, "num_layers": 5, "dropout": 0.35,
    "extra_dim": (extra_dim if HAS_GLOBAL_DESC else 0),
    "pos_weight": float(pos_weight.item()),
}
torch.save(ckpt, "gin_classifier.pt")
print("Saved -> gin_classifier.pt")
