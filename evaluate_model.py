from __future__ import annotations
import numpy as np
import torch
from torch_geometric.loader import DataLoader
import matplotlib.pyplot as plt

from gin_model import GINERegressor

graphs = torch.load("molecule_graphs.pt")
ckpt   = torch.load("gin_classifier.pt", map_location="cpu")

assert graphs, "No graphs. Run data_to_graph.py."
sd         = ckpt["model_state"]
in_dim     = ckpt["in_dim"]
edge_dim   = ckpt.get("edge_dim", 4)
hidden     = ckpt.get("hidden", 256)
num_layers = ckpt.get("num_layers", 5)
dropout    = 0.0
extra_dim  = ckpt.get("extra_dim", 0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GINERegressor(in_dim, edge_dim=edge_dim, hidden=hidden, num_layers=num_layers, dropout=dropout, extra_dim=extra_dim).to(device)
model.load_state_dict(sd); model.eval()

loader = DataLoader(graphs, batch_size=256, shuffle=False)

probs_all, y_all = [], []
with torch.no_grad():
    for b in loader:
        b = b.to(device)
        if extra_dim > 0:
            gd = torch.stack([d.global_desc for d in b.to_data_list()]).to(device)
            logits = model(b.x, b.edge_index, b.batch, b.edge_attr, gd)
        else:
            logits = model(b.x, b.edge_index, b.batch, b.edge_attr)
        probs_all.append(torch.sigmoid(logits).cpu())
        y_all.append(b.y.view(-1).cpu())

probs = torch.cat(probs_all).numpy().ravel()
ytrue = torch.cat(y_all).numpy().ravel()
pred_bin = (probs >= 0.5).astype(float)

acc = float((pred_bin == ytrue).mean())
auroc = float("nan"); auprc = float("nan"); f1 = 0.0
try:
    from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score, precision_recall_curve, roc_curve
    acc   = float(accuracy_score(ytrue, pred_bin))
    auroc = float(roc_auc_score(ytrue, probs)) if len(set(ytrue)) > 1 else float("nan")
    auprc = float(average_precision_score(ytrue, probs))
    f1    = float(f1_score(ytrue, pred_bin))
except Exception as e:
    tp = int(((pred_bin == 1) & (ytrue == 1)).sum())
    fp = int(((pred_bin == 1) & (ytrue == 0)).sum())
    fn = int(((pred_bin == 0) & (ytrue == 1)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)

print(f"ACC={acc:.4f}  AUROC={auroc:.4f}  AUPRC={auprc:.4f}  F1={f1:.4f}")

rng = np.random.default_rng(0)
x = ytrue.astype(float)
x_jitter = x + rng.uniform(-0.07, 0.07, size=x.shape)
plt.figure(figsize=(6,5))
plt.scatter(x_jitter, probs, s=8, alpha=0.35)
plt.axhline(0.5, linestyle="--", color="gray", label="0.5 threshold")
plt.xticks([0,1], ["Inactive (0)", "Active (1)"])
plt.ylim(-0.02, 1.02)
plt.xlabel("Actual")
plt.ylabel("Predicted probability (Active)")
plt.title(f"Predicted vs Actual  |  ACC={acc:.2f}, AUROC={0 if np.isnan(auroc) else auroc:.2f}")
plt.tight_layout(); plt.legend()
plt.savefig("pred_vs_actual.png", dpi=160)
print("Saved -> pred_vs_actual.png")

try:
    from sklearn.metrics import roc_curve, precision_recall_curve
    fpr, tpr, _ = roc_curve(ytrue, probs)
    prec, rec, _ = precision_recall_curve(ytrue, probs)

    plt.figure(figsize=(5,4))
    plt.plot(fpr, tpr)
    plt.plot([0,1],[0,1],'--', alpha=0.5)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC (AUROC={0 if np.isnan(auroc) else auroc:.2f})")
    plt.tight_layout(); plt.savefig("roc_curve.png", dpi=160)
    print("Saved -> roc_curve.png")

    plt.figure(figsize=(5,4))
    plt.plot(rec, prec)
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"Precision-Recall (AUPRC={0 if np.isnan(auprc) else auprc:.2f})")
    plt.tight_layout(); plt.savefig("pr_curve.png", dpi=160)
    print("Saved -> pr_curve.png")
except Exception:
    pass
