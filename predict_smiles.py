import torch
from torch_geometric.loader import DataLoader
from gin_model import GINERegressor
from mol_to_graph import mol_to_graph

CKPT = "gin_classifier.pt"

def load_model():
    ckpt = torch.load(CKPT, map_location="cpu")
    model = GINERegressor(
        in_dim=ckpt["in_dim"],
        edge_dim=ckpt["edge_dim"],
        hidden=ckpt["hidden"],
        num_layers=ckpt["num_layers"],
        dropout=ckpt.get("dropout", 0.3),
        extra_dim=ckpt.get("extra_dim", 0),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt

def normalize_global_desc(graphs, ckpt):
    gd_mean = ckpt.get("gd_mean")
    gd_std  = ckpt.get("gd_std")
    if gd_mean is None or gd_std is None:
        return graphs
    gd_mean = torch.tensor(gd_mean)
    gd_std  = torch.tensor(gd_std).clamp_min(1e-6)
    for g in graphs:
        if hasattr(g, "global_desc"):
            g.global_desc = (g.global_desc - gd_mean) / gd_std
    return graphs

@torch.no_grad()
def predict(smiles_list):
    graphs = []
    for s in smiles_list:
        g = mol_to_graph(s, label=None)
        if g is not None:
            graphs.append(g)
        else:
            print(f"[warn] bad SMILES skipped: {s}")

    model, ckpt = load_model()
    graphs = normalize_global_desc(graphs, ckpt)

    dl = DataLoader(graphs, batch_size=64, shuffle=False)
    probs_all = []
    for b in dl:
        if ckpt.get("extra_dim", 0) > 0 and hasattr(b, "to_data_list"):
            gd = torch.stack([d.global_desc for d in b.to_data_list()])
            logits = model(b.x, b.edge_index, b.batch, b.edge_attr, gd)
        else:
            logits = model(b.x, b.edge_index, b.batch, b.edge_attr)
        probs = torch.sigmoid(logits).cpu()
        probs_all.append(probs)

    probs = torch.cat(probs_all).numpy().tolist()
    thr = float(ckpt.get("best_threshold", 0.7))
    labels = ["active" if p >= thr else "inactive" for p in probs]
    return probs, labels, thr

if __name__ == "__main__":
    smiles_to_score = []
    probs, labels, thr = predict(smiles_to_score)
    for s, p, lab in zip(smiles_to_score, probs, labels):
        print(f"{s:40s}  P(active)={p:.3f}  → {lab}  (threshold={thr:.2f})")
