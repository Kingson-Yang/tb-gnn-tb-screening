from __future__ import annotations
import os, sys
from typing import Optional, Tuple

import pandas as pd
import torch
from mol_to_graph import mol_to_graph

IN_CSV: str = "data.csv"
OUT_PT: str = "molecule_graphs.pt"

SMILES_COL: str    = "PUBCHEM_EXT_DATASOURCE_SMILES"
RAW_LABEL_COL: str = "Average Inhibition"

GROUP_BY_SMILES: bool = True
THRESHOLD: float = 80.0
CLIP_LABEL_RANGE: Optional[Tuple[float, float]] = (0.0, 100.0)
ADD_GLOBAL_DESC: bool = False

if not os.path.exists(IN_CSV):
    print(f"ERROR: '{IN_CSV}' not found.", file=sys.stderr); sys.exit(1)

df = pd.read_csv(IN_CSV)
missing = [c for c in (SMILES_COL, RAW_LABEL_COL) if c not in df.columns]
if missing:
    print(f"ERROR: Missing columns: {missing}", file=sys.stderr); sys.exit(1)

df = df.rename(columns={SMILES_COL: "smiles"})
df["smiles"] = df["smiles"].astype(str).str.strip()
df = df.replace({"smiles": {"nan": None}}).dropna(subset=["smiles"])

before = len(df)
df["raw_label"] = pd.to_numeric(df[RAW_LABEL_COL], errors="coerce")
df = df[df["raw_label"].notna()].copy()
after_numeric = len(df)

if CLIP_LABEL_RANGE is not None:
    lo, hi = CLIP_LABEL_RANGE
    df["raw_label"] = df["raw_label"].clip(lo, hi)

if GROUP_BY_SMILES:
    agg = df.groupby("smiles", as_index=False).agg(
        label_mean=("raw_label", "mean"),
        label_std =("raw_label", "std"),
        n         =("raw_label", "count"),
    )
    agg["label"] = (agg["label_mean"] >= THRESHOLD).astype(float)
    work = agg[["smiles", "label", "n", "label_mean", "label_std"]].copy()
else:
    df = df.drop_duplicates(subset=["smiles"]).reset_index(drop=True)
    df["label"] = (df["raw_label"] >= THRESHOLD).astype(float)
    work = df[["smiles", "label"]].copy()
    work["n"] = 1
    work["label_mean"] = df["raw_label"]
    work["label_std"] = float("nan")

kept = len(work)
pos = int((work["label"] == 1.0).sum()); neg = kept - pos
print(f"Rows with numeric '{RAW_LABEL_COL}': {after_numeric}/{before}")
print(f"Unique molecules kept: {kept} | Active: {pos} | Inactive: {neg} | Pos rate: {pos/max(kept,1):.3f}")

graphs, bad = [], 0
for r in work.itertuples(index=False):
    g = mol_to_graph(getattr(r, "smiles"), label=float(getattr(r, "label")), add_global_desc=ADD_GLOBAL_DESC)
    if g is None: bad += 1; continue
    graphs.append(g)

os.makedirs(os.path.dirname(OUT_PT) or ".", exist_ok=True)
torch.save(graphs, OUT_PT)
print(f"Saved {len(graphs)} graphs -> {OUT_PT} (bad_smiles: {bad})")

if graphs:
    loaded = torch.load(OUT_PT, map_location="cpu")
    print(f"Loaded {len(loaded)} graphs; node dim={loaded[0].x.size(1)} | edge dim={loaded[0].edge_attr.size(1)}")
