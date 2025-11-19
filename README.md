# TB-GNN: Predicting Anti-Tuberculosis Compound Activity Using Graph Neural Networks

This repository implements a full machine-learning pipeline for predicting whether chemical compounds are **active** or **inactive** against *Mycobacterium tuberculosis*, using only their molecular structure (SMILES).

The system includes:

* Data preprocessing
* Molecular graph generation (RDKit → PyTorch Geometric)
* A GIN/GINE Graph Neural Network classifier
* Model training with early stopping
* Evaluation and metric plots
* A Python prediction interface
* A Streamlit web application for interactive compound screening

---

## Project Structure

```
├── data.csv                 # Raw assay data
├── mol_to_graph.py          # SMILES → RDKit molecule → PyTorch Geometric graph
├── data_to_graph.py         # Preprocess dataset, save molecule_graphs.pt
├── gin_model.py             # GNN model (GINERegressor)
├── train.py                 # Training script, saves gin_classifier.pt
├── evaluate_model.py        # Evaluation (AUROC, AUPRC, Accuracy, F1)
├── predict_smiles.py        # Predict P(active) from SMILES strings
├── app.py                   # Streamlit UI for interactive prediction
└── molecule_graphs.pt       # Processed dataset (generated after preprocessing)
```

---

## 1. Environment Setup

Use `conda` for RDKit and PyTorch Geometric compatibility:

```bash
conda create -n tb-gnn python=3.11 -y
conda activate tb-gnn
```

Install RDKit:

```bash
conda install -c conda-forge rdkit -y
```

Install PyTorch:

```bash
pip install torch torchvision torchaudio
```

Install PyTorch Geometric:

```bash
pip install torch-geometric torch-scatter torch-sparse torch-cluster torch-spline-conv -f \
https://data.pyg.org/whl/torch-$(python -c "import torch; \
print(torch.__version__.split('+')[0])").html
```

Install additional required libraries:

```bash
pip install pandas scikit-learn matplotlib streamlit
```

---

## 2. Data Preparation

Ensure `data.csv` is in your project directory.

Run:

```bash
python data_to_graph.py
```

This script will:

* Load the dataset
* Extract SMILES and inhibition values
* Convert molecules into graph objects
* Generate binary labels using *Average Inhibition*
* Save the dataset to:

```
molecule_graphs.pt
```

---

## 3. Training the GNN Classifier

Start training using:

```bash
python train.py
```

This will:

* Load `molecule_graphs.pt`
* Perform a train/validation/test split
* Train a GINE-based classifier
* Early stop on validation AUROC
* Determine best classification threshold
* Save the full model checkpoint to:

```
gin_classifier.pt
```

Example output:

```
Early stop at epoch 103 (best val 0.40)
Test metrics: AUROC=0.63 AUPRC=0.42 ACC=0.53 F1=0.44
Saved model to gin_classifier.pt
```

---

## 4. Model Evaluation

Generate classification metrics and plots:

```bash
python evaluate_model.py
```

This will output:

* ROC curve (`roc_curve.png`)
* Precision–Recall curve (`pr_curve.png`)
* Test metrics printed in terminal

---

## 5. Predicting Activity for New SMILES

You can programmatically score custom SMILES using:

```python
from predict_smiles import predict

smiles = [
    "CCO",
    "CC(=O)OC1=CC=CC=C1C(=O)O",
]

probs, labels, threshold = predict(smiles)

for s, p, lab in zip(smiles, probs, labels):
    print(f"{s:40s}  P(active)={p:.3f}  → {lab}")
```

This returns:

* Predicted probability of activity
* Classification label (active/inactive)
* Threshold used to determine the label

---

## 6. Streamlit Web Application

For an interactive web interface:

```bash
streamlit run app.py
```

Or explicitly:

```bash
python -m streamlit run app.py
```

Features:

* Paste multiple SMILES
* Upload `.txt` / `.csv` files
* Clipboard paste handling
* Adjustable probability threshold
* View results in a table
* Export predictions

Opens at:

```
http://localhost:8501
```

---

## 7. Example Test SMILES

To test end-to-end prediction:

**More drug-like (often predicted active-like):**

```
CC(=O)OC1=CC=CC=C1C(=O)O
Cn1cnc2n(C)c(=O)n(C)c(=O)c12
CCN(CC)CCOC(=O)C1=CC=CC=C1N
```

**Simpler molecules (often predicted inactive-like):**

```
CCO
C
c1ccccc1
```

*(Note: test molecules only—these are not true TB actives/inactives.)*

---

## 8. Summary

This repository provides a full, reproducible cheminformatics GNN pipeline:

1. SMILES → graph conversion
2. GNN training
3. Model evaluation
4. Activity prediction
5. Interactive Web UI

It can assist in prioritizing compounds for TB drug discovery.

---
