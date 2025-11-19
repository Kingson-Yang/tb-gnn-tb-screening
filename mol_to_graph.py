from __future__ import annotations

from typing import Iterable, List, Optional

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
import torch
from torch_geometric.data import Data


def atom_features(atom: Chem.Atom) -> List[float]:
    """
    Returns a numeric feature vector for an RDKit Atom.
    Length = 8 (keep in sync with your model's in_dim).
    """
    return [
        int(atom.GetAtomicNum()),
        int(atom.GetDegree()),
        int(atom.GetFormalCharge()),
        int(atom.GetTotalNumHs()),
        int(atom.GetHybridization()),
        int(atom.GetIsAromatic()),
        int(atom.IsInRing()),
        int(atom.GetChiralTag()),
    ]


def bond_features(bond: Chem.Bond) -> List[float]:
    """
    Returns a numeric feature vector for an RDKit Bond.
    Length = 4 (keep in sync with GINE edge_dim=4).
    """
    return [
        float(bond.GetBondTypeAsDouble()),
        int(bond.GetIsConjugated()),
        int(bond.IsInRing()),
        int(bond.GetStereo()),
    ]


def global_descriptors(mol: Chem.Mol) -> torch.Tensor:
    """
    Simple per-graph RDKit descriptors you can concatenate later
    (only used if you ask for them in mol_to_graph).
    """
    d = [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        rdMolDescriptors.CalcTPSA(mol),
        rdMolDescriptors.CalcNumHBD(mol),
        rdMolDescriptors.CalcNumHBA(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol),
    ]
    return torch.tensor(d, dtype=torch.float)


def mol_to_graph(
    smiles: str,
    label: Optional[float] = None,
    add_global_desc: bool = False,
) -> Optional[Data]:
    """
    Convert a SMILES string to a PyTorch Geometric Data object.

    Returns:
        Data with fields:
          - x:         [num_nodes, 8] float
          - edge_index:[2, 2*num_bonds] long (bidirectional)
          - edge_attr: [2*num_bonds, 4] float (kept even if using GIN)
          - y:         [1] float (optional)
          - smiles:    original SMILES string
          - global_desc: [6] float (optional, if add_global_desc=True)
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Node features
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)

    ei, ea = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = bond_features(b)
        ei.append([i, j]); ea.append(bf)
        ei.append([j, i]); ea.append(bf)

    if ei:
        edge_index = torch.tensor(ei, dtype=torch.long).t().contiguous()
        edge_attr  = torch.tensor(ea, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr  = torch.empty((0, 4), dtype=torch.float)

    y = None
    if label is not None:
        try:
            y = torch.tensor([float(label)], dtype=torch.float)
        except (TypeError, ValueError):
            y = None

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    data.smiles = smiles

    if add_global_desc:
        data.global_desc = global_descriptors(mol)  # shape [6]

    return data

def build_graphs(
    smiles_list: Iterable[str],
    labels: Optional[Iterable[Optional[float]]] = None,
    add_global_desc: bool = False,
) -> List[Data]:
    """
    Convert an iterable of SMILES (and optional labels) into a list[Data].
    Skips invalid SMILES gracefully.
    """
    if labels is None:
        labels = [None] * len(list(smiles_list))

    graphs: List[Data] = []
    for s, y in zip(smiles_list, labels):
        g = mol_to_graph(str(s).strip(), label=y, add_global_desc=add_global_desc)
        if g is not None:
            graphs.append(g)
    return graphs


__all__ = ["mol_to_graph", "build_graphs", "atom_features", "bond_features"]
