# gin_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool, BatchNorm

def mlp(in_dim, out_dim, hidden=256):
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )

class GINERegressor(nn.Module):
    def __init__(self, in_dim, edge_dim=4, hidden=256, num_layers=5, dropout=0.35, extra_dim=0):
        super().__init__()
        self.dropout = dropout
        self.extra_dim = extra_dim

        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        # first layer
        self.convs.append(GINEConv(mlp(in_dim, hidden), edge_dim=edge_dim))
        self.bns.append(BatchNorm(hidden))

        for _ in range(num_layers - 1):
            self.convs.append(GINEConv(mlp(hidden, hidden), edge_dim=edge_dim))
            self.bns.append(BatchNorm(hidden))

        head_in = hidden + (extra_dim if extra_dim > 0 else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x, edge_index, batch, edge_attr=None, global_desc=None):
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = conv(h, edge_index, edge_attr)
            h = bn(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        g = global_add_pool(h, batch)

        if global_desc is not None:
            if global_desc.dim() == 1:
                global_desc = global_desc.unsqueeze(0)
            g = torch.cat([g, global_desc], dim=-1)

        logits = self.head(g).squeeze(-1)
        return logits
