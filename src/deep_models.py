"""Neural models for section 3: hierarchical reason-for-visit embeddings and a factorised output head.

Reason codes are 5-digit NHAMCS RFV codes (e.g. 15250). Each code is represented by the sum of
embeddings for four levels of its hierarchy: module (1 digit), group (2), broad code (4), full code (5).
Rare full codes fall back to UNK but keep their prefix embeddings, so a rarely seen complaint still
inherits what the model learned about its body system.
"""
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

LEVELS = {'module': 10000, 'group': 1000, 'broad': 10, 'full': 1}
MIN_COUNT = {'module': 1, 'group': 1, 'broad': 5, 'full': 10}
SLOTS = ['RFV1', 'RFV2', 'RFV3', 'RFV4', 'RFV5']
PAD, UNK = 0, 1


class RFVVocab:
    """Per-level vocabularies fitted on training codes only. Index 0 = empty slot, 1 = unseen/rare."""
    def fit(self, codes):
        flat = codes[codes > 0]
        self.maps = {}
        for level, div in LEVELS.items():
            counts = pd.Series(flat // div).value_counts()
            keep = np.sort(counts[counts >= MIN_COUNT[level]].index.to_numpy())
            self.maps[level] = {int(c): i + 2 for i, c in enumerate(keep)}
        return self

    def sizes(self):
        return {level: len(m) + 2 for level, m in self.maps.items()}

    def transform(self, codes):
        """codes: int array [n, slots] -> int64 array [n, slots, levels]."""
        out = np.zeros(codes.shape + (len(LEVELS),), dtype=np.int64)
        for j, (level, div) in enumerate(LEVELS.items()):
            lookup = self.maps[level]
            prefix = codes // div
            out[..., j] = np.vectorize(lambda c, p: PAD if c <= 0 else lookup.get(int(p), UNK))(codes, prefix)
        return out


class TriageNet(nn.Module):
    def __init__(self, d_dense, sizes, emb_dim=16, hierarchical=True, factorized=False, dropout=.15):
        super().__init__()
        self.hierarchical, self.factorized = hierarchical, factorized
        levels = list(LEVELS) if hierarchical else ['full']
        self.level_index = [list(LEVELS).index(l) for l in levels]
        self.emb = nn.ModuleList([nn.Embedding(sizes[l], emb_dim, padding_idx=PAD) for l in levels])
        self.trunk = nn.Sequential(nn.Linear(d_dense + 2 * emb_dim, 64), nn.ReLU(), nn.Dropout(dropout),
                                   nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout))
        if factorized:
            self.admit = nn.Linear(32, 1)   # leaves the ED for a bed or another hospital
            self.where = nn.Linear(32, 3)   # critical care / other inpatient / transfer, given admitted
        else:
            self.head = nn.Linear(32, 4)

    def code_vectors(self, rfv):
        """rfv: [B, slots, levels] -> [B, slots, emb_dim] (sum over hierarchy levels)."""
        return sum(e(rfv[..., j]) for e, j in zip(self.emb, self.level_index))

    def forward(self, dense, rfv):
        vec = self.code_vectors(rfv)
        present = (rfv[..., 0] != PAD).float().unsqueeze(-1)          # [B, slots, 1]
        first = vec[:, 0]
        rest = (vec[:, 1:] * present[:, 1:]).sum(1) / present[:, 1:].sum(1).clamp(min=1)
        h = self.trunk(torch.cat([dense, first, rest], dim=1))
        if not self.factorized:
            return F.log_softmax(self.head(h), dim=1)
        a = self.admit(h)
        log_admit, log_home = F.logsigmoid(a), F.logsigmoid(-a)
        log_where = F.log_softmax(self.where(h), dim=1) + log_admit
        return torch.cat([log_home, log_where[:, :1], log_where[:, 1:2], log_where[:, 2:3]], dim=1)


def loss_fn(kind, class_weights=None, gamma=2.0):
    """All losses take log-probabilities [B, 4] and integer labels."""
    if kind == 'ce':
        return lambda logp, y: F.nll_loss(logp, y)
    if kind == 'weighted':
        w = torch.tensor(class_weights, dtype=torch.float32)
        return lambda logp, y: F.nll_loss(logp, y, weight=w)
    if kind == 'focal':
        def focal(logp, y):
            lp = logp.gather(1, y[:, None]).squeeze(1)
            return (-(1 - lp.exp()) ** gamma * lp).mean()
        return focal
    raise ValueError(kind)


def train(model, loss, dense, rfv, y, dense_v, rfv_v, y_v, seed, max_epochs=80, patience=10):
    """Adam, batch 256; early stopping on unweighted validation NLL for every loss (common criterion)."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    data = torch.utils.data.TensorDataset(torch.tensor(dense), torch.tensor(rfv), torch.tensor(y, dtype=torch.long))
    loader = torch.utils.data.DataLoader(data, batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(seed))
    dv, rv, yv = torch.tensor(dense_v), torch.tensor(rfv_v), torch.tensor(y_v, dtype=torch.long)
    best, stale, history, state, chosen = float('inf'), 0, [], None, 0
    for epoch in range(max_epochs):
        model.train(); total = 0.0
        for xb, rb, yb in loader:
            opt.zero_grad(); value = loss(model(xb, rb), yb); value.backward(); opt.step()
            total += value.item() * len(yb)
        model.eval()
        with torch.no_grad():
            val = F.nll_loss(model(dv, rv), yv).item()
        history.append({'epoch': epoch + 1, 'train_loss': total / len(y), 'validation_nll': val})
        if val < best - 1e-5:
            best, stale, state, chosen = val, 0, copy.deepcopy(model.state_dict()), epoch + 1
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(state); model.eval()
    return chosen, history
