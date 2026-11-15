"""Section 5 models: reason codes represented by frozen language-model vectors of their official text.

Input `rfv` has shape [B, slots, 5]: channels 0-3 are the hierarchical vocabulary indices from
deep_models.RFVVocab (module, group, broad, full), channel 4 indexes a row of a fixed text table
(row 0 = empty slot). The text table holds one standardised 768-d vector per reason label.
Because every labelled code has text, a code never seen in training still gets a meaningful vector
instead of UNK, which is the case where a pretrained encoder could help most.
"""
import numpy as np
import torch
from torch import nn
from .deep_models import TriageNet, LEVELS, PAD

TEXT_CHANNEL = len(LEVELS)


class TextTriageNet(TriageNet):
    """mode: 'text' (projected text vector only) or 'text+hier' (text projection + hierarchical embedding)."""
    def __init__(self, d_dense, sizes, text_table, emb_dim=16, mode='text', dropout=.15):
        super().__init__(d_dense, sizes, emb_dim, hierarchical=True, factorized=False, dropout=dropout)
        self.mode = mode
        if mode == 'text':
            self.emb = nn.ModuleList()      # no learned per-code embeddings
            self.level_index = []
        self.register_buffer('text_table', torch.tensor(text_table, dtype=torch.float32))
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(text_table.shape[1], emb_dim))

    def code_vectors(self, rfv):
        text_idx = rfv[..., TEXT_CHANNEL]
        vec = self.proj(self.text_table[text_idx]) * (text_idx != PAD).float().unsqueeze(-1)
        if self.mode == 'text+hier':
            vec = vec + super().code_vectors(rfv)
        return vec


def build_text_table(codes, labels, encode_fn):
    """codes: iterable of int reason codes with labels -> (index map code->row, table [n+2, d]).

    Row 0 = PAD (zeros), row 1 = code without a label (zeros after standardisation = mean vector).
    Vectors are standardised per dimension across all labelled codes; this uses only the
    code book, never outcomes.
    """
    codes = sorted(int(c) for c in codes if int(c) in labels)
    raw = encode_fn([labels[c] for c in codes])
    z = (raw - raw.mean(0)) / (raw.std(0) + 1e-6)
    table = np.zeros((len(codes) + 2, raw.shape[1]), dtype=np.float32)
    table[2:] = z
    return {c: i + 2 for i, c in enumerate(codes)}, table


def text_indices(codes, index):
    """codes: int array [n, slots] -> int64 array [n, slots] of text-table rows."""
    return np.vectorize(lambda c: PAD if c <= 0 else index.get(int(c), 1))(codes).astype(np.int64)
