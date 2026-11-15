"""Frozen transformer sentence vectors for short clinical strings (reason-code labels, chief complaints).

Each distinct string is encoded once (mean of last-layer token vectors, padding masked) and cached,
so downstream models train on fixed 768-d vectors. This keeps the text encoder out of the
gradient path: with ~800 distinct NHAMCS reason labels, fine-tuning would amount to a free
per-code embedding, which section 3 already tests.
"""
import hashlib
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data' / 'text_cache'
ENCODERS = {
    'clinicalbert': 'emilyalsentzer/Bio_ClinicalBERT',
    'bert': 'bert-base-uncased',          # general-domain control with the same architecture
}


def _key(model_name, texts):
    h = hashlib.sha256(model_name.encode())
    for t in texts:
        h.update(b'\x00' + t.encode())
    return h.hexdigest()[:16]


def device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


@torch.no_grad()
def encode(texts, encoder='clinicalbert', batch_size=128, max_length=32):
    """texts: list[str] -> float32 array [len(texts), hidden]. Cached by encoder + exact text list."""
    from transformers import AutoModel, AutoTokenizer
    model_name = ENCODERS.get(encoder, encoder)
    texts = [str(t) for t in texts]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f'{encoder.replace("/", "_")}_{_key(model_name, texts)}.npy'
    if path.exists():
        return np.load(path)
    tok = AutoTokenizer.from_pretrained(model_name)
    dev = device()
    model = AutoModel.from_pretrained(model_name).to(dev).eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=max_length,
                    return_tensors='pt').to(dev)
        hidden = model(**batch).last_hidden_state
        mask = batch['attention_mask'].unsqueeze(-1).float()
        out.append(((hidden * mask).sum(1) / mask.sum(1)).float().cpu().numpy())
    vectors = np.concatenate(out).astype(np.float32)
    np.save(path, vectors)
    return vectors
