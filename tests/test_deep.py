import inspect
import numpy as np
import torch
from src import deep_eval
from src.deep_models import RFVVocab, TriageNet, loss_fn, PAD, UNK


def test_vocab_falls_back_to_prefix_for_rare_codes():
    train = np.array([[15250, 15300, 0]] * 12 + [[15251, 0, 0]])
    v = RFVVocab().fit(train)
    idx = v.transform(np.array([[15251, 0, 99999]]))
    assert idx[0, 0, 3] == UNK                       # rare full code -> UNK
    assert idx[0, 0, 2] == v.maps['broad'][1525]     # but shares the broad-code embedding
    assert (idx[0, 1] == PAD).all()                  # empty slot
    assert idx[0, 2, 0] == UNK                       # unseen module


def test_factorized_head_returns_valid_distribution():
    torch.manual_seed(0)
    v = RFVVocab().fit(np.array([[15250, 0, 0, 0, 0]] * 20))
    net = TriageNet(3, v.sizes(), emb_dim=4, factorized=True)
    logp = net(torch.randn(5, 3), torch.tensor(v.transform(np.array([[15250, 0, 0, 0, 0]] * 5))))
    assert torch.allclose(logp.exp().sum(1), torch.ones(5), atol=1e-5)


def test_focal_reduces_to_ce_when_gamma_zero():
    logp = torch.log_softmax(torch.randn(8, 4), 1); y = torch.randint(0, 4, (8,))
    assert torch.isclose(loss_fn('focal', gamma=0.0)(logp, y), loss_fn('ce')(logp, y))


def test_deep_eval_never_reads_test_year():
    assert '2022.csv' not in inspect.getsource(deep_eval)
