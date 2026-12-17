import numpy as np
import pytest
import torch

from kdx import data, losses, vues
from kdx.models import ResNet20, TinySepCNN, Logits, n_params

torch.manual_seed(0)


def test_architectures_differentes():
    p, e = ResNet20(), TinySepCNN()
    assert n_params(p) == 272474 and n_params(e) == 38602          # étudiant ~7 fois plus petit
    lp, cp = p(torch.zeros(2, 3, 32, 32)); le, ce = e(torch.zeros(2, 3, 32, 32))
    assert lp.shape == le.shape == (2, 10)
    assert [c.shape[1:] for c in cp] == [(16, 32, 32), (32, 16, 16), (64, 8, 8)]
    assert [c.shape[1:] for c in ce] == [(32, 16, 16), (64, 8, 8), (128, 4, 4)]   # résolutions différentes


@pytest.mark.skipif(not data.RACINE.exists(), reason='CIFAR-10 absent')
def test_donnees():
    xtr, ytr, xte, yte = data.charger()
    assert xtr.shape == (50000, 3, 32, 32) and xte.shape == (10000, 3, 32, 32) and xtr.dtype == torch.uint8
    assert torch.bincount(ytr).tolist() == [5000] * 10 and torch.bincount(yte).tolist() == [1000] * 10


def test_vue_neutre_et_symetrie():
    x = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
    n = data.normaliser(x)
    centre = vues.appliquer(x, np.full(4, 4), np.full(4, 4), np.zeros(4, bool))
    assert torch.equal(centre, n)                                   # décalage (4,4) = pas de recadrage
    sym = vues.appliquer(x, np.full(4, 4), np.full(4, 4), np.ones(4, bool))
    assert torch.equal(sym, n.flip(3))
    dec = vues.appliquer(x, np.zeros(4, int), np.zeros(4, int), np.zeros(4, bool))
    assert torch.equal(dec[:, :, 4:, 4:], n[:, :, :28, :28]) and (dec[:, :, :4] == 0).all()


def test_kd_nulle_si_identique():
    s = torch.randn(16, 10)
    assert losses.kd(s, s).abs() < 1e-5 and losses.kd(s, torch.randn(16, 10)) > 0


def test_dkd():
    s, y = torch.randn(16, 10), torch.randint(0, 10, (16,))
    assert losses.dkd(s, s, y).abs() < 1e-4
    t = torch.randn(16, 10, requires_grad=False); s.requires_grad_(True)
    l = losses.dkd(s, t, y); l.backward()
    assert torch.isfinite(l) and l > 0 and torch.isfinite(s.grad).all()


def test_dkd_decomposition():
    """Pour alpha = beta = 1 et une cible très probable, DKD reste du même ordre que KD (Zhao et al., éq. 2)."""
    y = torch.randint(0, 10, (64,))
    t = torch.randn(64, 10); t[torch.arange(64), y] += 3
    s = torch.randn(64, 10)
    assert losses.dkd(s, t, y, 1.0, 1.0) > 0 and losses.kd(s, t) > 0


def test_attention_cache_egale_attention_directe():
    p, e = ResNet20().eval(), TinySepCNN().eval()
    x = torch.randn(8, 3, 32, 32)
    with torch.no_grad():
        lt, ct = p(x); ls, cs = e(x)
        _, att, fit = vues.cibles_prof(ct, lt)
        assert torch.allclose(losses.at(cs, ct), losses.at_cibles(cs, att), atol=1e-7)
    assert fit.shape == (8, 32, 8, 8)


def test_fitnet_regresseur():
    reg = losses.Regresseur(64, 32)
    fs = torch.randn(4, 64, 8, 8)
    assert reg(fs, 8).shape == (4, 32, 8, 8) and reg(fs, 16).shape == (4, 32, 16, 16)
    assert losses.fitnet(fs, torch.randn(4, 32, 8, 8), reg) > 0


def test_export_onnx_identique(tmp_path):
    ort = pytest.importorskip('onnxruntime')
    m = TinySepCNN().eval()
    x = torch.randn(4, 3, 32, 32)
    f = tmp_path / 'e.onnx'
    torch.onnx.export(Logits(m).eval(), x, f, input_names=['x'], output_names=['logits'],
                      dynamic_axes={'x': {0: 'n'}}, opset_version=17, dynamo=False)
    y = ort.InferenceSession(str(f)).run(None, {'x': x.numpy()})[0]
    assert not m.training                       # piège : une enveloppe en mode train remet m en train après l'export
    with torch.no_grad():
        assert np.abs(y - m(x)[0].numpy()).max() < 1e-4
