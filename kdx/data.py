"""CIFAR-10 lu depuis la version *binaire* officielle (pas de pickle : aucun code exécuté au chargement).

Format : chaque enregistrement = 1 octet d'étiquette + 3072 octets (R, G, B en 32x32).
Les images restent en uint8 en mémoire ; normalisation et augmentation sont faites par lot, en PyTorch.
"""
from pathlib import Path

import numpy as np
import torch

RACINE = Path(__file__).resolve().parent.parent / 'data' / 'raw' / 'cifar-10-batches-bin'
MOY = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def _lire(fichiers):
    brut = np.concatenate([np.fromfile(f, dtype=np.uint8) for f in fichiers]).reshape(-1, 3073)
    return torch.from_numpy(brut[:, 1:].reshape(-1, 3, 32, 32).copy()), torch.from_numpy(brut[:, 0].astype(np.int64))


def charger(racine=RACINE):
    """Renvoie (x_train uint8 [50000,3,32,32], y_train, x_test uint8 [10000,3,32,32], y_test)."""
    racine = Path(racine)
    xtr, ytr = _lire([racine / f'data_batch_{i}.bin' for i in range(1, 6)])
    xte, yte = _lire([racine / 'test_batch.bin'])
    return xtr, ytr, xte, yte


def normaliser(x_uint8):
    return (x_uint8.float() / 255.0 - MOY) / STD


def augmenter(x, g):
    """Recadrage aléatoire (marge 4, remplissage nul) + symétrie horizontale, vectorisés sur le lot."""
    n = x.shape[0]
    xp = torch.nn.functional.pad(x, (4, 4, 4, 4))
    dx = torch.randint(0, 9, (n,), generator=g)
    dy = torch.randint(0, 9, (n,), generator=g)
    idx = torch.arange(32)
    lignes = (dy[:, None] + idx[None, :])            # n x 32
    cols = (dx[:, None] + idx[None, :])
    out = xp[torch.arange(n)[:, None, None, None], torch.arange(3)[None, :, None, None],
             lignes[:, None, :, None], cols[:, None, None, :]]
    flip = torch.rand(n, generator=g) < 0.5
    out[flip] = out[flip].flip(3)
    return out


def lots(x, y, taille, g=None, melanger=False, augm=False):
    n = x.shape[0]
    ordre = torch.randperm(n, generator=g) if melanger else torch.arange(n)
    for i in range(0, n, taille):
        j = ordre[i:i + taille]
        xb = normaliser(x[j])
        if augm:
            xb = augmenter(xb, g)
        yield xb, y[j]
