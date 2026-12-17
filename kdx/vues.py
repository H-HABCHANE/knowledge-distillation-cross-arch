"""Vues augmentées FIXES du jeu d'entraînement, et cache des sorties du professeur sur ces vues.

Sur CPU, le passage avant du professeur coûte plus cher que l'entraînement de l'étudiant. On tire donc une fois
pour toutes K vues augmentées de chaque image (recadrage + symétrie), on calcule le professeur dessus une seule
fois, et chaque étudiant tire à chaque époque, pour chaque image, une vue au hasard parmi les K.
Tous les étudiants, y compris la référence sans distillation, voient exactement les mêmes vues : la comparaison
reste équitable.

Cibles mises en cache (float16, fichiers .npy lus en mémoire partagée) :
  logits [K,N,10] ; attention normalisée aux résolutions de l'étudiant [K,N,256], [K,N,64], [K,N,16] ;
  carte de l'étage 2 du professeur (32 canaux) moyennée à 8x8, résolution de l'étage 2 de l'étudiant [K,N,32,8,8].
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data

CACHE = Path(__file__).resolve().parent.parent / 'cache'


def tirer_vues(n, K, graine=1234):
    r = np.random.default_rng(graine)
    return dict(dx=r.integers(0, 9, (K, n), dtype=np.uint8), dy=r.integers(0, 9, (K, n), dtype=np.uint8),
                flip=r.random((K, n)) < 0.5)


def appliquer(x_uint8, dx, dy, flip):
    """x_uint8 [B,3,32,32], dx/dy/flip [B] -> images normalisées augmentées (déterministe)."""
    x = data.normaliser(x_uint8)
    n = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    idx = torch.arange(32)
    lig = torch.as_tensor(dy, dtype=torch.long)[:, None] + idx
    col = torch.as_tensor(dx, dtype=torch.long)[:, None] + idx
    out = xp[torch.arange(n)[:, None, None, None], torch.arange(3)[None, :, None, None], lig[:, None, :, None], col[:, None, None, :]]
    f = torch.as_tensor(flip)
    out[f] = out[f].flip(3)
    return out


def cibles_prof(ct, logits):
    """Transforme les sorties du professeur en cibles compactes (mêmes formules que kdx.losses)."""
    att = []
    for f, r in zip(ct, (16, 8, 4)):
        a = F.adaptive_avg_pool2d(f.pow(2).mean(1, keepdim=True), r)
        att.append(F.normalize(a.flatten(1), dim=1))
    fit = F.adaptive_avg_pool2d(ct[1], 8)
    return logits, att, fit


class Cache:
    def __init__(self, dossier=CACHE):
        d = Path(dossier)
        v = np.load(d / 'vues.npz'); self.dx, self.dy, self.flip = v['dx'], v['dy'], v['flip']
        self.K = self.dx.shape[0]
        self.logits = self.att = self.fit = None
        if (d / 'logits.npy').exists():
            self.logits = np.load(d / 'logits.npy', mmap_mode='r')
            self.att = [np.load(d / f'att{r}.npy', mmap_mode='r') for r in (16, 8, 4)]
            self.fit = np.load(d / 'fit8.npy', mmap_mode='r')

    def lot(self, x_uint8, j, k, cibles=True):
        """j : indices d'images, k : indice de vue pour chacune."""
        j, k = np.asarray(j), np.asarray(k)
        xb = appliquer(x_uint8[torch.as_tensor(j)], self.dx[k, j], self.dy[k, j], self.flip[k, j])
        if not cibles or self.logits is None:
            return xb, None
        o = np.argsort(j)  # lecture plus locale dans les fichiers, puis remise dans l'ordre
        inv = np.empty_like(o); inv[o] = np.arange(len(o))
        jj, kk = j[o], k[o]
        t = torch.from_numpy(self.logits[kk, jj].astype(np.float32))[inv]
        att = [torch.from_numpy(a[kk, jj].astype(np.float32))[inv] for a in self.att]
        return xb, (t, att, kk, jj, inv)

    def fit_cible(self, kk, jj, inv):
        return torch.from_numpy(self.fit[kk, jj].astype(np.float32))[inv]
