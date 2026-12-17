"""Pertes de distillation. Hyperparamètres repris des articles / de mdistiller, NON réglés sur le jeu de test.

- KD     : Hinton et al., 2015 — KL entre sorties adoucies (T = 4).
- FitNets: Romero et al., 2015 — régression d'une carte intermédiaire de l'étudiant vers celle du professeur
           (convolution 1x1 + BN + ReLU, puis interpolation à la résolution du professeur, MSE).
- AT     : Zagoruyko & Komodakis, 2017 — cartes d'attention spatiales (moyenne des carrés sur les canaux,
           normalisées L2), comparées sur les 3 étages. Les cartes du professeur sont ramenées à la résolution
           de l'étudiant par moyenne (on ne fabrique pas de détail par interpolation).
- DKD    : Zhao et al., CVPR 2022 — KD découplée en partie « classe cible » (TCKD) et « non-cibles » (NCKD).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def kd(s, t, T=4.0):
    return F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1), reduction='batchmean') * T * T


class Regresseur(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())

    def forward(self, x, taille):
        h = self.f(x)
        return h if h.shape[-1] == taille else F.interpolate(h, size=(taille, taille), mode='bilinear', align_corners=False)


def fitnet(fs, ft, reg):
    return F.mse_loss(reg(fs, ft.shape[-1]), ft)


def at(cartes_s, cartes_t):
    tot = 0.0
    for fs, ft in zip(cartes_s, cartes_t):
        a_t = ft.pow(2).mean(1, keepdim=True)
        if a_t.shape[-1] != fs.shape[-1]:
            a_t = F.adaptive_avg_pool2d(a_t, fs.shape[-1])
        a_t = F.normalize(a_t.flatten(1), dim=1)
        a_s = F.normalize(fs.pow(2).mean(1).flatten(1), dim=1)
        tot = tot + (a_s - a_t).pow(2).mean()
    return tot


def dkd(s, t, y, alpha=1.0, beta=8.0, T=4.0):
    masque_c = F.one_hot(y, s.shape[1]).bool()
    ps, pt = F.softmax(s / T, 1), F.softmax(t / T, 1)
    # TCKD : distribution binaire (classe cible, autres)
    bs = torch.stack([(ps * masque_c).sum(1), (ps * ~masque_c).sum(1)], 1).clamp_min(1e-8)
    bt = torch.stack([(pt * masque_c).sum(1), (pt * ~masque_c).sum(1)], 1).clamp_min(1e-8)
    tckd = (bt * (bt.log() - bs.log())).sum(1).mean() * T * T
    # NCKD : distribution sur les seules classes non-cibles (cible masquée par -1000)
    ls = F.log_softmax(s / T - 1000.0 * masque_c, 1)
    pt2 = F.softmax(t / T - 1000.0 * masque_c, 1)
    nckd = F.kl_div(ls, pt2, reduction='batchmean') * T * T
    return alpha * tckd + beta * nckd


def at_cibles(cartes_s, att_t):
    """Même perte que at(), avec les cartes d'attention du professeur déjà calculées (cache)."""
    tot = 0.0
    for fs, a_t in zip(cartes_s, att_t):
        a_s = F.normalize(fs.pow(2).mean(1).flatten(1), dim=1)
        tot = tot + (a_s - a_t).pow(2).mean()
    return tot
