"""Professeur et étudiant d'architectures volontairement différentes.

- Professeur : ResNet-20 (He et al., 2016, version CIFAR), convolutions 3x3 pleines, connexions résiduelles,
  3 étages 16/32/64 canaux à 32x32, 16x16, 8x8.
- Étudiant : petit CNN « embarqué » à convolutions séparables (depthwise + pointwise, type MobileNet),
  sans connexion résiduelle, sous-échantillonnage plus précoce (cartes 16x16, 8x8, 4x4), ~50 k paramètres.

Chaque modèle renvoie (logits, [cartes intermédiaires des 3 étages]) pour les méthodes à base de cartes.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Bloc(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.raccourci = None
        if stride != 1 or cin != cout:
            self.raccourci = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + (x if self.raccourci is None else self.raccourci(x)))


class ResNet20(nn.Module):
    canaux = (16, 32, 64)

    def __init__(self, n_classes=10, n=3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        etages, cin = [], 16
        for i, c in enumerate(self.canaux):
            blocs = [Bloc(cin, c, 1 if i == 0 else 2)] + [Bloc(c, c, 1) for _ in range(n - 1)]
            etages.append(nn.Sequential(*blocs)); cin = c
        self.etages = nn.ModuleList(etages)
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):
        h, cartes = self.stem(x), []
        for e in self.etages:
            h = e(h); cartes.append(h)
        return self.fc(F.adaptive_avg_pool2d(h, 1).flatten(1)), cartes


def sep(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU6(),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU6())


class TinySepCNN(nn.Module):
    """Étudiant embarqué : ~50 k paramètres, ReLU6 (compatible quantification), pas de résiduel."""
    canaux = (32, 64, 128)

    def __init__(self, n_classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU6())  # 16x16
        self.etages = nn.ModuleList([
            nn.Sequential(sep(16, 32, 1), sep(32, 32, 1)),      # 16x16
            nn.Sequential(sep(32, 64, 2), sep(64, 64, 1)),      # 8x8
            nn.Sequential(sep(64, 128, 2), sep(128, 128, 1)),   # 4x4
        ])
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        h, cartes = self.stem(x), []
        for e in self.etages:
            h = e(h); cartes.append(h)
        return self.fc(F.adaptive_avg_pool2d(h, 1).flatten(1)), cartes


class Logits(nn.Module):
    """Enveloppe pour l'export ONNX : ne renvoie que les logits."""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return self.m(x)[0]


def n_params(m):
    return sum(p.numel() for p in m.parameters())
