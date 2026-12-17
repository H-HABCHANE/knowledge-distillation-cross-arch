"""Entraîne le professeur ou un étudiant (avec ou sans distillation).

  python train.py --role prof --epochs 40                     # augmentation aléatoire classique
  python train.py --role etud --methode kd --seed 1 --threads 1   # vues fixes + cibles du professeur en cache

Protocole commun : SGD Nesterov (momentum 0,9), décroissance cosinus, weight decay 5e-4, lots de 128.
Aucune sélection sur le jeu de test : on rapporte la précision à la DERNIÈRE époque.
Les poids des pertes sont les valeurs usuelles de la littérature (Tian et al. 2020, mdistiller), non réglés ici.
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from kdx import data, losses, vues
from kdx.models import ResNet20, TinySepCNN, n_params

ICI = Path(__file__).resolve().parent
METHODES = ('base', 'kd', 'fitnet', 'at', 'dkd')
POIDS = dict(kd=(0.1, 0.9), fitnet=100.0, at=1000.0, dkd_warmup=20)
CL = torch.channels_last


@torch.no_grad()
def predire(m, x):
    m.eval()
    return torch.cat([m(xb.contiguous(memory_format=CL))[0].argmax(1) for xb, _ in data.lots(x, torch.zeros(len(x)), 1000)])


def charger_prof():
    p = ResNet20(); p.load_state_dict(torch.load(ICI / 'models' / 'prof_resnet20.pt', weights_only=True))
    return p.to(memory_format=CL)


def main(a):
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    g = torch.Generator().manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    xtr, ytr, xte, yte = data.charger()
    if a.limite:
        xtr, ytr, xte, yte = xtr[:a.limite], ytr[:a.limite], xte[:a.limite], yte[:a.limite]
    n = len(ytr)

    if a.role == 'prof':
        m, lr, cache = ResNet20(), 0.1, None
    else:
        m, lr, cache = TinySepCNN(), 0.05, vues.Cache()
        if a.methode != 'base' and cache.logits is None:
            raise SystemExit('cache du professeur absent : lancer cache_prof.py --prof')
    m = m.to(memory_format=CL)
    reg = losses.Regresseur(TinySepCNN.canaux[1], ResNet20.canaux[1]).to(memory_format=CL) if a.methode == 'fitnet' else None
    params = list(m.parameters()) + (list(reg.parameters()) if reg is not None else [])
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    n_lots = (n + a.batch - 1) // a.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * n_lots)

    hist, t0 = [], time.time()
    for ep in range(a.epochs):
        m.train()
        if reg is not None: reg.train()
        tot = 0.0
        if cache is None:
            it = ((xb, yb, None) for xb, yb in data.lots(xtr, ytr, a.batch, g, melanger=True, augm=True))
        else:
            ordre = rng.permutation(n); kv = rng.integers(0, cache.K, n)
            def it_cache():
                for i in range(0, n, a.batch):
                    j = ordre[i:i + a.batch]
                    xb, cib = cache.lot(xtr, j, kv[i:i + a.batch], cibles=a.methode != 'base')
                    yield xb, ytr[torch.as_tensor(j)], cib
            it = it_cache()
        for xb, yb, cib in it:
            s, cs = m(xb.contiguous(memory_format=CL))
            perte = ce = F.cross_entropy(s, yb)
            if cib is not None:
                t, att, kk, jj, inv = cib
                if a.methode == 'kd':
                    perte = POIDS['kd'][0] * ce + POIDS['kd'][1] * losses.kd(s, t)
                elif a.methode == 'fitnet':
                    perte = ce + POIDS['fitnet'] * losses.fitnet(cs[1], cache.fit_cible(kk, jj, inv), reg)
                elif a.methode == 'at':
                    perte = ce + POIDS['at'] * losses.at_cibles(cs, att)
                elif a.methode == 'dkd':
                    perte = ce + min(ep / POIDS['dkd_warmup'], 1.0) * losses.dkd(s, t, yb)
            opt.zero_grad(set_to_none=True); perte.backward(); opt.step(); sched.step()
            tot += perte.item()
        ligne = dict(epoque=ep + 1, perte=round(tot / n_lots, 5), secondes=round(time.time() - t0, 1))
        if (ep + 1) % a.eval_tous == 0 or ep + 1 == a.epochs:
            ligne['acc_test'] = (predire(m, xte) == yte).float().mean().item()
        hist.append(ligne); print(json.dumps(ligne), flush=True)

    p_m = predire(m, xte)
    acc = (p_m == yte).float().mean().item()
    accord = None
    if a.role == 'etud' and (ICI / 'models' / 'prof_resnet20.pt').exists():
        accord = (p_m == predire(charger_prof(), xte)).float().mean().item()
    nom = 'prof_resnet20' if a.role == 'prof' else f'etud_{a.methode}_s{a.seed}'
    res = dict(nom=nom, role=a.role, methode=a.methode, seed=a.seed, epochs=a.epochs, params=n_params(m),
               acc_test=acc, accord_prof=accord, duree_s=round(time.time() - t0, 1), historique=hist)
    if not a.limite:
        (ICI / 'models').mkdir(exist_ok=True); (ICI / 'results' / 'runs').mkdir(parents=True, exist_ok=True)
        torch.save(m.state_dict(), ICI / 'models' / f'{nom}.pt')
        (ICI / 'results' / 'runs' / f'{nom}.json').write_text(json.dumps(res, indent=1))
    print('FINAL', json.dumps({k: v for k, v in res.items() if k != 'historique'}), flush=True)
    return res


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--role', choices=('prof', 'etud'), required=True)
    p.add_argument('--methode', choices=METHODES, default='base')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--eval_tous', type=int, default=10)
    p.add_argument('--limite', type=int, default=0, help='sous-échantillon pour tests rapides (rien n est sauvegardé)')
    return p


if __name__ == '__main__':
    main(parser().parse_args())
