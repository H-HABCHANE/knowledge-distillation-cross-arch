"""Étape 1 : tire les K vues fixes (--vues). Étape 2 (après l'entraînement du professeur) : calcule et met en
cache ses sorties sur ces vues (--prof).

  python cache_prof.py --vues --K 12
  python cache_prof.py --prof
"""
import argparse, time

import numpy as np
import torch

from kdx import data, vues
from kdx.models import ResNet20

ICI = vues.CACHE.parent


def main(a):
    vues.CACHE.mkdir(exist_ok=True)
    xtr, ytr, _, _ = data.charger()
    n = len(ytr)
    if a.vues:
        np.savez(vues.CACHE / 'vues.npz', **vues.tirer_vues(n, a.K))
        print('vues tirées :', a.K, 'x', n)
    if a.prof:
        torch.set_num_threads(a.threads)
        c = vues.Cache()
        m = ResNet20(); m.load_state_dict(torch.load(ICI / 'models' / 'prof_resnet20.pt', weights_only=True))
        m = m.eval().to(memory_format=torch.channels_last)
        K = c.K
        mm = dict(logits=(K, n, 10), att16=(K, n, 256), att8=(K, n, 64), att4=(K, n, 16), fit8=(K, n, 32, 8, 8))
        out = {k: np.lib.format.open_memmap(vues.CACHE / f'{k}.npy', mode='w+', dtype=np.float16, shape=s) for k, s in mm.items()}
        t0 = time.time(); ok = 0
        with torch.no_grad():
            for k in range(K):
                for i in range(0, n, 500):
                    j = np.arange(i, min(i + 500, n))
                    xb, _ = c.lot(xtr, j, np.full(len(j), k), cibles=False)
                    logits, ct = m(xb.contiguous(memory_format=torch.channels_last))
                    t, att, fit = vues.cibles_prof(ct, logits)
                    out['logits'][k, j] = t.numpy(); out['fit8'][k, j] = fit.numpy()
                    for nom, a_ in zip(('att16', 'att8', 'att4'), att): out[nom][k, j] = a_.numpy()
                    ok += (logits.argmax(1) == ytr[j]).sum().item()
                print(f'vue {k + 1}/{K} — {time.time() - t0:.0f} s', flush=True)
        for v in out.values(): v.flush()
        print('précision du professeur sur les vues augmentées : %.4f' % (ok / (K * n)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--vues', action='store_true'); p.add_argument('--prof', action='store_true')
    p.add_argument('--K', type=int, default=12); p.add_argument('--threads', type=int, default=4)
    main(p.parse_args())
