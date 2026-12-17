"""Agrège les entraînements : moyenne ± écart-type sur les graines, gain par rapport à l'étudiant seul,
part de l'écart professeur-étudiant comblée, accord avec le professeur ; figures.

  python analyse.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ICI = Path(__file__).resolve().parent
NOMS = dict(base='Étudiant seul', kd='KD (Hinton)', fitnet='FitNets', at='Attention transfer', dkd='DKD')


def main():
    runs = [json.loads(f.read_text()) for f in sorted((ICI / 'results' / 'runs').glob('*.json'))]
    prof = next(r for r in runs if r['role'] == 'prof')
    if any(r['role'] == 'etud' and r['accord_prof'] is None for r in runs):
        # Les étudiants de référence ont été entraînés en même temps que le professeur : accord calculé après coup.
        import torch
        from train import predire, charger_prof
        from kdx import data
        from kdx.models import TinySepCNN
        _, _, xte, _ = data.charger(); p_prof = predire(charger_prof(), xte)
        for r in runs:
            if r['role'] == 'etud' and r['accord_prof'] is None:
                m = TinySepCNN(); m.load_state_dict(torch.load(ICI / 'models' / f"{r['nom']}.pt", weights_only=True))
                r['accord_prof'] = (predire(m, xte) == p_prof).float().mean().item()
                (ICI / 'results' / 'runs' / f"{r['nom']}.json").write_text(json.dumps(r, indent=1))
    par = {}
    for r in runs:
        if r['role'] == 'etud':
            par.setdefault(r['methode'], []).append(r)
    base = np.mean([r['acc_test'] for r in par['base']])
    lignes, resume = [], dict(prof=dict(acc=prof['acc_test'], params=prof['params'], epochs=prof['epochs']), etudiants={})
    for m in NOMS:
        if m not in par: continue
        acc = np.array([r['acc_test'] for r in par[m]]) * 100
        acc_b = np.array([r['acc_test'] for r in par['base']]) * 100
        accord = np.array([r['accord_prof'] for r in par[m]]) * 100
        ecart = (prof['acc_test'] - base) * 100
        d = dict(n=len(acc), acc_moy=acc.mean(), acc_std=acc.std(ddof=1) if len(acc) > 1 else 0.0,
                 gain=acc.mean() - acc_b.mean(), ecart_comble=(acc.mean() - acc_b.mean()) / ecart * 100,
                 accord_moy=accord.mean(), graines=[r['seed'] for r in par[m]], params=par[m][0]['params'])
        resume['etudiants'][m] = d
        lignes.append(f"| {NOMS[m]} | {d['acc_moy']:.2f} ± {d['acc_std']:.2f} | {d['gain']:+.2f} | {d['ecart_comble']:+.0f} % | {d['accord_moy']:.1f} |")
    tab = ['| Méthode | Précision test (%) | Gain vs étudiant seul (pts) | Écart prof.-étudiant comblé | Accord avec le prof. (%) |',
           '|---|---|---|---|---|'] + lignes
    (ICI / 'results' / 'resume.json').write_text(json.dumps(resume, indent=1, default=float))
    (ICI / 'results' / 'tableau.md').write_text(
        f"Professeur ResNet-20 ({prof['params']:,} paramètres) : {prof['acc_test'] * 100:.2f} %\n\n".replace(',', ' ') + '\n'.join(tab) + '\n')
    print(open(ICI / 'results' / 'tableau.md').read())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ms = [m for m in NOMS if m in resume['etudiants']]
    mo = [resume['etudiants'][m]['acc_moy'] for m in ms]; sd = [resume['etudiants'][m]['acc_std'] for m in ms]
    ax[0].bar(range(len(ms)), mo, yerr=sd, capsize=4, color=['#888'] + ['#2a6fbb'] * (len(ms) - 1))
    ax[0].axhline(prof['acc_test'] * 100, ls='--', c='k', lw=1, label='professeur ResNet-20')
    ax[0].set_xticks(range(len(ms)), [NOMS[m] for m in ms], rotation=20); ax[0].set_ylim(min(mo) - 3, prof['acc_test'] * 100 + 1)
    ax[0].set_ylabel('précision test (%)'); ax[0].legend(); ax[0].set_title('Étudiant 38,6 k paramètres (moyenne ± écart-type)')
    for m in ms:
        h = [l for l in par[m][0]['historique'] if 'acc_test' in l]
        ax[1].plot([l['epoque'] for l in h], [l['acc_test'] * 100 for l in h], marker='o', label=NOMS[m])
    ax[1].set_xlabel('époque'); ax[1].set_ylabel('précision test (%)'); ax[1].set_title('Courbes (graine 0)'); ax[1].legend()
    fig.tight_layout(); (ICI / 'figures').mkdir(exist_ok=True); fig.savefig(ICI / 'figures' / 'comparaison.png', dpi=130)


if __name__ == '__main__':
    main()
