#!/usr/bin/env bash
# Phase 2 : sorties du professeur mises en cache sur les 12 vues, puis 4 méthodes x 3 graines (4 en parallèle, 1 thread).
set -euo pipefail
cd "$(dirname "$0")"
P=${PY:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=4 $P cache_prof.py --prof --threads 4 > logs/cache.log 2>&1
for m in kd fitnet at dkd; do for s in 0 1 2; do echo "$m $s"; done; done | \
  xargs -P 4 -L 1 bash -c "$P train.py --role etud --methode \$0 --seed \$1 --epochs 40 --threads 1 > logs/etud_\$0_s\$1.log 2>&1"
echo PHASE2_FINIE
