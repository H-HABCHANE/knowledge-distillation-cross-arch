#!/usr/bin/env bash
# Phase 1 : professeur (3 threads) + 3 étudiants de référence (1 thread chacun), en parallèle.
set -u
cd "$(dirname "$0")"
P=${PY:-python}
$P train.py --role prof --epochs 40 --threads 3 --eval_tous 5 > logs/prof.log 2>&1 &
for s in 0 1 2; do $P train.py --role etud --methode base --seed $s --epochs 40 --threads 1 > logs/etud_base_s$s.log 2>&1 & done
wait
echo PHASE1_FINIE
