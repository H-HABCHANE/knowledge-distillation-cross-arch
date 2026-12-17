#!/usr/bin/env bash
# Attend la fin de la phase 1 (professeur + 3 références), puis phase 2, déploiement et analyse.
set -uo pipefail
cd "$(dirname "$0")"
export PY=${PY:-python}
while pgrep -f "train.py --role" > /dev/null; do sleep 60; done
for f in prof_resnet20 etud_base_s0 etud_base_s1 etud_base_s2; do
  [ -f results/runs/$f.json ] || { echo "MANQUE $f : arrêt"; exit 1; }
done
echo "phase 1 OK $(date +%H:%M)"
./scripts_phase2.sh || { echo "ECHEC phase 2"; exit 1; }
echo "phase 2 OK $(date +%H:%M)"
OMP_NUM_THREADS=4 $PY deploy.py > logs/deploy.log 2>&1 || echo "ECHEC deploy"
$PY analyse.py > logs/analyse.log 2>&1 || echo "ECHEC analyse"
$PY -m pytest -q -p no:warnings tests > logs/tests.log 2>&1; tail -n 1 logs/tests.log
echo "TOUT FINI $(date +%H:%M)"
