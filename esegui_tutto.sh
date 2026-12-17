#!/usr/bin/env bash
# Esegue l'intera pipeline dalla radice del progetto (ambiente virtuale già attivo).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=src
python src/genera_dataset.py --config config/parametri.yaml
python src/valida_dataset.py
python src/kpi.py
python src/modelli.py
python src/scoring.py
python src/valutazione.py
