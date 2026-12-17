"""
Robustezza rispetto al seme casuale: ripete simulazione, previsione e valutazione dello scoring
con più seed e riassume i risultati (media, deviazione standard, test di Wilcoxon appaiato).

Uso, dalla radice del progetto:  PYTHONPATH=src python src/multi_seed.py [--seeds 30]
Ogni seed lavora in una cartella temporanea: i dati e gli output del progetto non vengono toccati,
tranne output/tabelle/multi_seed*.csv.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml
from scipy.stats import wilcoxon

RADICE = Path(__file__).resolve().parent.parent
SCORE, ABLAZIONE = "Score completo (RF)", "Ablazione (D = MA3)"
B1, B2 = "B1: vendite ultimi 3 mesi", "B2: stock più basso"


def esegui_seed(seed: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copytree(RADICE / "src", tmp / "src", ignore=shutil.ignore_patterns("__pycache__"))
        cfg = yaml.safe_load((RADICE / "config/parametri.yaml").read_text(encoding="utf-8"))
        cfg["seed"] = seed
        (tmp / "config").mkdir()
        (tmp / "config/parametri.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        for script in ("genera_dataset.py", "modelli.py", "valutazione.py"):
            subprocess.run([sys.executable, f"src/{script}"], cwd=tmp, check=True, capture_output=True,
                           env={**os.environ, "PYTHONPATH": "src"})

        riga = {"seed": seed}
        m = pd.read_csv(tmp / "output/tabelle/metriche_previsione.csv").set_index("modello")
        riga.update({f"{mod} {col}": m.loc[mod, col] for mod in m.index for col in m.columns})
        v = pd.read_csv(tmp / "output/tabelle/valutazione_scoring.csv").set_index("strategia")
        riga.update({f"{s} {col}": v.loc[s, col] for s in v.index for col in v.columns})
        p = pd.read_csv(tmp / "data/processed/predizioni_test.csv")
        # quota di modelli con fabbisogno positivo = Precision@3 attesa da una scelta casuale
        riga["quota_rilevanti"] = (p["gt_domanda_t1"] > p["stock_fine_mese"]).mean()
        return riga


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    n = parser.parse_args().seeds
    seeds = sorted({42, *range(1, n)})
    with ThreadPoolExecutor(max_workers=4) as pool:
        df = pd.DataFrame(pool.map(esegui_seed, seeds)).set_index("seed")

    tab = RADICE / "output/tabelle"
    df.to_csv(tab / "multi_seed.csv")
    sintesi = df.agg(["mean", "std", "min", "max"]).T.round(3)
    sintesi.to_csv(tab / "multi_seed_sintesi.csv")
    print(sintesi.to_string())

    confronti = [(f"{a} {m}", f"{b} {m}") for m in ("MAE_vendite", "MAE_domanda_reale")
                 for a, b in (("RandomForest", "Baseline_MA3"), ("Ridge", "Baseline_MA3"), ("RandomForest", "Ridge"))]
    confronti += [(f"{SCORE} {m}", f"{b} {m}") for b in (ABLAZIONE, B1, B2) for m in ("spearman", "precision_at_3")]
    print("\nTest di Wilcoxon appaiato sui seed:")
    for a, b in confronti:
        print(f"  {a} - {b}: {(df[a] - df[b]).mean():+.3f}  (p = {wilcoxon(df[a], df[b]).pvalue:.2g})")


if __name__ == "__main__":
    main()
